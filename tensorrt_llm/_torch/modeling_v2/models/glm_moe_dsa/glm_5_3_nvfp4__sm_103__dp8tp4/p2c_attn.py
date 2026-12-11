# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P2C (vprof/P2C.md; on by default): the reference pre-attention query chain on the group's trunk MLA modules.

Built-in decode order after the MLA-A norm (union off): q_b (cuBLAS) -> w_uk head BMM (cuBLAS, BF16) -> the MLA RoPE
kernel (q_pe RoPE + q_nope FP8 pack + the KV row) -> sparse MLA; P2a (``qchain_attn``) folds w_uk + pack + q RoPE into
one launch at <= 28 rows. The reference runs q_b on FlashInfer's TGV GEMM and the rest on one UkQpack launch. Here, per
row count (the verify rows of a pure-generation call: requests x 7 under MTP6):

* ``QB_TACTICS`` rows: q_b on ``tgv_gemm_cute_ext.run_tgv_cute_ext`` (PDL; its A-DMA warp streams the weights before
  the PDL wait, the activations after it). One full-K FP32 chain on the same MMAs as cuBLAS at these rows (cuBLAS does
  not split K here): bit-identical, and the first eager call per row count is compared with the module's own GEMM
  (``torch.equal``; a mismatch keeps cuBLAS for that row count for good). A row count is never compiled inside a
  capture: until its eager check passed, captured calls keep cuBLAS.
* ``UKQ_ROWS`` rows: w_uk + the FP8 q pack + the q_pe RoPE on the UkQpack kernel with TRT-LLM's RoPE arithmetic
  (``kernels/ukq/trt.py``), the RoPE kernel's KV half on the aux stream (``mla_qrope_group``'s fork, as P2a). Every
  FP8 query byte, the bmm scales and the offsets of the first ``VERIFY_CALLS`` eager calls per row count are compared
  with the built-in (cuBLAS w_uk + the full RoPE kernel on the same q); a mismatch sends that row count to the built-in
  for good. Captured calls are served only after an eager check passed.
* every other call goes to the method this one replaced (P2a's when ``_QCHAIN`` is on, else the built-in).

Owned files: this file, ``kernels/ukq/``, the ``_P2C*`` lines of ``modeling.py``.
"""

import types
import weakref

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.mla import MLA
from tensorrt_llm.logger import logger

from . import mla_qrope_group as _rq2

VERIFY_CALLS = 3
# Eager q_b calls per row count compared with cuBLAS (1 = the first; the all-calls gate arm raises both counts).
QB_VERIFY_CALLS = 1
QB_TACTICS = {}
UKQ_ROWS = set()
STATS = {}
_QB = {"checked": set(), "failed": set(), "capture_fallback": set(), "logged": set(), "calls": {}}

from .d8_switches import apply as _d8_apply_switches  # noqa: E402

_d8_apply_switches(globals(), __name__)


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else -1


def _count(k):
    STATS[k] = STATS.get(k, 0) + 1


def parse_tactics(spec: str) -> dict:
    """``"35:23,42:23"`` -> {35: 23, 42: 23}."""
    out = {}
    for item in str(spec).replace(" ", "").split(","):
        if item:
            rows, tactic = item.split(":")
            out[int(rows)] = int(tactic)
    return out


def parse_rows(spec: str) -> set:
    """``"29-56,21"`` -> the row counts (ranges inclusive)."""
    out = set()
    for item in str(spec).replace(" ", "").split(","):
        if not item:
            continue
        if "-" in item:
            lo, hi = item.split("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(item))
    return out


# ---------------------------------------------------------------------------------------------------- q_b on TGV
def _qb_forward(linear):
    ref = weakref.ref(linear)

    def forward(qr, *args, **kwargs):
        mod = ref()
        rows = int(qr.shape[0]) if isinstance(qr, torch.Tensor) and qr.dim() == 2 else -1
        tactic = QB_TACTICS.get(rows)
        weight = getattr(mod, "weight", None)
        if (
            tactic is None
            or args
            or kwargs
            or rows in _QB["failed"]
            or weight is None
            or weight.dtype != torch.bfloat16
            or getattr(mod, "bias", None) is not None
            or qr.dtype != torch.bfloat16
            or not qr.is_contiguous()
            or qr.data_ptr() % 16
        ):
            return type(mod).forward(mod, qr, *args, **kwargs)
        if rows not in _QB["checked"] and torch.cuda.is_current_stream_capturing():
            if rows not in _QB["capture_fallback"]:
                _QB["capture_fallback"].add(rows)
                print(f"[P2C] rank {_rank()}: q_b TGV at {rows} rows first seen inside a capture: that graph keeps "
                      f"cuBLAS", flush=True)  # fmt: skip
            _count("qb_capture_fallback")
            return type(mod).forward(mod, qr)
        from flashinfer.gemm.kernels import tgv_gemm_cute_ext as _tgv

        out = torch.empty((rows, weight.shape[0]), dtype=torch.bfloat16, device=qr.device)
        _tgv.run_tgv_cute_ext(qr, weight.t(), None, out, True, int(tactic))
        _count("qb_tgv")
        if torch.cuda.is_current_stream_capturing():
            _count(f"qb_captured_{rows}")
        if (
            _QB["calls"].get(rows, 0) < QB_VERIFY_CALLS
            and not torch.cuda.is_current_stream_capturing()
        ):
            _QB["calls"][rows] = _QB["calls"].get(rows, 0) + 1
            base = type(mod).forward(mod, qr)
            if not torch.equal(base, out):
                _count("qb_verify_failed")
                _QB["failed"].add(rows)
                diff = int((base != out).sum())
                logger.warning(
                    f"P2C q_b TGV t{tactic} differs from cuBLAS at {rows} rows ({diff} values): cuBLAS kept"
                )
                print(f"[P2C] rank {_rank()}: q_b TGV t{tactic} differs from cuBLAS at {rows} rows ({diff} values): "
                      f"cuBLAS kept", flush=True)  # fmt: skip
                return base
            _count("qb_verified")
            _QB["checked"].add(rows)
            if rows not in _QB["logged"]:
                _QB["logged"].add(rows)
                print(
                    f"[P2C] rank {_rank()}: q_b TGV t{tactic} bit-identical to cuBLAS at {rows} rows",
                    flush=True,
                )
        return out

    return forward


# ------------------------------------------------------------------------------------- w_uk + pack + RoPE on ukq
def _applies(mla, rows, attn_metadata) -> bool:
    num_seqs = attn_metadata.num_seqs
    state = _rq2._CHECKED.get(rows, 0)
    return (
        mla.__dict__.get("_p2c_on", False)
        and rows in UKQ_ROWS
        and _rq2._static_ok(mla)
        and attn_metadata.num_contexts == 0
        and num_seqs > 0
        and rows % num_seqs == 0
        and rows // num_seqs in _rq2.ROWS_PER_SEQS
        and not getattr(attn_metadata, "has_mixed_precision_high_rows", False)
        and not getattr(attn_metadata, "is_ragged_verify", False)
        and not mla._helix_v_up_before_exchange
        and state is not False
        # never compiled or served unverified inside a capture
        and (state > 0 or not torch.cuda.is_current_stream_capturing())
    )


def _forward_absorption_generation_p2c(
    self,
    q,
    compressed_kv,
    k_pe,
    attn_metadata,
    output,
    position_ids=None,
    latent_cache=None,
    **kwargs,
):
    rows = q.shape[0]
    if not (
        _applies(self, rows, attn_metadata)
        and latent_cache is not None
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and q.data_ptr() % 16 == 0
    ):
        if (
            rows in UKQ_ROWS
            and attn_metadata.num_contexts == 0
            and torch.cuda.is_current_stream_capturing()
        ):
            _count(f"capture_not_served_{rows}")
        prev = self.__dict__.get("_p2c_prev")
        if prev is not None:
            return prev(q, compressed_kv, k_pe, attn_metadata, output, position_ids=position_ids,
                        latent_cache=latent_cache, **kwargs)  # fmt: skip
        kvh = self.__dict__.pop("_mx_kv_half", None)
        if kvh is not None:
            kvh.join()
        _count("builtin")
        return MLA.forward_absorption_generation(
            self, q, compressed_kv, k_pe, attn_metadata, output, position_ids=position_ids,
            latent_cache=latent_cache, **kwargs,
        )  # fmt: skip
    from .kernels.ukq import trt as _ukq

    kvh = self.__dict__.pop("_mx_kv_half", None)
    heads, width = self.num_heads_tp, self.kv_lora_rank + self.qk_rope_head_dim
    num_seqs = attn_metadata.num_seqs
    rps = rows // num_seqs
    dev = q.device
    cu_rows = num_seqs + 1
    forked = kvh is not None and kvh.rows == rows and kvh.latent_ptr == latent_cache.data_ptr()
    if kvh is not None and not forked:
        kvh.join()
    if forked:
        kvh.launch()
        cu_q, cu_kv, counter, bmm1, bmm2, quant_q, fused_q = kvh.bufs
    else:
        cu_q = torch.empty(cu_rows, dtype=torch.int32, device=dev)
        cu_kv = torch.empty(cu_rows, dtype=torch.int32, device=dev)
        counter = torch.empty(1, dtype=torch.uint32, device=dev)
        bmm1 = torch.empty(2, dtype=torch.float32, device=dev)
        bmm2 = torch.empty(1, dtype=torch.float32, device=dev)
        quant_q = torch.empty(rows, heads, width, dtype=torch.uint8, device=dev)
        fused_q = torch.empty(rows, heads, width, dtype=q.dtype, device=dev)
        self.mqa.mla_rope_generation(
            fused_q, fused_q[..., self.kv_lora_rank :], latent_cache, attn_metadata, cu_q, cu_kv, counter, bmm1,
            bmm2, quant_q, q_rope_applied=True,
        )  # fmt: skip
        _count("kv_inline")
    state = _rq2._CHECKED.get(rows, 0)
    verify = (
        state is not False and state < VERIFY_CALLS and not torch.cuda.is_current_stream_capturing()
    )
    kv_lens = attn_metadata.kv_lens_cuda_runtime[:num_seqs]
    _ukq.ukq_trt(q, self.k_b_proj_trans, quant_q, self.mqa.rotary_cos_sin, kv_lens, rps)
    _count("ukq")
    if torch.cuda.is_current_stream_capturing():
        _count(f"ukq_captured_{rows}")
    if verify:
        if forked:
            kvh.join()
        q3 = q.view(rows, heads, self.qk_head_dim)
        q_nope_t = q3[..., : self.qk_nope_head_dim].transpose(0, 1)
        q_pe = q3[..., self.qk_nope_head_dim :]
        # UkQpack writes no BF16 w_uk output (the attention reads only the FP8 query): the BF16 term of the check is
        # the built-in's own, so the decision rests on every FP8 query byte, the bmm scales and the offsets.
        nope_bf16 = torch.empty(heads, rows, self.kv_lora_rank, dtype=q.dtype, device=dev)
        MLA._bmm_bf16_out(
            self,
            q_nope_t,
            self.k_b_proj_trans,
            self.k_b_proj_trans.transpose(1, 2),
            nope_bf16,
            None,
        )
        ok = _rq2._check_against_builtin(
            self,
            q_nope_t,
            q_pe,
            latent_cache,
            attn_metadata,
            nope_bf16,
            quant_q,
            cu_rows,
            (cu_q, cu_kv, bmm1, bmm2),
        )
        _count("verified" if ok else "verify_failed")
        if not ok:
            print(
                f"[P2C] rank {_rank()}: UkQpack differs from the built-in at {rows} rows: built-in kept",
                flush=True,
            )
            return MLA.forward_absorption_generation(
                self, q, compressed_kv, k_pe, attn_metadata, output, position_ids=position_ids,
                latent_cache=latent_cache, **kwargs,
            )  # fmt: skip
    elif forked:
        kvh.join()
    attn_out_latent = self._attn_forward_gen(
        self.mqa, fused_q.view(rows, heads * width), None, None, position_ids, attn_metadata,
        attention_input_type=AttentionInputType.generation_only, out_scale=self.out_scale,
        latent_cache=latent_cache, q_pe=q.view(rows, heads, self.qk_head_dim)[..., self.qk_nope_head_dim :],
        cu_q_seqlens=cu_q, cu_kv_seqlens=cu_kv, fmha_scheduler_counter=counter, mla_bmm1_scale=bmm1,
        mla_bmm2_scale=bmm2, quant_q_buffer=quant_q, helix_v_up=False, **kwargs,
    )  # fmt: skip
    attn_out_latent = attn_out_latent.view([-1, self.num_heads_tp_cp, self.kv_lora_rank])
    attn_output = output.view([rows, self.num_heads_tp_cp, self.v_head_dim])
    self._bmm_bf16_out(
        attn_out_latent.transpose(0, 1), self.v_b_proj, self.v_b_proj.transpose(1, 2), attn_output.transpose(0, 1),
        self._locality_domain_v_b_proj_shards,
    )  # fmt: skip
    return output


def install(model, mode: str, qb_spec: str, ukq_spec: str):
    """Route the trunk MLA modules (16 heads) of ``model``: ``mode`` "1" = both tables, "q" = q_b on TGV only, "u" =
    UkQpack only. Returns (modules on UkQpack, q_b projections on TGV)."""
    assert mode in ("1", "q", "u"), mode
    QB_TACTICS.clear()
    UKQ_ROWS.clear()
    if mode in ("1", "q"):
        QB_TACTICS.update(parse_tactics(qb_spec))
    if mode in ("1", "u"):
        UKQ_ROWS.update(r for r in parse_rows(ukq_spec) if 1 <= r <= 64)
    if UKQ_ROWS:
        # The RQ2 KV-half fork serves the verify rows up to 64 (P2a raises it the same way).
        _rq2.ROWS_MAX = max(_rq2.ROWS_MAX, 64)
    trunk = model.config.num_hidden_layers
    n_ukq = n_qb = 0
    for module in model.modules():
        if not (
            isinstance(module, MLA)
            and getattr(module, "num_heads_tp", None) == 16
            and int(module.layer_idx) < trunk
        ):
            continue
        if UKQ_ROWS and not module.__dict__.get("_p2c_on", False):
            module._p2c_prev = module.__dict__.get("forward_absorption_generation")
            module._p2c_on = True
            module.forward_absorption_generation = types.MethodType(
                _forward_absorption_generation_p2c, module
            )
            module._mx_kv_ok = True
            if "_mx_kv_events" not in module.__dict__:
                module._mx_kv_events = (torch.cuda.Event(), torch.cuda.Event())
            n_ukq += 1
        if QB_TACTICS and getattr(module, "q_b_proj", None) is not None:
            module.q_b_proj.forward = _qb_forward(module.q_b_proj)
            n_qb += 1
    if n_ukq:
        _rq2._hook_fork()
    return n_ukq, n_qb


__all__ = ["STATS", "install", "parse_rows", "parse_tactics"]
