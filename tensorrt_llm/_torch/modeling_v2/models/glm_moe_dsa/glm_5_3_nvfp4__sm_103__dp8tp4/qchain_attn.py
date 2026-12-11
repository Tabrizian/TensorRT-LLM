# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Q-P2: the decode query chain of the group's trunk MLA modules on one qchain launch (``kernels/qchain``).

Built-in order on a pure-generation verify call (union off): MLA-A norm -> q_b (cuBLAS) [-> indexer wq_b + Q/K kernel
on full-indexer layers] -> w_uk (cuBLAS) -> the MLA RoPE kernel (q_pe RoPE + q_nope FP8 + the KV row + scales /
offsets) -> sparse MLA. Here:

* the RoPE kernel's KV half (``q_rope_applied``: k_pe RoPE + the FP8 latent row into the paged cache, bmm scales,
  offsets) runs on the aux stream from the norm on (``mla_qrope_group``'s fork, levers 1b / 1c), joined before the
  sparse MLA;
* mode "a" (Q-P2a): q_b stays cuBLAS; one qchain launch does w_uk + the FP8 pack + the q_pe RoPE;
* mode "b" (Q-P2b): q_b is skipped in the projection front (its rows are stashed) and the qchain launch also runs it;
* mode "s" (Q-P2a'): as "a" with q_b on stream_gemm (split-K over ``SG_CLUSTER`` CTAs, push reduce; lab: 4.46 vs
  cuBLAS 5.08 us at 21 rows). Not bitwise (cuBLAS does not split K here): numerics gate.
Served rows: <= ``ROWS_MAX`` (lab 2813574: the chain gains at 7-21 rows, ties at 35 and 56).

Every byte the attention reads is the built-in's: the first ``VERIFY_CALLS`` eager calls per row count are compared
byte for byte with the built-in sequence (cuBLAS w_uk + the full RoPE kernel on the same q, ``mla_qrope_group``'s
check), and in mode "b" q itself with cuBLAS's q_b; a w_uk / RoPE mismatch sends that row count to the built-in for
good, a q_b mismatch drops that row count to mode "a" unless ``ALLOW_NONBITWISE_QB``.
Owned files (for stacking with the P4 agent's norm work): this file, ``kernels/qchain/``, and the ``_QCHAIN*`` lines
of ``modeling.py``. The MLA-A norm (``dsa_decode`` / ``mla_a_norm``) is not touched; the projection front is wrapped.
"""

import types

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.mla import MLA
from tensorrt_llm.logger import logger

from . import mla_qrope_group as _rq2

MAX_ROWS = 64
ROWS_MAX = 28
SG_CLUSTER = 4
VERIFY_CALLS = 3
ALLOW_NONBITWISE_QB = False
STATS = {}
_QB_OK = {}  # rows -> True / False (fused q_b bitwise to cuBLAS's)
_SG_SCHED = {}
_STATE = {"mode": "", "cluster": 4, "front": False, "q": {}, "counters": {}}


def _count(k):
    STATS[k] = STATS.get(k, 0) + 1


def _applies(mla, rows, attn_metadata) -> bool:
    num_seqs = attn_metadata.num_seqs
    return (
        mla.__dict__.get("_qc_on", False)
        and _rq2._static_ok(mla)
        and attn_metadata.num_contexts == 0
        and num_seqs > 0
        and 0 < rows <= min(MAX_ROWS, ROWS_MAX)
        and rows % num_seqs == 0
        and rows // num_seqs in _rq2.ROWS_PER_SEQS
        and not getattr(attn_metadata, "has_mixed_precision_high_rows", False)
        and not getattr(attn_metadata, "is_ragged_verify", False)
        and not mla._helix_v_up_before_exchange
        and _rq2._CHECKED.get(rows) is not False
    )


def _fuse_qb(rows) -> bool:
    """Whether the projection front replaces q_b (mode "b": deferred into qchain; mode "s": stream_gemm)."""
    if _STATE["mode"] == "s":
        return True
    return _STATE["mode"] == "b" and (ALLOW_NONBITWISE_QB or _QB_OK.get(rows) is not False)


def _q_buffer(device):
    buf = _STATE["q"].get(device)
    if buf is None:
        buf = _STATE["q"][device] = torch.empty(MAX_ROWS, 4096, dtype=torch.bfloat16, device=device)
        _STATE["counters"][device] = torch.zeros(64, dtype=torch.int32, device=device)
    return buf


def _qb_forward(linear):
    """q_b inside the projection front of a served call: mode "b" defers it (no launch; the rows are stashed for
    qchain), mode "s" runs it on stream_gemm."""
    import weakref

    ref = weakref.ref(linear)

    def forward(qr, *args, **kwargs):
        mod = ref()
        front = _STATE["front"]
        if not front or args or kwargs:
            return type(mod).forward(mod, qr, *args, **kwargs)
        mla, rows = front
        if qr.shape[0] != rows or qr.stride(1) != 1:
            return type(mod).forward(mod, qr, *args, **kwargs)
        if _STATE["mode"] == "s":
            from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels.stream_gemm import gemm as _sg

            sched = _SG_SCHED.get(rows)
            if sched is None:
                n_mma = _sg.n_mma_for(rows)
                sched = _SG_SCHED[rows] = _sg.Schedule(
                    SG_CLUSTER,
                    1,
                    _sg.max_stages(4096, 2048, n_mma, SG_CLUSTER, 1),
                    trigger="issued",
                )
            _count("qb_stream_gemm")
            return _sg.stream_gemm(qr, mod.weight, out=_q_buffer(qr.device)[:rows], sched=sched)
        mla._qc_qr = qr
        _count("qb_deferred")
        return _q_buffer(qr.device)[:rows]

    return forward


def _install_front():
    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import dsa_decode as _dsa

    if getattr(_dsa._proj_front, "_qc", False):
        return
    builtin = _dsa._proj_front

    def front(mla, hidden_states, indexer, attn_metadata):
        mla.__dict__.pop("_qc_qr", None)
        rows = attn_metadata.num_tokens
        if not (
            mla.__dict__.get("_qc_on", False)
            and _applies(mla, rows, attn_metadata)
            and _fuse_qb(rows)
        ):
            return builtin(mla, hidden_states, indexer, attn_metadata)
        _STATE["front"] = (mla, rows)
        try:
            return builtin(mla, hidden_states, indexer, attn_metadata)
        finally:
            _STATE["front"] = False

    front._qc = True
    _dsa._proj_front = front


def _check_qb(mla, qr, q, rows) -> bool:
    ref = type(mla.q_b_proj).forward(mla.q_b_proj, qr)
    ok = torch.equal(q[:rows], ref[:rows])
    if not ok:
        diff = int((q[:rows] != ref[:rows]).sum())
        logger.warning(f"Q-P2 qchain: fused q_b differs from cuBLAS at {rows} rows ({diff} values)")
        print(f"[Q-P2] fused q_b differs from cuBLAS at {rows} rows ({diff} values)", flush=True)
    return ok


def _forward_absorption_generation_qchain(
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
    from .kernels.qchain import qchain

    kvh = self.__dict__.pop("_mx_kv_half", None)
    qr = self.__dict__.pop("_qc_qr", None)
    rows = q.shape[0]
    if not (
        _applies(self, rows, attn_metadata)
        and latent_cache is not None
        and q.dtype == torch.bfloat16
    ):
        if kvh is not None:
            kvh.join()
        if qr is not None:
            # The front deferred q_b but this call cannot take qchain: run q_b for real first.
            q = type(self.q_b_proj).forward(self.q_b_proj, qr)
            _count("qb_late")
        _count("builtin")
        return MLA.forward_absorption_generation(
            self, q, compressed_kv, k_pe, attn_metadata, output, position_ids=position_ids,
            latent_cache=latent_cache, **kwargs,
        )  # fmt: skip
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
    capturing = torch.cuda.is_current_stream_capturing()
    state = _rq2._CHECKED.get(rows, 0)
    verify = state is not False and state < VERIFY_CALLS and not capturing
    fuse = qr is not None
    kv_lens = attn_metadata.kv_lens_cuda_runtime[:num_seqs]
    kw = dict(fused_q=fused_q if verify else None, cluster_k=_STATE["cluster"])
    if fuse:
        qchain(q, self.k_b_proj_trans, quant_q, self.mqa.rotary_cos_sin, kv_lens, rps, qr=qr,
               w_qb=self.q_b_proj.weight, counters=_STATE["counters"][dev], **kw)  # fmt: skip
        _count("fused")
    else:
        qchain(q, self.k_b_proj_trans, quant_q, self.mqa.rotary_cos_sin, kv_lens, rps, **kw)
        _count("ukq")
    if verify:
        if forked:
            kvh.join()
        if fuse and rows not in _QB_OK:
            _QB_OK[rows] = _check_qb(self, qr, q, rows)
        q_nope, q_pe = q.view([-1, heads, self.qk_head_dim]).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        ok = _rq2._check_against_builtin(
            self, q_nope.transpose(0, 1), q_pe, latent_cache, attn_metadata,
            fused_q[..., : self.kv_lora_rank].transpose(0, 1), quant_q, cu_rows, (cu_q, cu_kv, bmm1, bmm2),
        )  # fmt: skip
        _count("verified" if ok else "verify_failed")
        if not ok:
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


def install(model, mode: str, cluster_k: int = 4, rows_max: int = None) -> int:
    """Route every trunk MLA module (16 heads) of ``model`` through qchain (``mode`` "a", "b" or "s"); returns how many.
    ``rows_max`` (optional) sets the largest served verify row count (<= ``MAX_ROWS``)."""
    global ROWS_MAX
    assert mode in ("a", "b", "s")
    if rows_max is not None:
        ROWS_MAX = min(int(rows_max), MAX_ROWS)
    _STATE["mode"], _STATE["cluster"] = mode, int(cluster_k)
    # The RQ2 KV-half fork serves up to MAX_ROWS verify rows (stream_bmm's 48 no longer bounds it here).
    _rq2.ROWS_MAX = MAX_ROWS
    trunk = model.config.num_hidden_layers
    count = 0
    for module in model.modules():
        if (
            isinstance(module, MLA)
            and getattr(module, "num_heads_tp", None) == 16
            and int(module.layer_idx) < trunk
            and "forward_absorption_generation" not in module.__dict__
        ):
            module._qc_on = True
            module.forward_absorption_generation = types.MethodType(
                _forward_absorption_generation_qchain, module
            )
            module._mx_kv_ok = True
            module._mx_kv_events = (torch.cuda.Event(), torch.cuda.Event())
            if mode in ("b", "s"):
                module.q_b_proj.forward = _qb_forward(module.q_b_proj)
            count += 1
    if count:
        _rq2._hook_fork()
        if mode in ("b", "s"):
            _install_front()
    return count


__all__ = ["STATS", "install"]
