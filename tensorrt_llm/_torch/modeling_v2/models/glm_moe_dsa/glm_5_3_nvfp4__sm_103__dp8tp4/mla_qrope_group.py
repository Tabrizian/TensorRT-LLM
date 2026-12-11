# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 DP x TP4 decode (MX item 2, lever 1): w_uk right ahead of the union sparse MLA, which then launches early.

On the group target's MTP5 verify steps the built-in absorbed-MLA generation runs, after q_b: the w_uk head BMM
(cuBLAS, 16 heads, BF16 into ``fused_q[..., :512]``), then the RoPE kernel
(``applyMLARopeAndAssignQKVKernelGeneration``: q_pe RoPE -> FP8, k_pe RoPE + the FP8 latent row -> paged KV cache, the
bmm scales / offsets, and the q_nope rows' e4m3 copy of w_uk's output, which is most of its CTAs), then the 16-head
union sparse MLA. The union kernel is the RoPE
kernel's PDL dependent but starts only ~0.3 us before it ends (r4 nsys, JHB 2409871), so its launch, prologue and
union staging (~2.5 us of its ~13.5 us on the step's critical path, MX lab 2417580 / 2417627) are exposed.

Here, the DEP target's RQ2 (``mla_qrope.py``) on the group's 16 heads, with the order that lets the union kernel start
early:

* the RoPE kernel with a unit ``quant_scale_qkv`` (its launcher drops the q_nope rows: q_pe + KV half only) runs right
  after q_b, on the main stream;
* w_uk runs on ``stream_bmm`` (the DEP target's weight-streaming GEMM, no K split: bit for bit cuBLAS's batched GEMM)
  and also writes ``quant_q_buffer[..., :512]`` = e4m3 of its BF16 output from its epilogue (``out_fp8``: what the
  RoPE kernel's ``quantCopy`` writes at unit scale). It streams its weights before its PDL wait and releases its
  dependents once every CTA has issued them, after that wait (``trigger="issued"``);
* the union call right behind it takes the kernel's late PDL wait (``sparse_mla_h16._LATE_WAIT``): it stages its
  union and gathers KV tiles while w_uk runs, and waits only before loading the query. That is safe because everything
  it reads before the wait is older than w_uk: the step metadata, the union (built by an earlier layer; the call that
  builds its own union keeps the prologue wait), the KV cache including this step's rows (the RoPE kernel ahead of w_uk
  completed before w_uk's PDL wait returned, and w_uk releases its dependents only after that).

Every byte the attention reads (FP8 Q, KV cache row, bmm scales, offsets) and the BF16 ``fused_q`` are the built-in's:
the first ``VERIFY_CALLS`` eager calls per row count are compared byte for byte with the built-in sequence (cuBLAS w_uk
+ the full RoPE kernel into scratch), and a mismatch sends that row count to the built-in for good. Applies to
generation-only MTP5 verify calls (6 rows per sequence, 6-48 rows) of the group target's MLA modules; every other call
runs the built-in method.
"""

import types

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.mla import MLA, _uses_dense_fp4_mla
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from . import sparse_mla_h16 as _h16

W_UK = (16, 512, 192)
ROWS_PER_SEQ = 6
#: D8: verify rows per sequence served: MTP5 (6, MX) and MTP6 (7; at <= ROWS_MAX rows that is B <= 3, where the union
#: kernel runs 2-row groups with its late wait compiled for 7-row sequences, sparse_mla_h16._precompile_union).
ROWS_PER_SEQS = (6, 7)
#: Verify rows served (B <= 4 requests per group): the engine A/B (JHB 2419094, paired ABAB, 98k / 175k) measured
#: -0.097 / -0.070 and -0.079 / -0.078 ms per step at B3 / B4, and -0.03..+0.04 (noise) at B5-B8.
ROWS_MAX = 24
#: Eager calls per row count compared byte for byte with the built-in sequence before the path is trusted.
VERIFY_CALLS = 3
_CHECKED = {}
_SCHEDULES = {}
_UNIT = {}
_STATS = {"calls": 0, "verified": 0, "fallback": 0}


def _sg():
    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels.stream_gemm import gemm

    return gemm


def _schedule(rows: int):
    """One 128-row tile per CTA (64 CTAs for 16 x 512 rows), no K split (bitwise), deepest ring, no L2 prefetch,
    dependents released after the PDL wait once every weight load is issued."""
    sg = _sg()
    n_mma = sg.n_mma_for(rows)
    sched = _SCHEDULES.get(n_mma)
    if sched is None:
        heads, n, k = W_UK
        sched = sg.Schedule(
            1, 1, sg.max_stages(heads * n, k, n_mma, 1, 1), l2_prefetch=False, trigger="issued"
        )
        assert sched.stages > 0
        _SCHEDULES[n_mma] = sched
    return sched


def _unit_scale(device) -> torch.Tensor:
    t = _UNIT.get(device)
    if t is None:
        t = _UNIT[device] = torch.ones(1, dtype=torch.float32, device=device)
    return t


def _static_ok(mla) -> bool:
    ok = mla.__dict__.get("_mx_qrope_ok")
    if ok is None:
        mqa = getattr(mla, "mqa", None)
        scale = getattr(mqa, "kv_scale_orig_quant", None)
        ok = bool(
            mqa is not None
            and hasattr(mqa, "mla_rope_generation")
            and getattr(mla, "k_b_proj_trans", None) is not None
            and mla.k_b_proj_trans.dtype == torch.bfloat16
            and tuple(mla.k_b_proj_trans.shape) == W_UK
            and mla.k_b_proj_trans.is_contiguous()
            and mla.kv_lora_rank == 512
            and mla.qk_rope_head_dim == 64
            and mla.num_heads_tp == W_UK[0]
            and mla.num_heads_tp_cp == mla.num_heads_tp
            and not mla.apply_rotary_emb
            and getattr(mla, "kv_cache_dtype", None) != "fp8_ds_mla"
            and not _uses_dense_fp4_mla(mla)
            and bool(getattr(mqa, "has_fp8_kv_cache", False))
            and not bool(getattr(mqa, "has_fp4_kv_cache", False))
            and getattr(mla, "_locality_domain_k_b_proj_trans_shards", None) is None
            # Both FP8 Q writers must agree on unit scale (the rope op is called without a Q scale).
            and (
                scale is None
                or (isinstance(scale, torch.Tensor) and bool(torch.all(scale == 1.0).item()))
            )
        )
        mla._mx_qrope_ok = ok
    return ok


def _applies(mla, q, attn_metadata, latent_cache) -> bool:
    rows = q.shape[0]
    num_seqs = attn_metadata.num_seqs
    return (
        _static_ok(mla)
        and not is_torch_compiling()
        and latent_cache is not None
        and attn_metadata.num_contexts == 0
        and num_seqs > 0
        and rows % num_seqs == 0
        and rows // num_seqs in ROWS_PER_SEQS
        and rows <= ROWS_MAX
        and not getattr(attn_metadata, "has_mixed_precision_high_rows", False)
        and not getattr(attn_metadata, "is_ragged_verify", False)
        and not mla._helix_v_up_before_exchange
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and _CHECKED.get(rows) is not False
    )


def _needs_check(rows) -> bool:
    state = _CHECKED.get(rows, 0)
    return (
        state is not False and state < VERIFY_CALLS and not torch.cuda.is_current_stream_capturing()
    )


def _check_against_builtin(
    mla, q_nope_t, q_pe, latent_cache, attn_metadata, q_nope_out, quant_q, cu_rows, outs
):
    """Eager: the built-in w_uk (``MLA._bmm_bf16_out``, cuBLAS at these rows) and the built-in full RoPE kernel (q_nope
    rows included) into scratch; the BF16 w_uk output, every FP8 Q byte, the bmm scales and the sequence offsets must
    be equal. (The built-in kernel rewrites the same KV cache row with the same bytes.)"""
    rows = q_nope_t.shape[1]
    dev = q_pe.device
    fused_ref = torch.empty(
        rows, mla.num_heads_tp, quant_q.shape[2], dtype=q_nope_out.dtype, device=dev
    )
    nope_ref = fused_ref[..., : mla.kv_lora_rank].transpose(0, 1)
    MLA._bmm_bf16_out(
        mla, q_nope_t, mla.k_b_proj_trans, mla.k_b_proj_trans.transpose(1, 2), nope_ref, None
    )
    quant_ref = torch.empty_like(quant_q)
    ref = [
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.uint32, device=dev),
        torch.empty(2, dtype=torch.float32, device=dev),
        torch.empty(1, dtype=torch.float32, device=dev),
    ]
    mla.mqa.mla_rope_generation(
        fused_ref,
        q_pe,
        latent_cache,
        attn_metadata,
        ref[0],
        ref[1],
        ref[2],
        ref[3],
        ref[4],
        quant_ref,
    )
    ok_bmm = torch.equal(q_nope_out, nope_ref)
    ok = (
        ok_bmm
        and torch.equal(quant_q, quant_ref)
        and torch.equal(outs[2].view(torch.int32), ref[3].view(torch.int32))
        and torch.equal(outs[3].view(torch.int32), ref[4].view(torch.int32))
        and torch.equal(
            outs[0][1 : attn_metadata.num_seqs + 1], ref[0][1 : attn_metadata.num_seqs + 1]
        )
    )
    if ok:
        _CHECKED[rows] = _CHECKED.get(rows, 0) + 1
    else:
        _CHECKED[rows] = False
        logger.warning(
            f"modeling_v2 GLM-5.3 DP x TP4: RoPE-ahead-of-w_uk differs from the built-in at {rows} rows (w_uk "
            f"{'equal' if ok_bmm else 'differs'}, FP8 Q bytes differing {int((quant_q != quant_ref).sum())}); using "
            f"the built-in for this row count"
        )
    return ok


def _forward_absorption_generation_group(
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
    """``MLA.forward_absorption_generation`` with the RoPE kernel ahead of w_uk, the q_nope FP8 rows from w_uk's
    epilogue, and the union call armed for its late PDL wait (module docstring); the built-in method elsewhere."""
    kvh = self.__dict__.pop("_mx_kv_half", None)
    if not _applies(self, q, attn_metadata, latent_cache):
        if kvh is not None:
            kvh.join()  # the built-in RoPE below rewrites the same KV bytes after it
        return MLA.forward_absorption_generation(
            self, q, compressed_kv, k_pe, attn_metadata, output, position_ids=position_ids,
            latent_cache=latent_cache, **kwargs,
        )  # fmt: skip
    num_tokens = q.shape[0]
    heads, width = self.num_heads_tp, self.kv_lora_rank + self.qk_rope_head_dim
    q_nope, q_pe = q.view([-1, heads, self.qk_head_dim]).split(
        [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )
    cu_rows = attn_metadata.num_seqs + 1
    dev = q.device
    forked = (
        kvh is not None
        and kvh.rows == num_tokens
        and kvh.latent_ptr == latent_cache.data_ptr()
        and q.shape[1] == heads * self.qk_head_dim
    )
    if kvh is not None and not forked:
        kvh.join()
    if forked:
        # Lever 1b: the RoPE kernel's KV half (cache append, bmm scales, offsets) already ran on the aux stream after
        # the latent norm (fork_kv_half_group); only the query RoPE segment is left for the main stream.
        (
            cu_q_seqlens,
            cu_kv_seqlens,
            fmha_scheduler_counter,
            mla_bmm1_scale,
            mla_bmm2_scale,
            quant_q_buffer,
            fused_q,
        ) = kvh.bufs
        from .kernels.qrope_h16 import qrope_h16

        # Lever 1c: the aux-stream KV half's graph node comes after q_b's (q_b was launched in the projection).
        kvh.launch()
        qrope_h16(q, self.mqa.rotary_cos_sin, attn_metadata.kv_lens_cuda_runtime[: attn_metadata.num_seqs],
                  quant_q_buffer, num_tokens // attn_metadata.num_seqs)  # fmt: skip
        # The union call's pre-wait gathers read this step's KV rows: join the KV half here, ahead of w_uk, so it has
        # completed before w_uk's PDL wait returns (w_uk releases its dependents only after that wait).
        kvh.join()
        _STATS["qrope16"] = _STATS.get("qrope16", 0) + 1
        if _STATS["qrope16"] == 1:
            logger.info(
                f"modeling_v2 GLM-5.3 DP x TP4: query RoPE segment on qrope_h16 (KV half forked) at layer "
                f"{self.layer_idx}, {num_tokens} rows"
            )
    else:
        cu_q_seqlens = torch.empty(cu_rows, dtype=torch.int32, device=dev)
        cu_kv_seqlens = torch.empty(cu_rows, dtype=torch.int32, device=dev)
        fmha_scheduler_counter = torch.empty(1, dtype=torch.uint32, device=dev)
        mla_bmm1_scale = torch.empty(2, dtype=torch.float32, device=dev)
        mla_bmm2_scale = torch.empty(1, dtype=torch.float32, device=dev)
        quant_q_buffer = torch.empty(num_tokens, heads, width, dtype=torch.uint8, device=dev)
        fused_q = torch.empty([num_tokens, heads, width], dtype=q.dtype, device=dev)
        # RoPE: q_pe -> FP8 rope segment, k_pe + latent -> FP8 KV cache, scales / offsets; without the q_nope rows
        # (unit quant_scale_qkv) it does not read w_uk's output, so it runs ahead of it.
        self.mqa.mla_rope_generation(
            fused_q, q_pe, latent_cache, attn_metadata, cu_q_seqlens, cu_kv_seqlens, fmha_scheduler_counter,
            mla_bmm1_scale, mla_bmm2_scale, quant_q_buffer, quant_scale_qkv=_unit_scale(dev),
        )  # fmt: skip
    # w_uk: [H, R, 192] x [H, 512, 192]^T -> fused_q[..., :512] (BF16) and quant_q_buffer[..., :512] (e4m3).
    q_nope_t = q_nope.transpose(0, 1)
    q_nope_out = fused_q[..., : self.kv_lora_rank].transpose(0, 1)
    q_nope_fp8 = quant_q_buffer[..., : self.kv_lora_rank].transpose(0, 1)
    _sg().stream_bmm(
        q_nope_t, self.k_b_proj_trans, q_nope_out, _schedule(num_tokens), out_fp8=q_nope_fp8
    )
    if _needs_check(num_tokens):
        if not _check_against_builtin(
            self, q_nope_t, q_pe, latent_cache, attn_metadata, q_nope_out, quant_q_buffer, cu_rows,
            (cu_q_seqlens, cu_kv_seqlens, mla_bmm1_scale, mla_bmm2_scale),
        ):  # fmt: skip
            _STATS["fallback"] += 1
            # Redo the whole call on the built-in path (the RoPE kernel and the cache write are idempotent).
            return MLA.forward_absorption_generation(
                self, q, compressed_kv, k_pe, attn_metadata, output, position_ids=position_ids,
                latent_cache=latent_cache, **kwargs,
            )  # fmt: skip
        _STATS["verified"] += 1
        # The check's own launches now sit between w_uk and the attention: this eager call keeps the prologue wait.
        arm = False
    else:
        arm = True
    _STATS["calls"] += 1
    if _STATS["calls"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 DP x TP4: MLA RoPE ahead of w_uk (stream_bmm, q_nope FP8 from its epilogue), union "
            f"sparse MLA armed for its late PDL wait, at layer {self.layer_idx}, {num_tokens} rows"
        )
    fused_q = fused_q.view([num_tokens, heads * width])
    _h16._UNION["late_token"] = id(self.mqa) if arm else None
    try:
        attn_out_latent = self._attn_forward_gen(
            self.mqa, fused_q, None, None, position_ids, attn_metadata,
            attention_input_type=AttentionInputType.generation_only, out_scale=self.out_scale,
            latent_cache=latent_cache, q_pe=q_pe, cu_q_seqlens=cu_q_seqlens, cu_kv_seqlens=cu_kv_seqlens,
            fmha_scheduler_counter=fmha_scheduler_counter, mla_bmm1_scale=mla_bmm1_scale,
            mla_bmm2_scale=mla_bmm2_scale, quant_q_buffer=quant_q_buffer, helix_v_up=False, **kwargs,
        )  # fmt: skip
    finally:
        _h16._UNION["late_token"] = None
    fused_q = None
    assert (
        attn_out_latent.shape[0] == q.shape[0]
        and attn_out_latent.shape[1] == self.num_heads_tp_cp * self.kv_lora_rank
    )
    attn_out_latent = attn_out_latent.view([-1, self.num_heads_tp_cp, self.kv_lora_rank])
    attn_output = output.view([num_tokens, self.num_heads_tp_cp, self.v_head_dim])
    self._bmm_bf16_out(
        attn_out_latent.transpose(0, 1), self.v_b_proj, self.v_b_proj.transpose(1, 2), attn_output.transpose(0, 1),
        self._locality_domain_v_b_proj_shards,
    )  # fmt: skip
    return output


#: MX item 2 lever 1b: fork the RoPE kernel's KV half onto the aux stream right after the latent norm (dsa_decode's
#: fork hook), leaving only qrope_h16 (the query RoPE segment) on the main chain ahead of w_uk. Bit for bit (the same
#: eager byte-for-byte check covers the query bytes, scales and offsets); off = lever 1's RoPE kernel ahead of w_uk.
_KV_FORK = True
#: Lever 1c: record the fork point right after the latent norm as 1b does, but launch the aux-stream KV half only when
#: the attention call starts (``_KvHalf.launch``), i.e. after q_b has been launched. In the CUDA graph 1b's KV-half
#: node came before q_b's and q_b started ~1 us later than with no fork (nsys, JHB 2422677 n1: q_b 1.70 vs 0.70 us after
#: the norm's start at B3), which ate most of what dropping the RoPE kernel from the chain saves. The same kernels on
#: the same inputs with the same dependencies (the KV half still waits only for the norm), so bit for bit. Only on the
#: shared-top-k layers (no indexer of their own): on a full-indexer layer the attention call starts after the indexer's
#: Q/K kernel, and the main stream runs the indexer's logits and top-k behind w_uk, so a later KV half there would
#: delay the top-k the union waits for; those keep 1b's launch point (q_b has the indexer GEMMs' slack there).
_KV_FORK_AFTER_QB = True

from .d8_switches import apply as _d8_apply_switches  # noqa: E402

_d8_apply_switches(globals(), __name__)


class _KvHalf:
    """One MLA call's aux-stream KV half: its buffers, its completion event, and (lever 1c) its launch while pending."""

    def __init__(self, rows, latent_ptr, bufs, event, pending=None):
        self.rows, self.latent_ptr, self.bufs, self.event = rows, latent_ptr, bufs, event
        self.pending = pending

    def launch(self):
        if self.pending is not None:
            pending, self.pending = self.pending, None
            self.event = pending()

    def join(self):
        self.launch()
        if self.event is not None:
            self.event.wait()
            self.event = None


def _fork_applies(mla, rows, attn_metadata, latent_cache) -> bool:
    num_seqs = attn_metadata.num_seqs
    return (
        _KV_FORK
        and _static_ok(mla)
        and not is_torch_compiling()
        and latent_cache is not None
        and latent_cache.dtype == torch.bfloat16
        and attn_metadata.num_contexts == 0
        and num_seqs > 0
        and rows % num_seqs == 0
        and rows // num_seqs in ROWS_PER_SEQS
        and rows <= ROWS_MAX
        and not getattr(attn_metadata, "has_mixed_precision_high_rows", False)
        and not getattr(attn_metadata, "is_ragged_verify", False)
        and not mla._helix_v_up_before_exchange
        and _CHECKED.get(rows) is not False
    )


def fork_kv_half_group(mla, latent_cache, attn_metadata) -> None:
    """dsa_decode's fork hook for the group's MLA modules: launch the RoPE kernel's KV half (``q_rope_applied``: k_pe
    RoPE + the FP8 latent row into the paged cache, the bmm scales, the offsets) on the aux stream, beside q_b."""
    stale = mla.__dict__.pop("_mx_kv_half", None)
    if stale is not None:
        stale.join()
    if latent_cache is None:
        return
    num_tokens = attn_metadata.num_tokens
    if latent_cache.shape[0] < num_tokens or not _fork_applies(
        mla, num_tokens, attn_metadata, latent_cache
    ):
        return
    from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream

    latent = latent_cache[:num_tokens]
    heads, width = mla.num_heads_tp, mla.kv_lora_rank + mla.qk_rope_head_dim
    dev = latent.device
    cu_rows = attn_metadata.num_seqs + 1
    bufs = (
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.uint32, device=dev),
        torch.empty(2, dtype=torch.float32, device=dev),
        torch.empty(1, dtype=torch.float32, device=dev),
        torch.empty(num_tokens, heads, width, dtype=torch.uint8, device=dev),
        torch.empty([num_tokens, heads, width], dtype=latent.dtype, device=dev),
    )
    cu_q, cu_kv, counter, bmm1, bmm2, quant_q, fused_q = bufs

    def _kv():
        # q_rope_applied: the Q blocks are not launched, so q_pe is never read (any [rows, heads, 64] view will do).
        mla.mqa.mla_rope_generation(
            fused_q, fused_q[..., mla.kv_lora_rank :], latent, attn_metadata, cu_q, cu_kv, counter, bmm1, bmm2,
            quant_q, q_rope_applied=True,
        )  # fmt: skip

    event, pending = None, None
    multi = do_multi_stream() and getattr(mla, "aux_stream", None) is not None
    defer = _KV_FORK_AFTER_QB and getattr(mla.mqa, "indexer", None) is None
    if multi:
        evs = mla._mx_kv_events
        evs[0].record()  # the fork point: right after the latent norm, before q_b

        def _launch():
            with torch.cuda.stream(mla.aux_stream):
                evs[0].wait()
                _kv()
                evs[1].record()
            return evs[1]

        if defer:
            pending = _launch
        else:
            event = _launch()
    else:
        _kv()
    mla._mx_kv_half = _KvHalf(num_tokens, latent.data_ptr(), bufs, event, pending)
    key = "inline" if not multi else ("aux_after_qb" if defer else "aux")
    _STATS["forks_" + key] = _STATS.get("forks_" + key, 0) + 1
    if _STATS["forks_" + key] == 1:
        where = {"inline": "inline (no multi-stream)", "aux": "aux stream", "aux_after_qb": "aux stream, launched "
                 "after q_b (shared-top-k layer)"}[key]  # fmt: skip
        logger.info(
            f"modeling_v2 GLM-5.3 DP x TP4: RoPE KV half forked onto the aux stream after the latent norm at layer "
            f"{mla.layer_idx}, {num_tokens} rows ({where})"
        )


_FORK_HOOKED = False


def _hook_fork() -> None:
    """Route the DEP target's dsa_decode fork hook to fork_kv_half_group for the modules that opted in."""
    global _FORK_HOOKED
    if _FORK_HOOKED:
        return
    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import dsa_decode as _dsa

    builtin = _dsa.fork_kv_half

    def _dispatch(mla, latent_cache, attn_metadata):
        if mla.__dict__.get("_mx_kv_ok", False):
            return fork_kv_half_group(mla, latent_cache, attn_metadata)
        return builtin(mla, latent_cache, attn_metadata)

    _dsa.fork_kv_half = _dispatch
    _FORK_HOOKED = True


def enable_rope_ahead_of_wuk_group(model: torch.nn.Module, rows_max=None) -> int:
    """Route ``forward_absorption_generation`` of every MLA module of ``model`` with the group's 16 heads through
    ``_forward_absorption_generation_group``; returns how many. The static checks run on the first call.
    ``rows_max`` (Q-RQ2u, union off) raises the served verify rows from ``ROWS_MAX``."""
    global ROWS_MAX
    if rows_max is not None:
        from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels.stream_gemm.gemm import MAX_ROWS

        ROWS_MAX = min(int(rows_max), MAX_ROWS)
        logger.info(
            f"modeling_v2 GLM-5.3 DP x TP4: RQ2 without the union sparse MLA, up to {ROWS_MAX} verify rows"
        )
    count = 0
    for module in model.modules():
        if isinstance(module, MLA) and getattr(module, "num_heads_tp", None) == W_UK[0]:
            if "forward_absorption_generation" in module.__dict__:
                continue
            module.forward_absorption_generation = types.MethodType(
                _forward_absorption_generation_group, module
            )
            if _KV_FORK:
                module._mx_kv_ok = True
                module._mx_kv_events = (torch.cuda.Event(), torch.cuda.Event())
            count += 1
    if count and _KV_FORK:
        _hook_fork()
    return count


__all__ = ["enable_rope_ahead_of_wuk_group"]
