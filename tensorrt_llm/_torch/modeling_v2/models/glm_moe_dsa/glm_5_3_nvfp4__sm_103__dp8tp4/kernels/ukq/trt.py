# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P2C: UkQpack (``glm53_uk_qpack.py``, vendored) on TRT-LLM's decode tensors, bit for bit TRT-LLM's built-in.

The built-in decode query chain after q_b is the w_uk head BMM (cuBLAS, BF16 out) and the MLA RoPE kernel
(``applyMLARopeAndAssignQKVKernelGeneration``: q_nope -> E4M3 at unit scale, q_pe RoPE -> BF16 -> E4M3, the KV row);
the KV half runs on the aux stream (``mla_qrope_group``'s fork). UkQpack does the query side in one launch: a tcgen05
swap-AB batched GEMM (kernel-M = w_uk's 512 output columns in 64-row tiles, kernel-N = the verify rows, kernel-L = the
16 heads; grid 8 x 1 x 16 = 128 CTAs; one K slice per CTA, FP32 accumulation in K order) whose epilogue stores
``e4m3(bf16(acc) * (1 / q_scale))`` straight into the packed query, with the q_pe RoPE on the CTAs' idle warp 3.
The weights load before the PDL wait (A-DMA warp, which also releases the dependents once they are issued); q_nope
(B-DMA warp) and q_pe (warp 3) load after it.

What changes here (``UkQpackTrt``): only warp 3's q_pe work (``qpe_warp``):

* positions: row ``r`` sits at ``kv_lens[r // rps] - rps + r % rps`` (TRT-LLM's verify layout, as qchain / qrope_h16),
  not a per-row position tensor;
* the rotary table is TRT-LLM's ``rotary_cos_sin`` viewed as [positions, 128] FP32: pair ``j`` (q_pe[2j], q_pe[2j+1])
  takes (cos, sin) = (T[pos, 2j], T[pos, 2j + 1]); UkQpack's table is [positions, 64] with cos | sin halves;
* the arithmetic is the RoPE kernel's as built (``qrope_ptx.rope_fp8x8``, one pair): x' = fma(c, x, -rn(s y)),
  y' = fma(s, x, rn(c y)), both rounded to BF16, then E4M3 of the BF16 values. The reference fused_q computes
  y' = fma(y, c, rn(x s)) and converts the FP32 values to E4M3 directly: not TRT-LLM's bits.

The GEMM part is UkQpack's unchanged; with ``q_scale`` = 1 (TRT-LLM's FP8 query is unit-scale: ``mla_qrope_group``'s
static check) its epilogue is ``e4m3(bf16(acc))``, the RoPE kernel's q_nope pack of the cuBLAS BMM's BF16 output.
"""

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Uint8, Uint16
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op

from . import glm53_uk_qpack as _ukq
from .glm53_splitk_gemm import (
    SplitKTactic,
    _arch,
    _detect_leading_dim,
    _from_dlpack_dynamic,
    _smem_capacity_bytes,
    validate_tactic,
)

HEADS = 16
NOPE = 192  # qk_nope_head_dim
ROPE = 64  # qk_rope_head_dim
QK = NOPE + ROPE  # q_b output columns per head
LORA = 512  # kv_lora_rank
Q_STRIDE = LORA + ROPE  # 576: packed FP8 query per head
TABLE = 128  # FP32 values per position in TRT-LLM's rotary table (64 (cos, sin) pairs; pairs 0-31 serve q_pe)
MAX_ROWS = 64


@dsl_user_op
def rope_pair_fp8(x: Float32, y: Float32, c: Float32, s: Float32, *, loc=None, ip=None) -> Uint16:
    """One q_pe pair (x = q[2j], y = q[2j + 1]) with its (cos, sin) into two E4M3 bytes, x' in the low byte: the
    arithmetic of ``qrope_ptx.rope_fp8x8`` (the built-in RoPE kernel's SASS) for one pair. One asm block, so nothing
    is contracted or reordered."""
    out = llvm.inline_asm(
        T.i16(),
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (x, y, c, s)],
        "{\n\t.reg .f32 t, rx, ry;\n\t.reg .b32 b, u;\n\t"
        "mul.rn.f32 t, $4, $2;\n\tneg.f32 t, t;\n\tfma.rn.f32 rx, $3, $1, t;\n\t"
        "mul.rn.f32 t, $3, $2;\n\tfma.rn.f32 ry, $4, $1, t;\n\t"
        "cvt.rn.bf16x2.f32 b, ry, rx;\n\t"
        "shl.b32 u, b, 16;\n\tmov.b32 rx, u;\n\tand.b32 u, b, 0xffff0000;\n\tmov.b32 ry, u;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 $0, ry, rx;\n\t}",
        "=h,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
    )
    return Uint16(out)


class UkQpackTrt(_ukq.UkQpackKernel):
    """``UkQpackKernel`` with TRT-LLM's q_pe RoPE (positions, table, arithmetic); ``rows_per_seq`` is compiled in."""

    def __init__(self, *, rows_per_seq: int, **kw):
        super().__init__(**kw)
        self.rows_per_seq = rows_per_seq

    @cute.jit
    def qpe_warp(self, positions: cute.Tensor, q_pe: cute.Tensor, q_pe_rope_cache: cute.Tensor,
                 q_scale: cute.Tensor, mqa_output: cute.Tensor, cta_linear, num_ctas):  # fmt: skip
        """UkQpack's qpe_warp (token-major: warp w serves token w // wpt and heads (w % wpt) + k wpt, one RoPE pair per
        lane) with ``positions`` = the per-sequence KV lengths (int32), ``q_pe_rope_cache`` = TRT-LLM's [positions,
        128] FP32 table and ``rope_pair_fp8``'s arithmetic. The query scale is 1 (not applied)."""
        rps = self.rows_per_seq
        lane_id = cute.arch.lane_idx()
        cute.arch.griddepcontrol_wait()
        num_tokens = mqa_output.shape[0]
        wpt = num_ctas // num_tokens
        for token_id in cutlass.range(cta_linear // wpt, num_tokens, num_ctas // wpt, unroll=1):
            seq = token_id // rps
            pos = positions[seq] - rps + (token_id - seq * rps)
            h0 = cta_linear % wpt
            q0s = cute.make_rmem_tensor(self.max_heads_per_warp, Float32)
            q1s = cute.make_rmem_tensor(self.max_heads_per_warp, Float32)
            for k in cutlass.range_constexpr(self.max_heads_per_warp):
                head_id = h0 + k * wpt
                if head_id < self.num_heads:
                    q0s[k] = q_pe[token_id, head_id, 2 * lane_id].to(Float32)
                    q1s[k] = q_pe[token_id, head_id, 2 * lane_id + 1].to(Float32)
            r_cos = q_pe_rope_cache[pos, 2 * lane_id].to(Float32)
            r_sin = q_pe_rope_cache[pos, 2 * lane_id + 1].to(Float32)
            for k in cutlass.range_constexpr(self.max_heads_per_warp):
                head_id = h0 + k * wpt
                if head_id < self.num_heads:
                    pair = rope_pair_fp8(q0s[k], q1s[k], r_cos, r_sin)
                    mqa_output[token_id, head_id, 512 + 2 * lane_id] = Uint8(pair & Uint16(0xFF))
                    mqa_output[token_id, head_id, 513 + 2 * lane_id] = Uint8(pair >> Uint16(8))


def tactic_for(rows: int) -> SplitKTactic:
    """The reference ``uk_qpack`` tactic (glm53_decode_gemm): 64-column tiles, the smallest token tile >= rows, split 1,
    3 stages of K 64 (K = 192)."""
    mma_n = next(n for n in (8, 16, 32, 48, 64) if n >= rows)
    return SplitKTactic(64, mma_n, 1, 3, cta_k=64)


_COMPILED = {}
_UNIT = {}
_DUMMY_W = {}


def _dyn(t: torch.Tensor, align: int):
    return _from_dlpack_dynamic(t, _ukq._detect_leading_dim_any(t), assumed_align=align)


def _unit(dev) -> torch.Tensor:
    t = _UNIT.get(dev)
    if t is None:
        t = _UNIT[dev] = torch.ones(1, dtype=torch.float32, device=dev)
    return t


def _dummy(dev) -> torch.Tensor:
    t = _DUMMY_W.get(dev)
    if t is None:
        t = _DUMMY_W[dev] = torch.zeros(1, 4, dtype=torch.float32, device=dev)
    return t


def ukq_trt(q: torch.Tensor, w_uk: torch.Tensor, quant_q: torch.Tensor, cos_sin: torch.Tensor, kv_lens: torch.Tensor,
            rows_per_seq: int) -> None:  # fmt: skip
    """quant_q[r, h, :512] = e4m3(bf16(q_nope[r, h] @ w_uk[h].T)); quant_q[r, h, 512:] = the RoPE kernel's q_pe bytes.

    ``q`` [>= R, 4096] BF16 rows (q_b's output, 16 heads x (192 nope | 64 rope), unit column stride, 16-byte aligned);
    ``w_uk`` [16, 512, 192] BF16 contiguous (``k_b_proj_trans``); ``quant_q`` [R, 16, 576] one byte per element,
    contiguous; ``cos_sin`` TRT-LLM's rotary table (FP32, 128 values per position); ``kv_lens`` int32 per sequence;
    ``rows_per_seq`` verify rows per sequence. On the current stream, PDL launch."""
    rows = int(quant_q.shape[0])
    assert 1 <= rows <= MAX_ROWS and rows % rows_per_seq == 0, (rows, rows_per_seq)
    assert (
        q.dtype == torch.bfloat16
        and q.shape[1] == HEADS * QK
        and q.stride(1) == 1
        and q.shape[0] >= rows
    )
    assert q.data_ptr() % 16 == 0 and (q.stride(0) * 2) % 16 == 0
    assert (
        w_uk.dtype == torch.bfloat16
        and w_uk.is_contiguous()
        and tuple(w_uk.shape) == (HEADS, LORA, NOPE)
    )
    assert (
        quant_q.element_size() == 1
        and quant_q.is_contiguous()
        and tuple(quant_q.shape[1:]) == (HEADS, Q_STRIDE)
    )
    assert (
        cos_sin.dtype == torch.float32 and cos_sin.is_contiguous() and cos_sin.numel() % TABLE == 0
    )
    assert (
        kv_lens.dtype == torch.int32
        and kv_lens.dim() == 1
        and kv_lens.numel() >= rows // rows_per_seq
    )
    dev = quant_q.device
    qv = q[:rows].view(rows, HEADS, QK)
    q_nope_t = qv[..., :NOPE].transpose(0, 1)  # [H, M, P]
    q_pe = qv[..., NOPE:]  # [M, H, 64]
    mqa_u8 = quant_q.view(torch.uint8)
    out = mqa_u8[:, :, :LORA].transpose(0, 1)  # [H, M, L]
    # run_uk_qpack's operand views: a = W_UK [H, L, P], b = q_nope [H, P, M], c = out [H, L, M].
    tensors = (w_uk, q_nope_t.transpose(-2, -1), out.transpose(-2, -1))
    leading = tuple(_detect_leading_dim(t) for t in tensors)
    table = cos_sin.view(-1, TABLE)
    kvl = kv_lens[: rows // rows_per_seq]
    unit, dummy = _unit(dev), _dummy(dev)
    args = tuple(_from_dlpack_dynamic(t, ld) for t, ld in zip(tensors, leading)) + (
        _dyn(kvl, 4), _dyn(q_pe, 16), _dyn(table, 4), _dyn(unit, 4), _dyn(mqa_u8, 16),
        _dyn(q_pe, 16), _dyn(table, 4), _dyn(dummy, 4), _dyn(mqa_u8, 16), _dyn(dummy, 4),
    )  # fmt: skip
    tactic = tactic_for(rows)
    key = (dev.index, tactic, rows_per_seq, leading)
    fn = _COMPILED.get(key)
    if fn is None:
        validate_tactic(tactic, rows, LORA, NOPE, smem_capacity=_smem_capacity_bytes(dev.index))
        gemm = UkQpackTrt(
            rows_per_seq=rows_per_seq, tactic=tactic, num_heads=HEADS, num_idx_heads=0, has_indexer=False,
            index_rope_interleave=False, arch=_arch(dev.index),
        )  # fmt: skip
        with torch.cuda.device(dev):
            fn = cute_ext.compile(
                _ukq._uk_call,
                gemm,
                *args,
                Float32(0.0),
                _cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
            )
        _COMPILED[key] = fn
    with torch.cuda.device(dev):
        fn(*args, Float32(0.0), _cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream))


def ukq_reference(q: torch.Tensor, w_uk: torch.Tensor, quant_q: torch.Tensor, positions: torch.Tensor,
                  rope_cache: torch.Tensor) -> None:  # fmt: skip
    """The vendored kernel as the reference serves it (``run_uk_qpack``, its own q_pe arithmetic; lab comparisons only):
    ``positions`` int64 per row, ``rope_cache`` [positions, 64] FP32 (cos | sin), unit query scale."""
    rows = int(quant_q.shape[0])
    qv = q[:rows].view(rows, HEADS, QK)
    _ukq.run_uk_qpack(
        w_uk.transpose(1, 2), qv[..., :NOPE].transpose(0, 1), qv[..., NOPE:], positions, rope_cache,
        _unit(quant_q.device), quant_q.view(torch.float8_e4m3fn), tactic_for(rows),
    )  # fmt: skip


__all__ = ["MAX_ROWS", "UkQpackTrt", "rope_pair_fp8", "tactic_for", "ukq_trt", "ukq_reference"]
