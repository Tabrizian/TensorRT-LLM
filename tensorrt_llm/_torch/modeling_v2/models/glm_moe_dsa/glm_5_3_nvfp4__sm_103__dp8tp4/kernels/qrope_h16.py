# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The query RoPE segment of the 16-head FP8 query, alone (MX item 2, lever 1b).

``qrope_h16`` writes ``quant_q_buffer[..., 512:]`` (e4m3 of q_pe after RoPE at each row's position) for every row of
an MTP verify batch, one CTA per row, 8 lanes per head: the DEP target's ``qrope_fp8`` (``sparse_mla_union_h64``, the
sparse MLA kernel's in-kernel query arithmetic, bit for bit the native generation RoPE) on the attention-DP group's 16
heads. With it the RoPE kernel's KV half (cache append, bmm scales, offsets; ``q_rope_applied=True``) can run on the
aux stream right after the latent norm, and only this small kernel stays on the main chain ahead of w_uk.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass.experimental import primitives as prims

from ...glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels import qrope_ptx as _qp
from ...glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels import sparse_mla_union_h64 as _h64

ROW_HEADS: int = 16
KV_STRIDE: int = _h64.KV_STRIDE
L: int = _h64.L
QROPE_HEAD_DIM: int = _h64.QROPE_HEAD_DIM
QROPE_NOPE: int = _h64.QROPE_NOPE
QROPE_TABLE_FLOAT2: int = _h64.QROPE_TABLE_FLOAT2


@cute.jit
def _qrope_load16(q_src, cos_sin, qrow, pos, head, vec):
    """``_h64._qrope_load`` on 16 heads: the lane's 16-byte q_pe vector and its 4 (cos, sin) pairs."""
    cs_addr = cos_sin.iterator.toint() + (
        cutlass.Int64(pos) * cutlass.Int64(QROPE_TABLE_FLOAT2)
        + cutlass.Int64(vec * cutlass.Int32(4))
    ) * cutlass.Int64(8)
    cs = _qp.ld_global_v4_f32(cs_addr) + _qp.ld_global_v4_f32(cs_addr + cutlass.Int64(16))
    q_addr = q_src.iterator.toint() + (
        (cutlass.Int64(qrow) * cutlass.Int64(ROW_HEADS) + cutlass.Int64(head))
        * cutlass.Int64(QROPE_HEAD_DIM)
        + cutlass.Int64(cutlass.Int32(QROPE_NOPE) + vec * cutlass.Int32(8))
    ) * cutlass.Int64(2)
    return _qp.ld_global_v4_u32(q_addr), cs


@cute.kernel
def _qrope_h16_kernel(
    q_src: cute.Tensor,
    cos_sin: cute.Tensor,
    kv_lens: cute.Tensor,
    quant_q: cute.Tensor,
    rows_per_seq: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    qrow, _, _ = cute.arch.block_idx()
    prims.griddepcontrol(prims.GridDepAction.WAIT)
    seq = qrow // cutlass.Int32(rows_per_seq)
    pos = kv_lens[seq] - cutlass.Int32(rows_per_seq) + (qrow - seq * cutlass.Int32(rows_per_seq))
    vec = tidx % cutlass.Int32(8)
    head = tidx // cutlass.Int32(8)
    w, cs = _qrope_load16(q_src, cos_sin, qrow, pos, head, vec)
    out = _qp.rope_fp8x8(w[0], w[1], w[2], w[3], cs)
    q_row = quant_q.iterator.toint() + cutlass.Int64(qrow) * cutlass.Int64(ROW_HEADS * KV_STRIDE)
    _qp.st_global_v2_u32(
        q_row
        + cutlass.Int64(
            head * cutlass.Int32(KV_STRIDE) + cutlass.Int32(L) + vec * cutlass.Int32(8)
        ),
        out[0],
        out[1],
    )
    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def _launch_qrope_h16(
    q_src: cute.Tensor,
    cos_sin: cute.Tensor,
    kv_lens: cute.Tensor,
    quant_q: cute.Tensor,
    num_rows: cutlass.Int32,
    stream: cuda_driver.CUstream,
    rows_per_seq: cutlass.Constexpr[int],
) -> None:
    _qrope_h16_kernel(q_src, cos_sin, kv_lens, quant_q, rows_per_seq).launch(
        grid=(num_rows, 1, 1),
        block=(ROW_HEADS * 8, 1, 1),
        stream=stream,
        use_pdl=True,
    )


_CACHE: dict = {}


def _compile(rows_per_seq: int, device_index: int):
    key = (device_index, rows_per_seq)
    fn = _CACHE.get(key)
    if fn is None:
        cutlass.cuda.initialize_cuda_context(device_index)
        make_fake = cute.runtime.make_fake_compact_tensor
        fn = cute.compile(
            _launch_qrope_h16,
            make_fake(
                cutlass.BFloat16, (cute.sym_int64(), ROW_HEADS, QROPE_HEAD_DIM), stride_order=(2, 1, 0),
                assumed_align=16,
            ),
            make_fake(cutlass.Float32, (cute.sym_int64(),), stride_order=(0,), assumed_align=16),
            make_fake(cutlass.Int32, (cute.sym_int64(),), stride_order=(0,), assumed_align=4),
            make_fake(
                cutlass.Uint8, (cute.sym_int64(), ROW_HEADS, KV_STRIDE), stride_order=(2, 1, 0), assumed_align=16
            ),
            cutlass.Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            int(rows_per_seq),
            options=_h64._base._compile_options(),
        )  # fmt: skip
        _CACHE[key] = fn
    return fn


def qrope_h16(q: torch.Tensor, cos_sin: torch.Tensor, kv_lens: torch.Tensor, quant_q_buffer: torch.Tensor,
              rows_per_seq: int) -> None:  # fmt: skip
    """``quant_q_buffer[..., 512:]`` [rows, 16, 576] e4m3 from ``q`` (q_b's output, [rows, 16 x 256] BF16) at each row's
    position (``kv_lens[seq] - rows_per_seq + r``), on the current stream."""
    total_q = int(quant_q_buffer.shape[0])
    q3 = q.view(-1, ROW_HEADS, QROPE_HEAD_DIM)
    if (
        q3.dtype != torch.bfloat16
        or q3.shape[0] < total_q
        or not q3.is_contiguous()
        or q3.data_ptr() % 16
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or cos_sin.data_ptr() % 16
        or kv_lens.dtype != torch.int32
        or total_q % rows_per_seq
        or kv_lens.numel() < total_q // rows_per_seq
    ):
        raise ValueError("qrope_h16: unsupported layout")
    device_index = _h64._base._device_index(quant_q_buffer)
    qq = _h64._base._as_uint8_storage(quant_q_buffer, name="quant_q_buffer").reshape(
        total_q, ROW_HEADS, KV_STRIDE
    )
    _compile(int(rows_per_seq), device_index)(
        q3, cos_sin.view(-1), kv_lens, qq, total_q, _h64._base._current_stream(device_index)
    )


__all__ = ["qrope_h16"]
