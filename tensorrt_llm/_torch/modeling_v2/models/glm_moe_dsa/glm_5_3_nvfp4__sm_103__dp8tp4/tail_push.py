# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The row-slice MoE layer's tail with the group all-gather's push folded in (GB300, SM103).

Without the fold a row-slice MoE layer ends with two launches: the MegaMoE target's ``topk_reduce_add_rmsnorm`` (top-k
reduce + shared add + residual add + next RMSNorm of this rank's ``w`` rows, written into the shared-expert buffer)
and ``GroupAllGatherRowsKernel`` (each owned row read back, sanitized and stored into every peer's Lamport slot and
the gathered output; each peer row polled and copied). Here the tail's CTA of row ``i`` stores its normalized row,
sanitized (``-0.0`` -> ``+0.0``) as the gather does, straight into this rank's region of every peer's current slot and
into the gathered output's own block ``[r * w + i]``; the gather then only polls and copies the peer rows
(``GroupAllGatherRowsKernel(pre_pushed=True)``), clears the previous slot and advances the slot counter as before.
The pushes leave as each row is normalized instead of after the gather's launch and PDL wait.

Same arithmetic and the same bytes as the two launches (the tail is ``TopkReduceAddRMSNormKernel``'s body; the slot,
region and sanitization are the gather's): the gathered rows and the residual are bit for bit the unfolded path's.
The slot is read from the workspace's counter after the tail's PDL wait; the previous launch of the workspace (this
layer's reduce-scatter) has completed by then, so the counter names the gather's slot, which every peer cleared two
launches earlier.
"""

from __future__ import annotations

import functools
from typing import List

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
from flashinfer.norm.utils import row_reduce_sum_multirow

from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.topk_reduce_add_rmsnorm import (
    TopkReduceAddRMSNormKernel,
    _num_threads,
)
from . import group_transitions as gt

_VEC = gt._VEC
_ALIGN = gt._ALIGN
# Measurement only (vprof/MOE.md, gap M "tail made free" removal oracle; never on in a counted run): the tail keeps its
# launch, grid, PDL wait and the gather's push of every row to every peer and the gathered output, but drops its work:
# no plane (top-k) loads, no reduce, no residual add / store, no RMSNorm. The row pushed is the shared-expert output,
# sanitized. Outputs are wrong (finite); read it against a routing control (modeling.py ``_P3_MOE_INPUT``).
_M_TAIL_ORACLE = False


class TopkReduceAddRMSNormPushKernel(TopkReduceAddRMSNormKernel):
    """``TopkReduceAddRMSNormKernel`` whose output rows go to the group all-gather's slot and output (see module)."""

    def __init__(
        self,
        hidden_size: int,
        num_topk: int,
        num_experts: int,
        num_threads: int,
        local_rank: int,
        world: int,
        oracle_free: bool = False,
    ):
        super().__init__(hidden_size, num_topk, num_experts, num_threads)
        self.local_rank = local_rank
        self.world = world
        self.oracle_free = oracle_free

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mIdx: cute.Tensor,
        mScore: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mOut: cute.Tensor,
        buffers: List[cute.Tensor],
        signal_state: cute.Tensor,
        M: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mPlane,
            mIdx,
            mScore,
            mShared,
            mResidual,
            mW,
            mOut,
            buffers,
            signal_state,
            M,
            eps,
            enable_pdl,
        ).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPlane: cute.Tensor,
        mIdx: cute.Tensor,
        mScore: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mOut: cute.Tensor,
        buffers: List[cute.Tensor],
        signal_state: cute.Tensor,
        width: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        H = self.H
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_experts: cutlass.Constexpr[int] = self.num_experts
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        ref_threads_per_row: cutlass.Constexpr[int] = self.ref_threads_per_row
        ref_warps_per_row: cutlass.Constexpr[int] = self.ref_warps_per_row
        ref_vec_blocks: cutlass.Constexpr[int] = self.ref_vec_blocks
        LOCAL_RANK: cutlass.Constexpr[int] = self.local_rank
        WORLD: cutlass.Constexpr[int] = self.world
        weight_bias = self.weight_bias

        smem = cutlass.utils.SmemAllocator()
        sH = smem.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((1, ref_warps_per_row)), byte_alignment=4
        )
        sRstd = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=4)
        vH = cute.zipped_divide(sH, (_VEC,))

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        gW = cute.zipped_divide(mW, (_VEC,))
        gShared = cute.zipped_divide(mShared[row, None], (_VEC,))
        gResidual = cute.zipped_divide(mResidual[row, None], (_VEC,))
        gPlane = cute.zipped_divide(mPlane[row, None, None], (num_topk, _VEC))
        buffer_arrays = [cutlass.make_array_view(b) for b in buffers]
        out_array = cutlass.make_array_view(mOut)
        numel_i64 = Int64(cute.size(buffers[0], mode=[2]))

        w_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gW[(None,), v], vec_bytes), w_vec[None, i])

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # The gather's slot: the workspace counter after the previous launch (this layer's reduce-scatter).
        state_signal_ptr = (signal_state.iterator + Int64(gt._SIGNAL_VALUE)).llvm_ptr
        signal_i64 = Int64(cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu"))
        ping_base = (signal_i64 % Int64(gt._PING_PONG)) * Int64(WORLD) * numel_i64
        row_base = Int64(row) * Int64(H)
        out_base = (Int64(LOCAL_RANK) * Int64(width) + Int64(row)) * Int64(H)

        if cutlass.const_expr(self.oracle_free):
            # Removal oracle: push the shared row as-is (no reduce, no residual, no norm).
            for i in cutlass.range_constexpr(vectors_per_thread):
                v = tidx + i * num_threads
                sv = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                cute.copy(bf16_atom, _aligned(gShared[(None,), v], vec_bytes), sv)
                clean = gt._sanitize(sv)
                for target in cutlass.range_constexpr(WORLD):
                    if cutlass.const_expr(target != LOCAL_RANK):
                        buffer_arrays[target].store(
                            clean[0:_VEC, cutlass.align(_ALIGN)],
                            ping_base + Int64(LOCAL_RANK) * numel_i64 + row_base + Int64(v * _VEC),
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                out_array.store(
                    clean[0:_VEC, cutlass.align(_ALIGN)],
                    out_base + Int64(v * _VEC),
                    _VEC,
                    alignment=_ALIGN,
                )
        else:
            score_reg = cute.make_rmem_tensor((num_topk,), Float32)
            cute.autovec_copy(mScore[row, None], score_reg)
            idx_reg = cute.make_rmem_tensor((num_topk,), mIdx.element_type)
            cute.autovec_copy(mIdx[row, None], idx_reg)

            terms = cute.make_rmem_tensor((_VEC, num_topk, vectors_per_thread), cutlass.BFloat16)
            shared_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
            residual_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
            for i in cutlass.range_constexpr(vectors_per_thread):
                v = tidx + i * num_threads
                plane_vec = gPlane[(None, None), (0, v)]
                for k in cutlass.range_constexpr(num_topk):
                    cute.copy(bf16_atom, _aligned(plane_vec[k, None], vec_bytes), terms[None, k, i])
                cute.copy(bf16_atom, _aligned(gShared[(None,), v], vec_bytes), shared_vec[None, i])
                cute.copy(
                    bf16_atom, _aligned(gResidual[(None,), v], vec_bytes), residual_vec[None, i]
                )

            h_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), Float32)
            for i in cutlass.range_constexpr(vectors_per_thread):
                v = tidx + i * num_threads
                acc = cute.make_rmem_tensor((_VEC,), Float32)
                for k in cutlass.range_constexpr(num_topk):
                    expert = idx_reg[k]
                    valid_route = (expert >= 0) & (expert < num_experts)
                    term = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                    term.fill(0)
                    if valid_route:
                        term.store(terms[None, k, i].load())
                    if not valid_route:
                        score_reg[k] = Float32(0)
                    score = Float32(score_reg[k])
                    for j in cutlass.range_constexpr(0, _VEC, 2):
                        value_pair = (Float32(term[j]), Float32(term[j + 1]))
                        if cutlass.const_expr(k != 0):
                            acc[j], acc[j + 1] = cute.arch.fma_packed_f32x2(
                                value_pair, (score, score), (acc[j], acc[j + 1])
                            )
                        else:
                            acc[j], acc[j + 1] = cute.arch.fma_packed_f32x2(
                                value_pair, (score, score), (Float32(0.0), Float32(0.0))
                            )
                routed = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                routed.store(acc.load().to(cutlass.BFloat16))
                moe_f32 = cute.make_rmem_tensor((_VEC,), Float32)
                for j in cutlass.range_constexpr(_VEC):
                    moe_f32[j] = Float32(shared_vec[j, i]) + Float32(routed[j])
                moe = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                moe.store(moe_f32.load().to(cutlass.BFloat16))
                h = moe.load().to(Float32) + residual_vec[None, i].load().to(Float32)
                h_vec[None, i].store(h)
                residual_out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                residual_out.store(h.to(cutlass.BFloat16))
                cute.copy(bf16_atom, residual_out, _aligned(gResidual[(None,), v], vec_bytes))
                cute.autovec_copy(h_vec[None, i], vH[(None,), v])

            cute.arch.barrier()
            if warp_idx < ref_warps_per_row:
                fragment = cute.make_rmem_tensor((_VEC, ref_vec_blocks), Float32)
                for b in cutlass.range_constexpr(ref_vec_blocks):
                    cute.autovec_copy(
                        vH[(None,), tidx + b * ref_threads_per_row], fragment[None, b]
                    )
                h_rows = fragment.load()
                h_sq = h_rows * h_rows
                sum_sq = row_reduce_sum_multirow(
                    h_sq, ref_threads_per_row, reduction_buffer, None, 1
                )
                mean_sq = sum_sq / Float32(H)
                rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
                if tidx == 0:
                    sRstd[0] = rstd
            else:
                cute.arch.barrier()

            cute.arch.barrier()
            rstd = sRstd[0]

            for i in cutlass.range_constexpr(vectors_per_thread):
                v = tidx + i * num_threads
                w = w_vec[None, i].load().to(Float32)
                y = h_vec[None, i].load() * rstd * (w + Float32(weight_bias))
                out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                out.store(y.to(cutlass.BFloat16))
                clean = gt._sanitize(out)
                for target in cutlass.range_constexpr(WORLD):
                    if cutlass.const_expr(target != LOCAL_RANK):
                        buffer_arrays[target].store(
                            clean[0:_VEC, cutlass.align(_ALIGN)],
                            ping_base + Int64(LOCAL_RANK) * numel_i64 + row_base + Int64(v * _VEC),
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                out_array.store(
                    clean[0:_VEC, cutlass.align(_ALIGN)],
                    out_base + Int64(v * _VEC),
                    _VEC,
                    alignment=_ALIGN,
                )


def _aligned(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    return gt._aligned(tensor, byte_alignment)


@functools.cache
def _compile_tail_push(
    hidden_size: int,
    num_topk: int,
    num_experts: int,
    idx_dtype: torch.dtype,
    local_rank: int,
    world: int,
    enable_pdl: bool,
    oracle_free: bool = False,
):
    reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    num_threads = _num_threads(hidden_size, reference.threads_per_row)
    kernel_obj = TopkReduceAddRMSNormPushKernel(
        hidden_size, num_topk, num_experts, num_threads, local_rank, world, oracle_free
    )
    cute_idx_dtype = {torch.int64: cutlass.Int64, torch.int32: cutlass.Int32}[idx_dtype]
    sym_m = cute.sym_int32()
    rows = cute.sym_int32()
    numel = cute.sym_int32(divisibility=_VEC)
    return cute.compile(
        kernel_obj,
        cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16,
            (sym_m, num_topk, hidden_size),
            stride_order=(2, 1, 0),
            assumed_align=16,
        ),
        cute.runtime.make_fake_compact_tensor(
            cute_idx_dtype, (sym_m, num_topk), stride_order=(1, 0), assumed_align=16
        ),
        cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (sym_m, num_topk), stride_order=(1, 0), assumed_align=16
        ),
        gt._fake(cutlass.BFloat16, (sym_m, hidden_size)),
        gt._fake(cutlass.BFloat16, (sym_m, hidden_size)),
        gt._fake(cutlass.BFloat16, (hidden_size,)),
        gt._fake(cutlass.BFloat16, (rows, hidden_size)),
        [gt._fake(cutlass.BFloat16, (gt._PING_PONG, world, numel)) for _ in range(world)],
        gt._fake(cutlass.Int32, (gt._SIGNAL_STATE_SIZE,), 4),
        Int32(1),
        Float32(1e-6),
        enable_pdl,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def tail_push_allgather(
    workspace: "gt.GroupWorkspace",
    plane: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``topk_reduce_add_rmsnorm(plane, ..., shared, residual, weight, eps)`` then
    ``workspace.allgather_rows(shared)``, with the gather's push in the tail (see module). ``residual`` is updated in
    place; ``shared`` is read only. Returns the gathered rows ``[world * w, H]``."""
    width, hidden = int(shared.shape[0]), int(shared.shape[1])
    out = torch.empty((width * workspace.world, hidden), dtype=shared.dtype, device=shared.device)
    if width == 0:
        return out
    if width > workspace.max_width or hidden != workspace.hidden:
        raise ValueError(f"{width} x {hidden} rows exceed the workspace region")
    tail = _compile_tail_push(
        hidden,
        int(plane.shape[1]),
        int(num_experts),
        topk_idx.dtype,
        workspace.rank_in_group,
        workspace.world,
        workspace.enable_pdl,
        _M_TAIL_ORACLE,
    )
    tail(
        plane,
        topk_idx,
        topk_weights,
        shared,
        residual,
        weight,
        out,
        workspace.peer_buffers,
        workspace.state,
        width,
        eps,
    )
    gather = gt._compile_ag(
        hidden, workspace.rank_in_group, workspace.world, workspace.enable_pdl, True
    )
    gather(shared, out, workspace.peer_buffers, workspace.state, width)
    return out


def precompile_tail_push(
    workspace, num_topk: int, num_experts: int, idx_dtype: torch.dtype
) -> None:
    _compile_tail_push(
        workspace.hidden,
        num_topk,
        num_experts,
        idx_dtype,
        workspace.rank_in_group,
        workspace.world,
        workspace.enable_pdl,
        _M_TAIL_ORACLE,
    )
    gt._compile_ag(
        workspace.hidden, workspace.rank_in_group, workspace.world, workspace.enable_pdl, True
    )


__all__ = ["TopkReduceAddRMSNormPushKernel", "precompile_tail_push", "tail_push_allgather"]
