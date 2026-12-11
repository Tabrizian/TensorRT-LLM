# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
"""P4 (Q4): the next attention's fused A projection on this rank's own rows, pushed into the group all-gather slot
from the GEMM epilogue, and the MLA-A norm polling that slot (GB300, SM103, DP8xTP4 row-slice MoE layers).

Today a row-slice MoE layer ends ``tail (push 6144-wide rows) -> GroupAllGatherRows (poll, copy) -> fused A on all R
group rows (2624 x 6144 BF16, 32 MB replicated weight) -> MlaANorm``. Here it ends

    tail (no push, ``topk_reduce_add_rmsnorm`` on the w own rows)
      -> QaPushKernel: fused A on the w own rows (FlashInfer 0.7.x's cp.async warp split-K GEMM, the stock kernel's
         grid, pipeline and FP32 reduction order); the epilogue stores each 16-byte pack of the BF16 [w, 2624] tile,
         sanitized (-0.0 -> +0.0 per BF16 lane, the slot sentinel), into this rank's region of every peer's current
         slot (volatile) and of its own slot (plain);
      -> MlaANormPollKernel: after its PDL wait (own rows complete), reads the slot index, polls each peer row's
         vectors until no lane holds the sentinel, and runs ``MlaANormKernel``'s arithmetic on the gathered row; it
         then clears the previous slot and advances the slot counter, as ``GroupAllGatherRowsKernel`` does.

The all-gather launch and its PDL boundary leave the chain, and the exchange is 2624 wide instead of 6144. The weight
stream overlaps the tail: the GEMM's weight loaders start before its PDL wait (the stock kernel's own SMEM stages) and,
with ``l2_prefetch`` > 0, issue ``cp.async.bulk.prefetch.L2`` for the rest of the CTA's weight slab at entry, so
after the tail ends the mainloop reads most of the 32 MB from L2.

Mechanism and GEMM epilogue from vLLM's ``glm53_qa_push.py`` (Apache-2.0, NVIDIA/InferenceMAX#1944 c5e1d00a), adapted
to the group workspace (``group_transitions``): per-peer unicast stores instead of a multicast, the BF16-lane ``-0.0``
sentinel instead of the 0x80000000 word, the device slot counter instead of the epoch, and the clear done by the
reader (the norm) as every other launch of the workspace does.

Slot protocol (same ring as ``tail_push``): the GEMM's B loaders read the slot counter after their PDL wait (the
previous workspace launch, this layer's reduce-scatter, has completed by then: every kernel of the chain waits), so it
names the slot the norm reads; every peer cleared that slot two workspace launches earlier. Only the pushing rank
writes its region; the norm is the only reader of the peer regions and their reset owner (one launch later, as the
next launch's previous slot). The own region is read only after the PDL wait, never polled, so it needs no clear.

Numerics: the GEMM is the stock warp split-K kernel's arithmetic on the own rows (bit for bit
``run_warp_splitk_dense`` of the same tactic); the norm is ``MlaANormKernel``'s. Against today's fused A on all R rows
(cuBLAS split-K partials, WsgCk or the TEP4 cell, by row count) the A projection's summation order changes: not
bitwise, numerics gate. Rows: 1-16 own rows (``_MAX_ROWS``). Switch ``modeling._QA_PUSH`` (off by default).
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims
from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as fiw
from flashinfer.norm.utils import row_reduce_sum_multirow

from ..glm_5_2_nvfp4__sm_103__tep4.kernels.comm import tp4_allreduce_fused_rms as _ar
from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.mla_a_norm import MlaANormKernel, _aligned
from . import group_transitions as gt

_N, _K = 2624, 6144
#: Own-row counts served (the warp split-K tactics below; the B8 slice is 14 rows).
_MAX_ROWS = 16
#: FlashInfer warp split-K tactics for N 2624, K 6144 on SM103 (the reference decode table, ``_SM103_DECODE_TABLE``):
#: (output_tile, token_tile, k_tile, stages, b_loader_warps).
TACTICS = {8: (32, 8, 256, 10, 2), 16: (32, 16, 256, 9, 2)}
#: Bytes per ``cp.async.bulk.prefetch.L2`` request of the weight slab (0: no L2 prefetch).
L2_PREFETCH_BYTES = int(os.environ.get("TRTLLM_D8_QA_PUSH_L2", "0"))

_VEC = gt._VEC
_ALIGN = gt._ALIGN
_COMPUTE_WARPS = fiw._COMPUTE_WARPS
_A_LOADER_WARPS = fiw._A_LOADER_WARPS


def _asm(ret, args, text, cons):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _ld_acquire_u32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            cutlass.Int32.mlir_type,
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
        )
    )


@dsl_user_op
def _st_shared_bf16(saddr, value, *, loc=None, ip=None):
    # cvt.rn.bf16.f32: the stock epilogue's FP32 -> BF16 conversion (round to nearest even).
    _asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.shared.b16 [$0], h; }",
        "r,f",
    )


_SANITIZE = "".join(
    f" and.b32 t, {r}, 0xffff; setp.eq.b32 p, t, 0x8000; @p and.b32 {r}, {r}, 0xffff0000;"
    f" and.b32 t, {r}, 0xffff0000; setp.eq.b32 p, t, 0x80000000; @p and.b32 {r}, {r}, 0x0000ffff;"
    for r in ("a", "b", "c", "d")
)


@dsl_user_op
def _push_pack4(saddr, p0, p1, p2, own, *, loc=None, ip=None):
    """One 16-byte pack from shared memory, each BF16 lane equal to -0.0 stored as +0.0 (the slot sentinel), into
    three peers' slots (volatile) and this rank's own slot (plain)."""
    _asm(
        None,
        [x.ir_value(loc=loc, ip=ip) for x in (saddr, p0, p1, p2, own)],
        "{ .reg .b32 a, b, c, d, t; .reg .pred p; ld.shared.v4.b32 {a, b, c, d}, [$0];"
        + _SANITIZE
        + " st.volatile.global.v4.b32 [$1], {a, b, c, d}; st.volatile.global.v4.b32 [$2], {a, b, c, d};"
        " st.volatile.global.v4.b32 [$3], {a, b, c, d}; st.global.v4.b32 [$4], {a, b, c, d}; }",
        "r,l,l,l,l",
    )


@dsl_user_op
def _prefetch_l2(addr, nbytes, *, loc=None, ip=None):
    _asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), nbytes.ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
    )


@dsl_user_op
def _bar_arrive(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.arrive {bar_id}, {count};", "")


@dsl_user_op
def _bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {bar_id}, {count};", "")


@dsl_user_op
def _sync_warp(*, loc=None, ip=None):
    _asm(None, [], "bar.warp.sync 0xffffffff;", "")


class QaPushKernel(fiw.CpAsyncWarpSplitKKernel):
    """FlashInfer's ``CpAsyncWarpSplitKKernel`` (verbatim mainloop) whose epilogue pushes into the group slot."""

    def __init__(self, tactic, use_pdl: bool, local_rank: int, world: int, l2_prefetch: int):
        super().__init__(tactic, use_pdl, False)
        if world != 4:
            raise ValueError("QaPushKernel pushes to exactly 3 peers (group TP 4)")
        self.local_rank = local_rank
        self.world = world
        self.l2_prefetch = l2_prefetch
        self.smem_bytes = self.smem_bytes + 64  # + the slot index word (and its alignment)

    @cute.experimental.jit
    def __call__(
        self,
        weight,
        activation,
        buf0: Int64,
        buf1: Int64,
        buf2: Int64,
        buf3: Int64,
        signal_addr: Int64,
        numel: Int64,
        rows_total: Int32,
        stream: _cuda.CUstream,
    ):
        sA_layout = fiw._make_smem_layout(
            weight.element_type, self.output_tile, self.k_tile, self.stages
        )
        sB_layout = fiw._make_smem_layout(
            activation.element_type, self.token_tile, self.k_tile, self.stages
        )
        tiled_mma = cute.make_tiled_mma(
            fiw.warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, fiw._MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight,
            activation,
            buf0,
            buf1,
            buf2,
            buf3,
            signal_addr,
            numel,
            rows_total,
            sA_layout,
            sB_layout,
            tiled_mma,
        ).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        buf0: Int64,
        buf1: Int64,
        buf2: Int64,
        buf3: Int64,
        signal_addr: Int64,
        numel: Int64,
        rows_total: Int32,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        # --- FlashInfer CpAsyncWarpSplitKKernel.kernel, verbatim except the [P4] parts (as the reference QaPush) ---
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = cute.size(weight, mode=[1]) > self.stages * self.k_tile

        sA = cute_ext.allocate(
            weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024
        )
        sB = cute_ext.allocate(
            activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024
        )
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // fiw._MAILBOX_GROUP_VALUES
        ) * fiw._MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8
        )
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        # [P4] the slot index, read by the B loaders after the PDL wait, handed to the epilogue warp through shared
        # memory + named barrier 2.
        slot_word = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16
        )
        slot_bar_count = self.b_loader_warps * 32 + 32

        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile

        if const_expr(self.l2_prefetch > 0):
            # [P4] the rest of this CTA's weight slab (past what the SMEM stages take before the wait) into L2,
            # issued at entry (before any PDL wait): the stream overlaps the predecessor (the MoE tail).
            if warp_idx < _A_LOADER_WARPS:
                k_bytes = _K * 2
                first = self.stages * self.k_tile * 2
                per_row = (k_bytes - first) // self.l2_prefetch
                if const_expr(per_row > 0):
                    requests = self.output_tile * per_row
                    base = weight.iterator.toint() + cutlass.Int64(
                        output_tile_idx * self.output_tile
                    ) * cutlass.Int64(k_bytes)
                    for r in cutlass.range(tidx, requests, _A_LOADER_WARPS * 32, unroll=1):
                        row = r // per_row
                        chunk = r - row * per_row
                        _prefetch_l2(
                            base
                            + cutlass.Int64(row) * cutlass.Int64(k_bytes)
                            + cutlass.Int64(first)
                            + cutlass.Int64(chunk) * cutlass.Int64(self.l2_prefetch),
                            cutlass.Int32(self.l2_prefetch),
                        )

        if warp_idx < _A_LOADER_WARPS:
            fiw._issue_weight_tile(
                sA,
                weight,
                tidx,
                output_tile_idx,
                0,
                0,
                cutlass.Int64(0),
                self.output_tile,
                self.k_tile,
                False,
            )
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = fiw._l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                fiw._issue_weight_tile(
                    sA,
                    weight,
                    tidx,
                    output_tile_idx,
                    k_tile,
                    stage,
                    weight_policy,
                    self.output_tile,
                    self.k_tile,
                    True,
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            # [P4] the slot this layer's gather uses (the reduce-scatter's advance, visible after the wait).
            slot = _ld_acquire_u32(signal_addr)
            if local_tid == 0:
                slot_word[0] = slot
            _bar_arrive(2, slot_bar_count)
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (global_row, k_tile * self.k_tile + col)
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)), cutlass.Float32
            )
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * fiw._MMA_SHAPE[2])
            m_iters = self.output_tile // fiw._MMA_SHAPE[0]
            n_iters = self.token_tile // fiw._MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(
                    fiw._a_fragment_offset(lane_idx, compute_warp, m_iter, phase, self.k_tile)
                    for phase in range(k_phases)
                )
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    fiw._b_pair_offset(
                        lane_idx, compute_warp, n_iter, pair, self.token_tile, self.k_tile
                    )
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                stage = k_tile % self.stages
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems
                a_registers = tuple(
                    tuple(
                        fiw._ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase])
                        for phase in range(k_phases)
                    )
                    for m_iter in range(m_iters)
                )
                b_registers = tuple(
                    tuple(
                        fiw._ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair])
                        for pair in range(k_phases // 2)
                    )
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_registers[n_iter][phase // 2]
                        b_offset = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                                shape=fiw._MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[
                                    a_registers[m_iter][phase][i].ir_value() for i in range(4)
                                ],
                                operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[acc_base + i] = cutlass.Float32(
                                    llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                                )
                if const_expr(reuse_stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                if stage == self.stages - 1:
                    full_phase = full_phase ^ 1
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * fiw._MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[
                    compute_warp * partial_stride
                    + fiw._partial_offset(feature, token, self.token_tile)
                ] = acc[value]
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

        if warp_idx == self.compute_warp_base:
            final_acc = cute.make_rmem_tensor(cute.make_layout(values_per_lane), cutlass.Float32)
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                total = cutlass.Float32(0)
                for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                    total = (
                        total
                        + partials[
                            peer * partial_stride
                            + fiw._partial_offset(feature, token, self.token_tile)
                        ]
                    )
                final_acc[value] = total

            # [P4] stage the BF16 tile in shared memory (the consumed partials), then push it pack by pack.
            m_rows = cute.size(activation, mode=[0])
            row_bytes = cute.size(weight, mode=[0]) * 2
            tile_packs = self.output_tile // 8
            n_packs = self.token_tile * tile_packs
            token_base = token_tile_idx * self.token_tile
            _bar_sync(2, slot_bar_count)
            slot = slot_word[0]
            staging = partials.iterator.toint()
            _sync_warp()  # every lane's partials reads are done before the staging overwrites them
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                _st_shared_bf16(
                    staging + (token * self.output_tile + feature) * 2, final_acc[value]
                )
            _sync_warp()
            LOCAL: cutlass.Constexpr[int] = self.local_rank
            bases = (buf0, buf1, buf2, buf3)
            region = (
                (cutlass.Int64(slot) * cutlass.Int64(self.world) + cutlass.Int64(LOCAL))
                * numel
                * cutlass.Int64(2)
            )
            peers = [bases[r] for r in range(self.world) if r != LOCAL]
            for it in cutlass.range_constexpr(
                (n_packs + cute.arch.WARP_SIZE - 1) // cute.arch.WARP_SIZE
            ):
                pack = it * cute.arch.WARP_SIZE + lane_idx
                tok = pack // tile_packs
                fp = pack % tile_packs
                # Only rows some rank reads are pushed (rank * w + row < R): every pack that lands in a slot is then
                # polled by its reader before the slot is cleared again (an unread padding row's store could land
                # after the clear and read as a ready row of a later launch).
                if pack < n_packs:
                    if token_base + tok < m_rows and LOCAL * m_rows + token_base + tok < rows_total:
                        off = (
                            region
                            + cutlass.Int64(token_base + tok) * cutlass.Int64(row_bytes)
                            + cutlass.Int64((output_tile_idx * tile_packs + fp) * 16)
                        )
                        _push_pack4(
                            staging + (tok * self.output_tile + fp * 8) * 2,
                            peers[0] + off,
                            peers[1] + off,
                            peers[2] + off,
                            bases[LOCAL] + off,
                        )


class MlaANormPollKernel(MlaANormKernel):
    """``MlaANormKernel`` whose rows come from the group slot the ``QaPushKernel`` launches filled: row ``j`` of the
    group is local row ``j - o * w`` of owner ``o = j // w``'s region. Own rows are read after the PDL wait; peer
    rows are polled (16-byte vectors until no BF16 lane holds the sentinel). Then the previous slot is cleared and
    the slot counter advanced (``GroupAllGatherRowsKernel``'s tail)."""

    def __init__(self, q_width: int, kv_width: int, rope_width: int, local_rank: int, world: int):
        super().__init__(q_width, kv_width, rope_width, 0)
        self.local_rank = local_rank
        self.world = world

    @cute.jit
    def __call__(
        self,
        mBuf: cute.Tensor,
        signal_state: cute.Tensor,
        mWq: cute.Tensor,
        mWkv: cute.Tensor,
        mQ: cute.Tensor,
        mLatent: cute.Tensor,
        rows: Int32,
        width: Int32,
        eps_q: Float32,
        eps_kv: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mBuf, signal_state, mWq, mWkv, mQ, mLatent, width, eps_q, eps_kv, enable_pdl
        ).launch(grid=[rows, 1, 1], block=[64, 1, 1], smem=64, stream=stream, use_pdl=enable_pdl)

    @cute.kernel
    def kernel(
        self,
        mBuf: cute.Tensor,
        signal_state: cute.Tensor,
        mWq: cute.Tensor,
        mWkv: cute.Tensor,
        mQ: cute.Tensor,
        mLatent: cute.Tensor,
        width: Int32,
        eps_q: Float32,
        eps_kv: Float32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.warp_idx()
        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        lane = tidx % 32
        LOCAL_RANK: cutlass.Constexpr[int] = self.local_rank
        WORLD: cutlass.Constexpr[int] = self.world
        q_width: cutlass.Constexpr[int] = self.q_width
        kv_width: cutlass.Constexpr[int] = self.kv_width
        row_width: cutlass.Constexpr[int] = self.row_width
        rope_vectors: cutlass.Constexpr[int] = self.rope_width // _VEC
        q_blocks: cutlass.Constexpr[int] = self.q_blocks
        kv_blocks: cutlass.Constexpr[int] = self.kv_blocks

        smem = cutlass.utils.SmemAllocator()
        reduction_buffer = smem.allocate_tensor(Float32, cute.make_layout((1, 1)), byte_alignment=4)
        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        local = cutlass.make_array_view(mBuf)
        numel_i64 = Int64(cute.size(mBuf, mode=[2]))
        gWq = cute.zipped_divide(mWq, (_VEC,))
        gWkv = cute.zipped_divide(mWkv, (_VEC,))
        gQ = cute.zipped_divide(mQ[row, None], (_VEC,))
        gLatent = cute.zipped_divide(mLatent[row, None], (_VEC,))
        kv_first: cutlass.Constexpr[int] = q_width // _VEC
        rope_first: cutlass.Constexpr[int] = (q_width + kv_width) // _VEC
        latent_rope_first: cutlass.Constexpr[int] = kv_width // _VEC

        owner = row // width
        local_row = row - owner * width
        poll = owner != Int32(LOCAL_RANK)
        state_counter_ptr = (signal_state.iterator + Int64(gt._SIGNAL_COUNTER)).llvm_ptr
        state_signal_ptr = (signal_state.iterator + Int64(gt._SIGNAL_VALUE)).llvm_ptr

        if warp_idx == 0:
            # q_a: FlashInfer's thread `lane` of the row holds the vectors lane + b * 32 (MlaANormKernel's geometry).
            w_vec = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(q_blocks):
                cute.copy(
                    bf16_atom, _aligned(gWq[(None,), lane + b * 32], vec_bytes), w_vec[None, b]
                )
            if cutlass.const_expr(enable_pdl):
                cute.arch.griddepcontrol_wait()
            slot0 = Int64(
                cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
            ) % Int64(gt._PING_PONG)
            base0 = (slot0 * Int64(WORLD) + Int64(owner)) * numel_i64 + Int64(local_row) * Int64(
                row_width
            )
            x_vec = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(q_blocks):
                off = base0 + Int64((lane + b * 32) * _VEC)
                vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                if poll:
                    while not _ar._all_bf16x8_lanes_ready(vals):
                        vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                for i in cutlass.range_constexpr(_VEC):
                    x_vec[i, b] = vals[i]
            x = x_vec.load().to(Float32)
            x_sq = x * x
            sum_sq = row_reduce_sum_multirow(x_sq, 32, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(q_width)
            rstd = cute.math.rsqrt(mean_sq + eps_q, fastmath=True)
            w = w_vec.load().to(Float32)
            y = x * rstd * (w + Float32(0.0))
            out = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            for b in cutlass.range_constexpr(q_blocks):
                cute.copy(bf16_atom, out[None, b], _aligned(gQ[(None,), lane + b * 32], vec_bytes))
        else:
            # kv_a at its own width, then k_pe copied after the normalized kv_a.
            w_vec = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(kv_blocks):
                cute.copy(
                    bf16_atom, _aligned(gWkv[(None,), lane + b * 32], vec_bytes), w_vec[None, b]
                )
            if cutlass.const_expr(enable_pdl):
                cute.arch.griddepcontrol_wait()
            slot1 = Int64(
                cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
            ) % Int64(gt._PING_PONG)
            base1 = (slot1 * Int64(WORLD) + Int64(owner)) * numel_i64 + Int64(local_row) * Int64(
                row_width
            )
            x_vec = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(kv_blocks):
                off = base1 + Int64((kv_first + lane + b * 32) * _VEC)
                vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                if poll:
                    while not _ar._all_bf16x8_lanes_ready(vals):
                        vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                for i in cutlass.range_constexpr(_VEC):
                    x_vec[i, b] = vals[i]
            pe_vec = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            if lane < rope_vectors:
                off = base1 + Int64((rope_first + lane) * _VEC)
                vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                if poll:
                    while not _ar._all_bf16x8_lanes_ready(vals):
                        vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                for i in cutlass.range_constexpr(_VEC):
                    pe_vec[i] = vals[i]
            x = x_vec.load().to(Float32)
            x_sq = x * x
            sum_sq = row_reduce_sum_multirow(x_sq, 32, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(kv_width)
            rstd = cute.math.rsqrt(mean_sq + eps_kv, fastmath=True)
            w = w_vec.load().to(Float32)
            y = x * rstd * (w + Float32(0.0))
            out = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            for b in cutlass.range_constexpr(kv_blocks):
                cute.copy(
                    bf16_atom, out[None, b], _aligned(gLatent[(None,), lane + b * 32], vec_bytes)
                )
            if lane < rope_vectors:
                cute.copy(
                    bf16_atom,
                    pe_vec,
                    _aligned(gLatent[(None,), latent_rope_first + lane], vec_bytes),
                )

        # Both warps have waited: the slot index again for the gather's tail (unchanged until the last CTA's
        # advance below, which every CTA reaches only after this read).
        signal_i32 = cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
        signal_i64 = Int64(signal_i32)
        ping_slot = signal_i64 % Int64(gt._PING_PONG)
        # The gather's tail: reset the previous slot, advance the counter (last CTA in).
        gt._clear_previous_slot(
            signal_state,
            local,
            signal_i64,
            numel_i64,
            row * 64 + tidx,
            grid_x * 64,
            LOCAL_RANK,
            WORLD,
        )
        if tidx == 0:
            _ar._advance_signal_if_last_cta(
                state_counter_ptr,
                state_signal_ptr,
                signal_state,
                signal_i32,
                ping_slot,
                width * Int32(row_width // _VEC),
                grid_x,
            )


# ---------------------------------------------------------------------------------------------------------------------
# P4B (vprof/P4B.md, ledger P4B): the polling MLA-A norm with the slot bookkeeping ahead of the data ("v2").
#
# Today's MlaANormPollKernel ("v1") runs, after its PDL wait (the q_a push grid complete), the slot-signal acquire, the
# peer-row poll one 16-byte vector at a time (8 dependent round trips per q lane: each vector's spin loop must exit
# before the next vector's load issues), the norm, then a second signal acquire, the slot-count acquire, the previous
# slot's clear and the last-CTA arrival atomic: all of it after the data, on the chain into q_b. v2 keeps every memory
# operation, memory order and the norm arithmetic (bit for bit the same outputs), and moves only where they run:
#   - one extra warp per CTA (the bookkeeping warp) reads the signal with the other threads (ld.acquire.gpu each), one
#     CTA barrier, then performs the acq_rel arrival atomic (+ the last CTA's three release stores) and clears the
#     previous slot, at entry, before any data lands (as the RS's early3 does: GroupRSAddRMSNormEarly3Kernel);
#   - a peer row's vectors are polled with every load of the lane in flight (one round trip per poll pass, the
#     all-reduce's BATCH_POLL_PEERS form) and its CTA takes no PDL wait (the rows carry their own readiness);
#   - an own row keeps the PDL wait (its slot region is never cleared, so it cannot be polled): those CTAs keep the q_a
#     push grid on the completion chain of every dependent, as the reference's one waiting program per row does.
# Ownership is unchanged (P4B.md "slot protocol"): the signal names slot s(n) = n mod 3 for launch n; v2 clears s(n-1)
# (the RS's slot; every reader of it on this rank has completed: the norm is launched by the q_a push's trigger, after
# its PDL wait on the MoE tail, i.e. after the whole chain from that RS) instead of at the end of the same launch, and
# records s(n)'s vector count at entry instead of at the end. The next workspace launch reads both only after this
# grid completed (PDL chain through q_b ... o_proj).
_P4B_STAMP_WORDS = 16
_P4B_STAMP_RING = 4096
_P4B_THREADS = 96


@cute.jit
def _p4b_write_stamps(stamp_addr, sStamp, grid_x, bidx):
    """Thread 0 only: one ring record (``_P4B_STAMP_WORDS`` int64) for this CTA; word 0 of the ring header is the
    CTA arrival counter (launch = arrivals // grid)."""
    if stamp_addr != Int64(0):
        sStamp[12] = gt._x_now()
        ctr_ptr = cute.make_ptr(Int64, stamp_addr, cute.AddressSpace.gmem, assumed_align=8)
        k = prims.atomicrmw(
            prims.AtomicOp.ADD,
            ctr_ptr.llvm_ptr,
            Int64(1),
            mem_order=prims.MemOrder.RELAXED,
            syncscope=prims.MemScope.GPU,
        )
        launch = (k // Int64(grid_x)) % Int64(_P4B_STAMP_RING)
        rec = cute.make_tensor(
            cute.make_ptr(
                Int64,
                stamp_addr
                + Int64(64)
                + (launch * Int64(grid_x) + Int64(bidx)) * Int64(_P4B_STAMP_WORDS * 8),
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            cute.make_layout((_P4B_STAMP_WORDS,)),
        )
        sStamp[14] = k
        sStamp[15] = Int64(grid_x)
        for i in cutlass.range_constexpr(_P4B_STAMP_WORDS):
            rec[i] = sStamp[i]


class MlaANormPollV2Kernel(MlaANormKernel):
    """P4B v2 of ``MlaANormPollKernel`` (see the block comment above): same rows, same outputs bit for bit, the slot
    bookkeeping on a third warp ahead of the data, peer rows polled with all loads in flight and no PDL wait.

    Stamps (``stamps``, diagnostic; record words): 0 entry, 1 after the CTA barrier, 2 after the arrival atomic, 3 after
    the previous-slot clear, 4 q warp: data phase start (own row: after the PDL wait), 5 q data in, 6 q stores issued,
    7 kv data in, 8 kv stores issued, 9 q poll passes (lane 0), 10 row | owner << 16 | grid << 32, 11 kv poll passes
    (lane 0), 12 record time, 13 rank, 14 ring arrival, 15 grid. ``debug_delay_ns`` (lab race test only): odd CTAs'
    bookkeeping warp arrives and clears late, after their data."""

    def __init__(
        self,
        q_width: int,
        kv_width: int,
        rope_width: int,
        local_rank: int,
        world: int,
        stamps: bool = False,
        debug_delay_ns: int = 0,
    ):
        super().__init__(q_width, kv_width, rope_width, 0)
        self.local_rank = local_rank
        self.world = world
        self.stamps = stamps
        self.debug_delay_ns = debug_delay_ns

    @cute.jit
    def __call__(
        self,
        mBuf: cute.Tensor,
        signal_state: cute.Tensor,
        mWq: cute.Tensor,
        mWkv: cute.Tensor,
        mQ: cute.Tensor,
        mLatent: cute.Tensor,
        rows: Int32,
        width: Int32,
        eps_q: Float32,
        eps_kv: Float32,
        stamp_addr: Int64,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mBuf, signal_state, mWq, mWkv, mQ, mLatent, width, eps_q, eps_kv, stamp_addr, enable_pdl
        ).launch(
            grid=[rows, 1, 1],
            block=[_P4B_THREADS, 1, 1],
            smem=256,
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mBuf: cute.Tensor,
        signal_state: cute.Tensor,
        mWq: cute.Tensor,
        mWkv: cute.Tensor,
        mQ: cute.Tensor,
        mLatent: cute.Tensor,
        width: Int32,
        eps_q: Float32,
        eps_kv: Float32,
        stamp_addr: Int64,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(enable_pdl):
            # Release at entry: the dependents still wait for this grid's completion before reading its outputs.
            cute.arch.griddepcontrol_launch_dependents()
        lane = tidx % 32
        LOCAL_RANK: cutlass.Constexpr[int] = self.local_rank
        WORLD: cutlass.Constexpr[int] = self.world
        STAMPS: cutlass.Constexpr[bool] = self.stamps
        DELAY: cutlass.Constexpr[int] = self.debug_delay_ns
        q_width: cutlass.Constexpr[int] = self.q_width
        kv_width: cutlass.Constexpr[int] = self.kv_width
        row_width: cutlass.Constexpr[int] = self.row_width
        rope_vectors: cutlass.Constexpr[int] = self.rope_width // _VEC
        q_blocks: cutlass.Constexpr[int] = self.q_blocks
        kv_blocks: cutlass.Constexpr[int] = self.kv_blocks

        smem = cutlass.utils.SmemAllocator()
        reduction_buffer = smem.allocate_tensor(Float32, cute.make_layout((1, 1)), byte_alignment=4)
        sStamp = smem.allocate_tensor(
            Int64, cute.make_layout((_P4B_STAMP_WORDS,)), byte_alignment=8
        )
        if cutlass.const_expr(STAMPS):
            if tidx == Int32(64):
                sStamp[0] = gt._x_now()
        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        local = cutlass.make_array_view(mBuf)
        numel_i64 = Int64(cute.size(mBuf, mode=[2]))
        gWq = cute.zipped_divide(mWq, (_VEC,))
        gWkv = cute.zipped_divide(mWkv, (_VEC,))
        gQ = cute.zipped_divide(mQ[row, None], (_VEC,))
        gLatent = cute.zipped_divide(mLatent[row, None], (_VEC,))
        kv_first: cutlass.Constexpr[int] = q_width // _VEC
        rope_first: cutlass.Constexpr[int] = (q_width + kv_width) // _VEC
        latent_rope_first: cutlass.Constexpr[int] = kv_width // _VEC

        owner = row // width
        local_row = row - owner * width
        own = owner == Int32(LOCAL_RANK)
        state_counter_ptr = (signal_state.iterator + Int64(gt._SIGNAL_COUNTER)).llvm_ptr
        state_signal_ptr = (signal_state.iterator + Int64(gt._SIGNAL_VALUE)).llvm_ptr

        # The norm weights are parameters: load them before anything else (q warp: q_blocks vectors, kv warp: kv).
        wq_vec = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
        wkv_vec = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
        if warp_idx == 0:
            for b in cutlass.range_constexpr(q_blocks):
                cute.copy(
                    bf16_atom, _aligned(gWq[(None,), lane + b * 32], vec_bytes), wq_vec[None, b]
                )
        if warp_idx == 1:
            for b in cutlass.range_constexpr(kv_blocks):
                cute.copy(
                    bf16_atom, _aligned(gWkv[(None,), lane + b * 32], vec_bytes), wkv_vec[None, b]
                )

        # Every thread reads the slot signal (the slot this launch's pushes went to), then one CTA barrier: every
        # thread of this CTA has it before the bookkeeping warp's arrival (the last arrival advances it).
        signal_i32 = cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
        signal_i64 = Int64(signal_i32)
        slot = signal_i64 % Int64(gt._PING_PONG)
        cute.arch.barrier()
        if cutlass.const_expr(STAMPS):
            if tidx == Int32(64):
                sStamp[1] = gt._x_now()

        base = (slot * Int64(WORLD) + Int64(owner)) * numel_i64 + Int64(local_row) * Int64(
            row_width
        )
        if warp_idx == 2:
            if cutlass.const_expr(DELAY > 0):
                if row % Int32(2) == Int32(1):
                    gt._x_spin_ns(DELAY)
            if lane == Int32(0):
                _ar._advance_signal_if_last_cta(
                    state_counter_ptr,
                    state_signal_ptr,
                    signal_state,
                    signal_i32,
                    slot,
                    width * Int32(row_width // _VEC),
                    grid_x,
                )
                if cutlass.const_expr(STAMPS):
                    sStamp[2] = gt._x_now()
            gt._clear_previous_slot(
                signal_state,
                local,
                signal_i64,
                numel_i64,
                row * Int32(32) + lane,
                grid_x * Int32(32),
                LOCAL_RANK,
                WORLD,
            )
            if cutlass.const_expr(STAMPS):
                if lane == Int32(0):
                    sStamp[3] = gt._x_now()
        elif warp_idx == 0:
            # q_a: FlashInfer's thread `lane` of the row holds the vectors lane + b * 32 (MlaANormKernel's geometry).
            x_vec = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            passes = Int32(0)
            if own:
                if cutlass.const_expr(enable_pdl):
                    cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(STAMPS):
                    if lane == Int32(0):
                        sStamp[4] = gt._x_now()
                for b in cutlass.range_constexpr(q_blocks):
                    vals = local.load(
                        base + Int64((lane + b * 32) * _VEC),
                        _VEC,
                        alignment=_ALIGN,
                        is_volatile=True,
                    )
                    for i in cutlass.range_constexpr(_VEC):
                        x_vec[i, b] = vals[i]
            else:
                if cutlass.const_expr(STAMPS):
                    if lane == Int32(0):
                        sStamp[4] = gt._x_now()
                q_all = cutlass.Array(cutlass.BFloat16, q_blocks * _VEC, alignment=_ALIGN)
                ready = cutlass.Boolean(False)
                while not ready:
                    ready = cutlass.Boolean(True)
                    for b in cutlass.range_constexpr(q_blocks):
                        vals = local.load(
                            base + Int64((lane + b * 32) * _VEC),
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                        q_all[b * _VEC : _VEC, cutlass.align(_ALIGN)] = vals
                        ready = ready & _ar._all_bf16x8_lanes_ready(vals)
                    passes = passes + Int32(1)
                for b in cutlass.range_constexpr(q_blocks):
                    for i in cutlass.range_constexpr(_VEC):
                        x_vec[i, b] = q_all[b * _VEC + i]
            if cutlass.const_expr(STAMPS):
                if lane == Int32(0):
                    sStamp[5] = gt._x_now()
            x = x_vec.load().to(Float32)
            x_sq = x * x
            sum_sq = row_reduce_sum_multirow(x_sq, 32, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(q_width)
            rstd = cute.math.rsqrt(mean_sq + eps_q, fastmath=True)
            w = wq_vec.load().to(Float32)
            y = x * rstd * (w + Float32(0.0))
            out = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            for b in cutlass.range_constexpr(q_blocks):
                cute.copy(bf16_atom, out[None, b], _aligned(gQ[(None,), lane + b * 32], vec_bytes))
            if cutlass.const_expr(STAMPS):
                if lane == Int32(0):
                    sStamp[6] = gt._x_now()
                    sStamp[9] = Int64(passes)
        else:
            # kv_a at its own width, then k_pe copied after the normalized kv_a.
            x_vec = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            pe_vec = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            passes = Int32(0)
            if own:
                if cutlass.const_expr(enable_pdl):
                    cute.arch.griddepcontrol_wait()
                for b in cutlass.range_constexpr(kv_blocks):
                    vals = local.load(
                        base + Int64((kv_first + lane + b * 32) * _VEC),
                        _VEC,
                        alignment=_ALIGN,
                        is_volatile=True,
                    )
                    for i in cutlass.range_constexpr(_VEC):
                        x_vec[i, b] = vals[i]
                if lane < rope_vectors:
                    vals = local.load(
                        base + Int64((rope_first + lane) * _VEC),
                        _VEC,
                        alignment=_ALIGN,
                        is_volatile=True,
                    )
                    for i in cutlass.range_constexpr(_VEC):
                        pe_vec[i] = vals[i]
            else:
                kv_all = cutlass.Array(cutlass.BFloat16, (kv_blocks + 1) * _VEC, alignment=_ALIGN)
                ready = cutlass.Boolean(False)
                while not ready:
                    ready = cutlass.Boolean(True)
                    for b in cutlass.range_constexpr(kv_blocks):
                        vals = local.load(
                            base + Int64((kv_first + lane + b * 32) * _VEC),
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                        kv_all[b * _VEC : _VEC, cutlass.align(_ALIGN)] = vals
                        ready = ready & _ar._all_bf16x8_lanes_ready(vals)
                    if lane < rope_vectors:
                        vals = local.load(
                            base + Int64((rope_first + lane) * _VEC),
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                        kv_all[kv_blocks * _VEC : _VEC, cutlass.align(_ALIGN)] = vals
                        ready = ready & _ar._all_bf16x8_lanes_ready(vals)
                    passes = passes + Int32(1)
                for b in cutlass.range_constexpr(kv_blocks):
                    for i in cutlass.range_constexpr(_VEC):
                        x_vec[i, b] = kv_all[b * _VEC + i]
                for i in cutlass.range_constexpr(_VEC):
                    pe_vec[i] = kv_all[kv_blocks * _VEC + i]
            if cutlass.const_expr(STAMPS):
                if lane == Int32(0):
                    sStamp[7] = gt._x_now()
            x = x_vec.load().to(Float32)
            x_sq = x * x
            sum_sq = row_reduce_sum_multirow(x_sq, 32, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(kv_width)
            rstd = cute.math.rsqrt(mean_sq + eps_kv, fastmath=True)
            w = wkv_vec.load().to(Float32)
            y = x * rstd * (w + Float32(0.0))
            out = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            for b in cutlass.range_constexpr(kv_blocks):
                cute.copy(
                    bf16_atom, out[None, b], _aligned(gLatent[(None,), lane + b * 32], vec_bytes)
                )
            if lane < rope_vectors:
                cute.copy(
                    bf16_atom,
                    pe_vec,
                    _aligned(gLatent[(None,), latent_rope_first + lane], vec_bytes),
                )
            if cutlass.const_expr(STAMPS):
                if lane == Int32(0):
                    sStamp[8] = gt._x_now()
                    sStamp[11] = Int64(passes)

        if cutlass.const_expr(STAMPS):
            cute.arch.barrier()
            if tidx == Int32(0):
                own_flag = Int64(0)
                if own:
                    own_flag = Int64(1)
                sStamp[10] = Int64(row) + own_flag * Int64(65536) + Int64(grid_x) * Int64(1 << 32)
                sStamp[13] = Int64(LOCAL_RANK)
                _p4b_write_stamps(stamp_addr, sStamp, grid_x, row)


class MlaANormPollStampKernel(MlaANormKernel):
    """Diagnostic copy of ``MlaANormPollKernel`` (v1) with %globaltimer stamps per CTA phase; never served.

    Record words: 0 entry, 1 after the second signal read (gather tail start), 2 after the previous-slot clear, 3 q
    warp: after the first signal read, 4 q warp: after the PDL wait, 5 q data in, 6 q stores issued, 7 kv data in, 8 kv
    stores issued, 9 q spin loads (lane 0), 10 row | owner << 16 | grid << 32, 11 kv spin loads (lane 0), 12 record
    time (after the arrival atomic and a CTA barrier), 13 rank, 14 ring arrival, 15 grid."""

    def __init__(self, q_width: int, kv_width: int, rope_width: int, local_rank: int, world: int):
        super().__init__(q_width, kv_width, rope_width, 0)
        self.local_rank = local_rank
        self.world = world

    @cute.jit
    def __call__(
        self,
        mBuf: cute.Tensor,
        signal_state: cute.Tensor,
        mWq: cute.Tensor,
        mWkv: cute.Tensor,
        mQ: cute.Tensor,
        mLatent: cute.Tensor,
        rows: Int32,
        width: Int32,
        eps_q: Float32,
        eps_kv: Float32,
        stamp_addr: Int64,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mBuf, signal_state, mWq, mWkv, mQ, mLatent, width, eps_q, eps_kv, stamp_addr, enable_pdl
        ).launch(grid=[rows, 1, 1], block=[64, 1, 1], smem=256, stream=stream, use_pdl=enable_pdl)

    @cute.kernel
    def kernel(
        self,
        mBuf: cute.Tensor,
        signal_state: cute.Tensor,
        mWq: cute.Tensor,
        mWkv: cute.Tensor,
        mQ: cute.Tensor,
        mLatent: cute.Tensor,
        width: Int32,
        eps_q: Float32,
        eps_kv: Float32,
        stamp_addr: Int64,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.warp_idx()
        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        lane = tidx % 32
        LOCAL_RANK: cutlass.Constexpr[int] = self.local_rank
        WORLD: cutlass.Constexpr[int] = self.world
        q_width: cutlass.Constexpr[int] = self.q_width
        kv_width: cutlass.Constexpr[int] = self.kv_width
        row_width: cutlass.Constexpr[int] = self.row_width
        rope_vectors: cutlass.Constexpr[int] = self.rope_width // _VEC
        q_blocks: cutlass.Constexpr[int] = self.q_blocks
        kv_blocks: cutlass.Constexpr[int] = self.kv_blocks

        smem = cutlass.utils.SmemAllocator()
        reduction_buffer = smem.allocate_tensor(Float32, cute.make_layout((1, 1)), byte_alignment=4)
        sStamp = smem.allocate_tensor(
            Int64, cute.make_layout((_P4B_STAMP_WORDS,)), byte_alignment=8
        )
        if tidx == Int32(0):
            sStamp[0] = gt._x_now()
        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        local = cutlass.make_array_view(mBuf)
        numel_i64 = Int64(cute.size(mBuf, mode=[2]))
        gWq = cute.zipped_divide(mWq, (_VEC,))
        gWkv = cute.zipped_divide(mWkv, (_VEC,))
        gQ = cute.zipped_divide(mQ[row, None], (_VEC,))
        gLatent = cute.zipped_divide(mLatent[row, None], (_VEC,))
        kv_first: cutlass.Constexpr[int] = q_width // _VEC
        rope_first: cutlass.Constexpr[int] = (q_width + kv_width) // _VEC
        latent_rope_first: cutlass.Constexpr[int] = kv_width // _VEC

        owner = row // width
        local_row = row - owner * width
        poll = owner != Int32(LOCAL_RANK)
        state_counter_ptr = (signal_state.iterator + Int64(gt._SIGNAL_COUNTER)).llvm_ptr
        state_signal_ptr = (signal_state.iterator + Int64(gt._SIGNAL_VALUE)).llvm_ptr

        if warp_idx == 0:
            w_vec = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(q_blocks):
                cute.copy(
                    bf16_atom, _aligned(gWq[(None,), lane + b * 32], vec_bytes), w_vec[None, b]
                )
            if cutlass.const_expr(enable_pdl):
                cute.arch.griddepcontrol_wait()
            if lane == Int32(0):
                sStamp[4] = gt._x_now()
            slot0 = Int64(
                cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
            ) % Int64(gt._PING_PONG)
            if lane == Int32(0):
                sStamp[3] = gt._x_now()
            base0 = (slot0 * Int64(WORLD) + Int64(owner)) * numel_i64 + Int64(local_row) * Int64(
                row_width
            )
            spins = Int32(0)
            x_vec = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(q_blocks):
                off = base0 + Int64((lane + b * 32) * _VEC)
                vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                if poll:
                    while not _ar._all_bf16x8_lanes_ready(vals):
                        vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                        spins = spins + Int32(1)
                for i in cutlass.range_constexpr(_VEC):
                    x_vec[i, b] = vals[i]
            if lane == Int32(0):
                sStamp[5] = gt._x_now()
            x = x_vec.load().to(Float32)
            x_sq = x * x
            sum_sq = row_reduce_sum_multirow(x_sq, 32, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(q_width)
            rstd = cute.math.rsqrt(mean_sq + eps_q, fastmath=True)
            w = w_vec.load().to(Float32)
            y = x * rstd * (w + Float32(0.0))
            out = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            for b in cutlass.range_constexpr(q_blocks):
                cute.copy(bf16_atom, out[None, b], _aligned(gQ[(None,), lane + b * 32], vec_bytes))
            if lane == Int32(0):
                sStamp[6] = gt._x_now()
                sStamp[9] = Int64(spins)
        else:
            w_vec = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(kv_blocks):
                cute.copy(
                    bf16_atom, _aligned(gWkv[(None,), lane + b * 32], vec_bytes), w_vec[None, b]
                )
            if cutlass.const_expr(enable_pdl):
                cute.arch.griddepcontrol_wait()
            slot1 = Int64(
                cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
            ) % Int64(gt._PING_PONG)
            base1 = (slot1 * Int64(WORLD) + Int64(owner)) * numel_i64 + Int64(local_row) * Int64(
                row_width
            )
            spins = Int32(0)
            x_vec = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(kv_blocks):
                off = base1 + Int64((kv_first + lane + b * 32) * _VEC)
                vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                if poll:
                    while not _ar._all_bf16x8_lanes_ready(vals):
                        vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                        spins = spins + Int32(1)
                for i in cutlass.range_constexpr(_VEC):
                    x_vec[i, b] = vals[i]
            pe_vec = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            if lane < rope_vectors:
                off = base1 + Int64((rope_first + lane) * _VEC)
                vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                if poll:
                    while not _ar._all_bf16x8_lanes_ready(vals):
                        vals = local.load(off, _VEC, alignment=_ALIGN, is_volatile=True)
                        spins = spins + Int32(1)
                for i in cutlass.range_constexpr(_VEC):
                    pe_vec[i] = vals[i]
            if lane == Int32(0):
                sStamp[7] = gt._x_now()
            x = x_vec.load().to(Float32)
            x_sq = x * x
            sum_sq = row_reduce_sum_multirow(x_sq, 32, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(kv_width)
            rstd = cute.math.rsqrt(mean_sq + eps_kv, fastmath=True)
            w = w_vec.load().to(Float32)
            y = x * rstd * (w + Float32(0.0))
            out = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            for b in cutlass.range_constexpr(kv_blocks):
                cute.copy(
                    bf16_atom, out[None, b], _aligned(gLatent[(None,), lane + b * 32], vec_bytes)
                )
            if lane < rope_vectors:
                cute.copy(
                    bf16_atom,
                    pe_vec,
                    _aligned(gLatent[(None,), latent_rope_first + lane], vec_bytes),
                )
            if lane == Int32(0):
                sStamp[8] = gt._x_now()
                sStamp[11] = Int64(spins)

        signal_i32 = cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
        signal_i64 = Int64(signal_i32)
        ping_slot = signal_i64 % Int64(gt._PING_PONG)
        if tidx == Int32(0):
            sStamp[1] = gt._x_now()
        gt._clear_previous_slot(
            signal_state,
            local,
            signal_i64,
            numel_i64,
            row * 64 + tidx,
            grid_x * 64,
            LOCAL_RANK,
            WORLD,
        )
        if tidx == Int32(0):
            sStamp[2] = gt._x_now()
            _ar._advance_signal_if_last_cta(
                state_counter_ptr,
                state_signal_ptr,
                signal_state,
                signal_i32,
                ping_slot,
                width * Int32(row_width // _VEC),
                grid_x,
            )
        cute.arch.barrier()
        if tidx == Int32(0):
            own_flag = Int64(0)
            if not poll:
                own_flag = Int64(1)
            sStamp[10] = Int64(row) + own_flag * Int64(65536) + Int64(grid_x) * Int64(1 << 32)
            sStamp[13] = Int64(LOCAL_RANK)
            _p4b_write_stamps(stamp_addr, sStamp, grid_x, row)


def _tactic(rows: int):
    for m in sorted(TACTICS):
        if rows <= m:
            return fiw.WarpSplitKTactic(*TACTICS[m])
    return None


def _from_dlpack(tensor: torch.Tensor, *, dynamic_m: bool = False):
    tensor = from_dlpack(tensor.detach(), assumed_align=32)
    if dynamic_m:
        tensor = tensor.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
    return tensor


@functools.cache
def _compile_gemm(
    device_index: int, tile_rows: int, use_pdl: bool, local_rank: int, world: int, l2_prefetch: int
):
    tactic = fiw.WarpSplitKTactic(*TACTICS[tile_rows])
    with torch.cuda.device(device_index):
        return cute_ext.compile(
            QaPushKernel(tactic, use_pdl, local_rank, world, l2_prefetch),
            _from_dlpack(torch.empty((_N, _K), device="cuda", dtype=torch.bfloat16)),
            _from_dlpack(
                torch.empty((fiw._MAX_M, _K), device="cuda", dtype=torch.bfloat16), dynamic_m=True
            ),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


@functools.cache
def _compile_norm(
    q_width: int, kv_width: int, rope_width: int, local_rank: int, world: int, enable_pdl: bool
):
    kernel_obj = MlaANormPollKernel(q_width, kv_width, rope_width, local_rank, world)
    sym_m = cute.sym_int32()
    numel = cute.sym_int32(divisibility=_VEC)
    return cute.compile(
        kernel_obj,
        gt._fake(cutlass.BFloat16, (gt._PING_PONG, world, numel)),
        gt._fake(cutlass.Int32, (gt._SIGNAL_STATE_SIZE,), 4),
        cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (q_width,), assumed_align=16),
        cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (kv_width,), assumed_align=16),
        cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (sym_m, q_width), stride_order=(1, 0), assumed_align=16
        ),
        cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (sym_m, kv_width + rope_width), stride_order=(1, 0), assumed_align=16
        ),
        Int32(1),
        Int32(1),
        Float32(1e-6),
        Float32(1e-6),
        enable_pdl,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_norm_p4b(
    variant: str,
    q_width: int,
    kv_width: int,
    rope_width: int,
    local_rank: int,
    world: int,
    enable_pdl: bool,
    stamps: bool,
    debug_delay_ns: int,
):
    """P4B norms: ``variant`` "v2" (``MlaANormPollV2Kernel``) or "v1s" (``MlaANormPollStampKernel``, diagnostic)."""
    if variant == "v2":
        kernel_obj = MlaANormPollV2Kernel(
            q_width, kv_width, rope_width, local_rank, world, stamps, debug_delay_ns
        )
    elif variant == "v1s":
        kernel_obj = MlaANormPollStampKernel(q_width, kv_width, rope_width, local_rank, world)
    else:
        raise ValueError(f"P4B norm variant {variant!r}")
    sym_m = cute.sym_int32()
    numel = cute.sym_int32(divisibility=_VEC)
    return cute.compile(
        kernel_obj,
        gt._fake(cutlass.BFloat16, (gt._PING_PONG, world, numel)),
        gt._fake(cutlass.Int32, (gt._SIGNAL_STATE_SIZE,), 4),
        cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (q_width,), assumed_align=16),
        cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (kv_width,), assumed_align=16),
        cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (sym_m, q_width), stride_order=(1, 0), assumed_align=16
        ),
        cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (sym_m, kv_width + rope_width), stride_order=(1, 0), assumed_align=16
        ),
        Int32(1),
        Int32(1),
        Float32(1e-6),
        Float32(1e-6),
        Int64(0),
        enable_pdl,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def p4b_stamp_ring(rows: int, device) -> torch.Tensor:
    """A stamp ring for the P4B norms at ``rows`` CTAs: 8 header words (word 0 = CTA arrivals) + records."""
    return torch.zeros(
        8 + _P4B_STAMP_RING * rows * _P4B_STAMP_WORDS, dtype=torch.int64, device=device
    )


def qa_push_gemm(
    workspace,
    own_rows: torch.Tensor,
    weight: torch.Tensor,
    rows: int,
    *,
    l2_prefetch: int = L2_PREFETCH_BYTES,
    enable_pdl: bool = True,
) -> None:
    """Fused A on ``own_rows`` [w, 6144] (w <= 16) with ``weight`` [2624, 6144], pushed into the current slot (only
    the own rows below the group's ``rows``, the rows some rank reads)."""
    w = int(own_rows.shape[0])
    tactic = _tactic(w)
    if tactic is None or w * _N > workspace.max_width * workspace.hidden:
        raise ValueError(f"{w} own rows are not served by the q_a push")
    if (
        not own_rows.is_contiguous()
        or own_rows.dtype != torch.bfloat16
        or own_rows.data_ptr() % 32 != 0
        or weight.data_ptr() % 32 != 0
    ):
        # Never a silent fallback: every rank of the group must take the same launches.
        raise ValueError("q_a push: own rows / weight not contiguous 32-byte-aligned BF16")
    tile_rows = min(m for m in TACTICS if w <= m)
    dev = own_rows.device.index
    gemm = _compile_gemm(
        dev, tile_rows, bool(enable_pdl), workspace.rank_in_group, workspace.world, int(l2_prefetch)
    )
    bases = [int(b.data_ptr()) for b in workspace.peer_buffers]
    signal_addr = int(workspace.state.data_ptr()) + 4 * gt._SIGNAL_VALUE
    numel = int(workspace.buffer.shape[2])
    gemm(
        _from_dlpack(weight),
        _from_dlpack(own_rows, dynamic_m=True),
        Int64(bases[0]),
        Int64(bases[1]),
        Int64(bases[2]),
        Int64(bases[3]),
        Int64(signal_addr),
        Int64(numel),
        Int32(rows),
        _cuda.CUstream(torch.cuda.current_stream(own_rows.device).cuda_stream),
    )


def mla_a_norm_poll(
    workspace,
    rows: int,
    width: int,
    q_weight,
    kv_weight,
    q_eps: float,
    kv_eps: float,
    rope_width: int,
    *,
    enable_pdl: bool = True,
    q_out: Optional[torch.Tensor] = None,
    latent_out: Optional[torch.Tensor] = None,
    variant: str = "v1",
    stamp_ring: Optional[torch.Tensor] = None,
    debug_delay_ns: int = 0,
):
    """``mla_a_norm`` of the ``rows`` group rows the ``qa_push_gemm`` launches of the group pushed (``width`` per
    rank); clears the previous slot and advances the slot counter. Returns ``(q, latent)``.

    ``variant``: "v1" (``MlaANormPollKernel``, today's), "v2" (P4B ``MlaANormPollV2Kernel``: same outputs bit for bit)
    or "v1s" (v1 with stamps, diagnostic). ``stamp_ring`` (``p4b_stamp_ring``): per-CTA %globaltimer phase records
    (v2 / v1s; v1 with a ring runs v1s). ``debug_delay_ns``: v2 lab race test only."""
    q_width, kv_width = q_weight.shape[0], kv_weight.shape[0]
    dev = q_weight.device
    if q_out is None:
        q_out = torch.empty((rows, q_width), dtype=torch.bfloat16, device=dev)
    if latent_out is None:
        latent_out = torch.empty((rows, kv_width + rope_width), dtype=torch.bfloat16, device=dev)
    if variant == "v1" and stamp_ring is not None:
        variant = "v1s"
    if variant == "v1":
        kernel = _compile_norm(
            q_width,
            kv_width,
            rope_width,
            workspace.rank_in_group,
            workspace.world,
            bool(enable_pdl),
        )
        kernel(
            workspace.buffer,
            workspace.state,
            q_weight,
            kv_weight,
            q_out,
            latent_out,
            rows,
            width,
            q_eps,
            kv_eps,
        )
        return q_out, latent_out
    kernel = _compile_norm_p4b(
        variant,
        q_width,
        kv_width,
        rope_width,
        workspace.rank_in_group,
        workspace.world,
        bool(enable_pdl),
        stamp_ring is not None,
        int(debug_delay_ns),
    )
    kernel(
        workspace.buffer,
        workspace.state,
        q_weight,
        kv_weight,
        q_out,
        latent_out,
        rows,
        width,
        q_eps,
        kv_eps,
        stamp_ring.data_ptr() if stamp_ring is not None else 0,
    )
    return q_out, latent_out


def served(width: int, rows: int, workspace) -> bool:
    return (
        workspace is not None
        and workspace.world == 4
        and 1 <= width <= _MAX_ROWS
        and rows <= width * workspace.world
        and width * _N <= workspace.max_width * workspace.hidden
    )


__all__ = [
    "MlaANormPollKernel",
    "MlaANormPollStampKernel",
    "MlaANormPollV2Kernel",
    "QaPushKernel",
    "mla_a_norm_poll",
    "p4b_stamp_ring",
    "qa_push_gemm",
    "served",
]
