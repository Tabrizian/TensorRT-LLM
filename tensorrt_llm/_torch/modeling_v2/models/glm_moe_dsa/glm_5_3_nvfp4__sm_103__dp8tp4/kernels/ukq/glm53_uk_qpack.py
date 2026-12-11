# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Vendored from vLLM `vllm/models/deepseek_v32/nvidia/ops/glm53_uk_qpack.py`, patch glm53/v3.17.7-rc3
# (NVIDIA/InferenceMAX
# PR #1944 commit c5e1d00a, configs/glm53-vllm-patch/glm53-vllm.patch, sha256 0309364a...). Unchanged below this header
# except one line: `from vllm.cute_utils import cvt` -> `from . import cvt` (vLLM's cute_utils/cvt.py, vendored beside
# it). Served (through ``trt.py``) only when the dp8tp4 modeling's off-by-default `_P2C` switch is on (ledger P2C).
"""GLM-5.3 decode, absorbed-MLA query (gemm4 B1): the W_UK BMM and the FP8 query pack in one
kernel.

Stock MID decode (TP4 attention, 16 heads) runs ``ql_nope = q_nope @ W_UK_T`` (cuBLAS bmm, BF16
out) and then ``fused_q`` (CuTe DSL): ql_nope * (1 / q_scale) -> E4M3 into the packed FP8 query
``mqa[t, h, 0:512]``, the RoPE'd q_pe * (1 / q_scale) -> E4M3 into ``mqa[t, h, 512:576]``, and on
indexer layers the indexer query RoPE + per-head E4M3 quantization and the scaled head weights.
Each kernel boundary of that PDL chain costs >= ~1.3 us (gemm4 microbench: fused_q is 1.62 us of
the chain at 21 rows). Here:

* the GEMM is the vendored tcgen05 batched split-K kernel's mainloop (``glm53_splitk_gemm``,
  split 1: one K slice per CTA, FP32 accumulation in K order, the same values as cuBLAS); its
  epilogue rounds to BF16, scales by ``1 / q_scale`` and converts to E4M3 exactly as fused_q, and
  stores straight into ``mqa``;
* warp 3 of every GEMM CTA (idle in the vendored kernel) does fused_q's q_pe RoPE part and, on
  indexer layers, its indexer part, with fused_q's arithmetic copied verbatim.

Bit-identical to the stock pair (kernel test: ``mqa``, ``index_q_fp8``, ``index_weights_out``).
"""

from __future__ import annotations

import dataclasses
import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint8, Uint16, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from . import cvt

try:
    from .glm53_splitk_gemm import (
        SplitKTactic,
        _arch,
        _detect_leading_dim,
        _from_dlpack_dynamic,
        _smem_bytes,
        _smem_capacity_bytes,
        _tcgen05_fence,
        validate_tactic,
    )
except ImportError:  # loaded as a top-level module (benchmarks)
    from glm53_splitk_gemm import (  # type: ignore[no-redef]
        SplitKTactic,
        _arch,
        _detect_leading_dim,
        _from_dlpack_dynamic,
        _smem_bytes,
        _smem_capacity_bytes,
        _tcgen05_fence,
        validate_tactic,
    )

_ROPE_DIM = 64
_NOPE_DIM = 512
_IDX_DIM = 128
#: kattn3 X1W: token-tile width of the one-wave path at 65-128 tokens.
X1W_MMA_N = 128


# fused_q's RoPE `a * c - b * s` / `a * c + b * s` compiles to fma(a, c, -(b * s)) / fma(a, c, b * s)
# (the first product fused; gemm4 diag_rope.py, 9.8M samples). Spell that out in PTX so the
# result does not depend on this kernel's own contraction choices.
@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip), c.ir_value(loc=loc, ip=ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def _neg(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip)],
            "neg.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


def _asm_void(args, text, cons):
    llvm.inline_asm(
        None,
        args,
        text,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    _asm_void([], f"bar.sync {bar_id}, {count};", "")


@dsl_user_op
def _copy_pack(saddr, gaddr, *, loc=None, ip=None):
    # one 16-byte pack, shared -> global
    _asm_void(
        [saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0];"
        " st.global.v4.b32 [$1], {a, b, c, d}; }",
        "r,l",
    )


class UkQpackKernel:
    """Swap-AB batched GEMM: kernel-M = L (W_UK_T columns, 512), kernel-N = tokens, kernel-L =
    heads; A = W_UK_T^T [L, P] (weights, loaded before the PDL wait), B = q_nope [M, P]."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        num_heads: int,
        num_idx_heads: int,
        has_indexer: bool,
        index_rope_interleave: bool,
        arch: str = "sm_100",
        trigger: str = "early",
        rope_unroll: int = 2,
        qpe_mode: str = "",
        epi_mode: str = "",
    ) -> None:
        assert tactic.split_k == 1
        self.acc_dtype = cutlass.Float32
        self.arch = arch
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = tactic.cta_k
        self.num_ab_stage = tactic.ab_stages
        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.num_tmem_cols = max(32, 1 << (tactic.mma_n - 1).bit_length())
        # Epilogue store. "direct": the TMEM-load fragment straight to global (vendored B1, byte stores).
        # kattn3 X1W "staged": FP8 tile -> shared [token][64 features], then 16-byte packs per token row (4 per
        # token). Default: "staged" for one 128-token tile, else "direct" (the shipped <= 64-row kernel is unchanged).
        self.epi_mode = epi_mode or ("staged" if tactic.mma_n > 64 else "direct")
        assert self.epi_mode in ("direct", "staged"), self.epi_mode
        self.staging_bytes = tactic.mma_m * tactic.mma_n if self.epi_mode == "staged" else 0
        self.smem_bytes = _smem_bytes(tactic, tactic.ab_stages) + (
            self.staging_bytes + 256 if self.staging_bytes else 0
        )
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.num_heads = num_heads
        self.num_idx_heads = num_idx_heads if has_indexer else 0
        self.has_indexer = has_indexer
        self.index_rope_interleave = index_rope_interleave
        # early: launch_dependents once the weight loads are issued (vendored behaviour);
        # late: after the epilogue stores (the dependent cannot co-reside early)
        self.trigger = trigger
        self.rope_unroll = rope_unroll
        # q_pe RoPE + FP8 work placement. "w3": warp 3 of every CTA (vendored B1). kattn3 X1W "split": the B DMA
        # warp (warp 1) also serves q_pe right after issuing its loads, so 2 warps per CTA share it (two virtual
        # warps per CTA). "off": no q_pe work (microbenchmarks only). Default: "split" for one 128-token tile
        # (65-128 tokens on 128 CTAs would leave one warp per token serving all 16 heads), else "w3".
        self.qpe_mode = qpe_mode or ("split" if tactic.mma_n > 64 else "w3")
        assert self.qpe_mode in ("w3", "split", "off"), self.qpe_mode
        # warps per token >= 2 (tokens <= 64 on >= 128 GEMM CTAs, or <= 128 tokens with "split"): <= heads / 2
        # heads per warp; X1W with "w3" has one warp per token, which serves every head.
        self.max_heads_per_warp = (
            num_heads if tactic.mma_n > 64 and self.qpe_mode == "w3" else (num_heads + 1) // 2
        )
        if has_indexer:
            assert num_idx_heads % 4 == 0

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        rope: cute.Tensor,
        q_scale: cute.Tensor,
        mqa: cute.Tensor,
        idx_q: cute.Tensor,
        idx_rope: cute.Tensor,
        idx_w: cute.Tensor,
        idx_q_fp8: cute.Tensor,
        idx_w_out: cute.Tensor,
        weight_scale: Float32,
        stream: _cuda.CUstream,
    ):
        self.kernel(
            a,
            b,
            c,
            positions,
            q_pe,
            rope,
            q_scale,
            mqa,
            idx_q,
            idx_rope,
            idx_w,
            idx_q_fp8,
            idx_w_out,
            weight_scale,
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n),
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=cute.Int64(self.smem_bytes + 1024),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        rope: cute.Tensor,
        q_scale: cute.Tensor,
        mqa: cute.Tensor,
        idx_q: cute.Tensor,
        idx_rope: cute.Tensor,
        idx_w: cute.Tensor,
        idx_q_fp8: cute.Tensor,
        idx_w_out: cute.Tensor,
        weight_scale: Float32,
    ):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        grid_dim = cute.arch.grid_dim()
        bidx = block_idx[0]
        n_idx = block_idx[1]
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)
        bar_full = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator
        if const_expr(self.epi_mode == "staged"):
            # kattn3 X1W: FP8 output tile [token][feature] for the 16-byte pack stores
            staging = cute_ext.allocate(
                Uint8,
                cute.AddressSpace.smem,
                cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                alignment=128,
            )

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k
        cta_linear = bidx + grid_dim[0] * (n_idx + grid_dim[1] * l_idx)
        num_ctas = grid_dim[0] * grid_dim[1] * grid_dim[2]

        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            if const_expr(self.qpe_mode == "split"):
                self.dma_b_qpe_warp(
                    bar_full,
                    bar_empty,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                    sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                    k_tile_count,
                    positions,
                    q_pe,
                    rope,
                    q_scale,
                    mqa,
                    2 * cta_linear + 1,
                    2 * num_ctas,
                )
            else:
                self.dma_warp(
                    bar_full,
                    bar_empty,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                    sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                    k_tile_count,
                    False,
                )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx == 3:
            if const_expr(self.qpe_mode == "split"):
                self.qpe_warp(positions, q_pe, rope, q_scale, mqa, 2 * cta_linear, 2 * num_ctas)
            elif const_expr(self.qpe_mode == "w3"):
                self.qpe_warp(positions, q_pe, rope, q_scale, mqa, cta_linear, num_ctas)
            if const_expr(self.has_indexer):
                self.indexer_warp(
                    positions,
                    idx_q,
                    idx_rope,
                    idx_w,
                    idx_q_fp8,
                    idx_w_out,
                    weight_scale,
                    cta_linear,
                    num_ctas,
                )
        elif warp_idx >= 4:
            if const_expr(self.epi_mode == "staged"):
                self.epilog_warp_staged(
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128,
                    utils.LayoutEnum.from_tensor(mC),
                    q_scale,
                    staging,
                    mqa,
                    bidx,
                    n_idx,
                    l_idx,
                )
            else:
                self.epilog_warp(
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128,
                    utils.LayoutEnum.from_tensor(mC),
                    q_scale,
                )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a):
            cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(is_a and self.trigger == "early"):
            cute.arch.griddepcontrol_launch_dependents()
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def dma_b_qpe_warp(
        self,
        bar_full,
        bar_empty,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_count: cutlass.Int32,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        rope: cute.Tensor,
        q_scale: cute.Tensor,
        mqa: cute.Tensor,
        vwarp: Int32,
        num_vwarps: Int32,
    ):
        """kattn3 X1W "split": the B (q_nope) DMA warp issues its loads (after the PDL wait, as dma_warp), then
        serves its share of the q_pe work (virtual warp 2 * cta + 1 of 2 * CTAs) before its tail waits."""
        stages = self.num_ab_stage
        cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self.qpe_warp(positions, q_pe, rope, q_scale, mqa, vwarp, num_vwarps)
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = self.num_tmem_cols
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            _tcgen05_fence(before=False)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1
        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        d_layout: cutlass.Constexpr,
        q_scale: cute.Tensor,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        # Same TMEM load pattern as the vendored BF16 epilogue.
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                BFloat16,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(Float8E4M3FN, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        inv_scale = 1.0 / q_scale[0]
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        # stock: bf16 = round(acc) (cuBLAS output), then fused_q: e4m3(f32(bf16) * (1 / q_scale))
        rD.store((rAcc.load().to(BFloat16).to(Float32) * inv_scale).to(Float8E4M3FN))
        cute_ext.partition_and_copy(
            thr_t2r, cute.recast_tensor(rD, Uint8), gD_epi[None, None, 0, 0]
        )
        if cutlass.const_expr(self.trigger == "late"):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.experimental.jit
    def epilog_warp_staged(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        d_layout: cutlass.Constexpr,
        q_scale: cute.Tensor,
        staging: cute.Tensor,
        mqa: cute.Tensor,
        bidx: Int32,
        n_idx: Int32,
        l_idx: Int32,
    ):
        """kattn3 X1W: as epilog_warp (same values), but the FP8 tile goes to shared memory first and leaves as
        16-byte packs, one 64-byte row (4 packs) per token: mqa[t, h, 64 * bidx : 64 * bidx + 64]."""
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                BFloat16,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(Float8E4M3FN, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        inv_scale = 1.0 / q_scale[0]
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        rD.store((rAcc.load().to(BFloat16).to(Float32) * inv_scale).to(Float8E4M3FN))
        cute_ext.partition_and_copy(thr_t2r, cute.recast_tensor(rD, Uint8), staging)
        _bar_sync(1, 128)
        num_tokens = mqa.shape[0]
        tok0 = n_idx * self.cta_n
        row_packs = self.cta_m // 16
        tok_stride = self.num_heads * (_NOPE_DIM + _ROPE_DIM)
        sbase = staging.iterator.toint()
        gbase = (
            mqa.iterator.toint()
            + cutlass.Int64(l_idx) * cutlass.Int64(_NOPE_DIM + _ROPE_DIM)
            + cutlass.Int64(bidx) * cutlass.Int64(self.cta_m)
        )
        for it in cutlass.range_constexpr((self.cta_n * row_packs + 127) // 128):
            pack = it * 128 + epi_tid
            tok = pack // row_packs
            c = pack - tok * row_packs
            if tok0 + tok < num_tokens:
                _copy_pack(
                    sbase + tok * self.cta_m + c * 16,
                    gbase
                    + cutlass.Int64(tok0 + tok) * cutlass.Int64(tok_stride)
                    + cutlass.Int64(c * 16),
                )
        if cutlass.const_expr(self.trigger == "late"):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def qpe_warp(
        self,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        q_pe_rope_cache: cute.Tensor,
        q_scale: cute.Tensor,
        mqa_output: cute.Tensor,
        cta_linear: Int32,
        num_ctas: Int32,
    ):
        """fused_q's MQA RoPE part (nope_dim 512), same arithmetic; scalar loads/stores (the strided
        views' alignment is not known at compile time). Token-major: warp w serves token w // wpt and
        heads (w % wpt) + k * wpt, so the position and cos/sin loads happen once per warp."""
        lane_id = cute.arch.lane_idx()
        cute.arch.griddepcontrol_wait()
        num_tokens = positions.shape[0]
        wpt = (
            num_ctas // num_tokens
        )  # >= 2 at <= 64 tokens; X1W (128-token tile): >= 1 at <= 128 tokens
        inv_scale = 1.0 / q_scale[0]
        for token_id in cutlass.range(cta_linear // wpt, num_tokens, num_ctas // wpt, unroll=1):
            pos = positions[token_id]
            h0 = cta_linear % wpt
            # issue every q_pe load of this warp first (independent), then the rope cache loads
            q0s = cute.make_rmem_tensor(self.max_heads_per_warp, Float32)
            q1s = cute.make_rmem_tensor(self.max_heads_per_warp, Float32)
            for k in cutlass.range_constexpr(self.max_heads_per_warp):
                head_id = h0 + k * wpt
                if head_id < self.num_heads:
                    q0s[k] = q_pe[token_id, head_id, 2 * lane_id].to(Float32)
                    q1s[k] = q_pe[token_id, head_id, 2 * lane_id + 1].to(Float32)
            rCos = q_pe_rope_cache[pos, 0 + lane_id].to(Float32)
            rSin = q_pe_rope_cache[pos, 32 + lane_id].to(Float32)
            for k in cutlass.range_constexpr(self.max_heads_per_warp):
                head_id = h0 + k * wpt
                if head_id < self.num_heads:
                    q0 = q0s[k]
                    q1 = q1s[k]
                    r0 = _mul_rn(_fma_rn(q0, rCos, _neg(_mul_rn(q1, rSin))), inv_scale)
                    r1 = _mul_rn(_fma_rn(q1, rCos, _mul_rn(q0, rSin)), inv_scale)
                    pair = cvt.fp32x2_to_fp8x2(r0, r1)  # low byte = r0
                    mqa_output[token_id, head_id, 512 + 2 * lane_id] = Uint8(pair & Uint16(0xFF))
                    mqa_output[token_id, head_id, 513 + 2 * lane_id] = Uint8(pair >> Uint16(8))

    @cute.jit
    def indexer_warp(
        self,
        positions: cute.Tensor,
        idx_q: cute.Tensor,
        idx_q_rope_cache: cute.Tensor,
        idx_weights: cute.Tensor,
        idx_q_fp8: cute.Tensor,
        idx_weights_out: cute.Tensor,
        weight_scale: Float32,
        cta_linear: Int32,
        num_ctas: Int32,
    ):
        """fused_q's indexer part, same arithmetic, scalar loads/stores: four indexer heads
        (8-lane subwarps) per warp iteration. Element map per sublane s (head_dim 128):
        rope part interleaved: q[8s .. 8s+7]; else q[4s .. 4s+3] and q[32+4s .. 32+4s+3];
        nope part q[64 + 8s .. 64 + 8s + 7]; cos[4s .. 4s+3], sin[32 + 4s .. 32 + 4s + 3]."""
        lane_id = cute.arch.lane_idx()
        subwarp_id = lane_id // 8
        sublane_id = lane_id % 8
        cute.arch.griddepcontrol_wait()
        groups = self.num_idx_heads // 4
        num_units = positions.shape[0] * groups
        for unit in cutlass.range(cta_linear, num_units, num_ctas, unroll=1):
            token_id = unit // groups
            head_id = (unit - token_id * groups) * 4 + subwarp_id
            pos = positions[token_id]
            rQ_rope_f32 = cute.make_rmem_tensor(8, Float32)
            rQ_nope_f32 = cute.make_rmem_tensor(8, Float32)
            for i in cutlass.range_constexpr(8):
                if cutlass.const_expr(self.index_rope_interleave):
                    rQ_rope_f32[i] = idx_q[token_id, head_id, 8 * sublane_id + i].to(Float32)
                else:
                    if cutlass.const_expr(i < 4):
                        rQ_rope_f32[i] = idx_q[token_id, head_id, 4 * sublane_id + i].to(Float32)
                    else:
                        rQ_rope_f32[i] = idx_q[token_id, head_id, 32 + 4 * sublane_id + (i - 4)].to(
                            Float32
                        )
                rQ_nope_f32[i] = idx_q[token_id, head_id, 64 + 8 * sublane_id + i].to(Float32)
            rCos = cute.make_rmem_tensor(4, Float32)
            rSin = cute.make_rmem_tensor(4, Float32)
            for i in cutlass.range_constexpr(4):
                rCos[i] = idx_q_rope_cache[pos, 4 * sublane_id + i].to(Float32)
                rSin[i] = idx_q_rope_cache[pos, 32 + 4 * sublane_id + i].to(Float32)

            for i in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.index_rope_interleave):
                    a0 = rQ_rope_f32[i * 2 + 0]
                    a1 = rQ_rope_f32[i * 2 + 1]
                    rQ_rope_f32[i * 2 + 0] = _fma_rn(a0, rCos[i], _neg(_mul_rn(a1, rSin[i])))
                    rQ_rope_f32[i * 2 + 1] = _fma_rn(a1, rCos[i], _mul_rn(a0, rSin[i]))
                else:
                    # fused_q's non-interleaved form compiles the second sum as fma(a0, sin, a1 * cos)
                    a0 = rQ_rope_f32[0 + i]
                    a1 = rQ_rope_f32[4 + i]
                    rQ_rope_f32[0 + i] = _fma_rn(a0, rCos[i], _neg(_mul_rn(a1, rSin[i])))
                    rQ_rope_f32[4 + i] = _fma_rn(a0, rSin[i], _mul_rn(a1, rCos[i]))

            amax = Float32(1e-4)
            for i in cutlass.range_constexpr(8):
                amax = cute.arch.fmax(amax, cute.math.absf(rQ_rope_f32[i]))
                amax = cute.arch.fmax(amax, cute.math.absf(rQ_nope_f32[i]))
            for i in cutlass.range_constexpr(3):
                other = cute.arch.shuffle_sync_bfly(amax, 1 << i)
                amax = cute.arch.fmax(amax, other)

            scale = amax * (1.0 / 448.0)
            bits = scale.bitcast(Uint32)
            exp_bits = (bits + Uint32(0x007FFFFF)) & Uint32(0x7F800000)
            scale = exp_bits.bitcast(Float32)
            inv_scale = (Uint32(0x7F000000) - exp_bits).bitcast(Float32)
            for i in cutlass.range_constexpr(8):
                rQ_nope_f32[i] *= inv_scale
                rQ_rope_f32[i] *= inv_scale

            rQ_nope_f8 = cute.make_rmem_tensor(8, Float8E4M3FN)
            rQ_nope_f8.store(rQ_nope_f32.load().to(Float8E4M3FN))
            rQ_rope_f8 = cute.make_rmem_tensor(8, Float8E4M3FN)
            rQ_rope_f8.store(rQ_rope_f32.load().to(Float8E4M3FN))
            n8 = cute.recast_tensor(rQ_nope_f8, Uint8)
            r8 = cute.recast_tensor(rQ_rope_f8, Uint8)
            for i in cutlass.range_constexpr(8):
                idx_q_fp8[token_id, head_id, 64 + 8 * sublane_id + i] = n8[i]
                if cutlass.const_expr(self.index_rope_interleave):
                    idx_q_fp8[token_id, head_id, 8 * sublane_id + i] = r8[i]
                else:
                    if cutlass.const_expr(i < 4):
                        idx_q_fp8[token_id, head_id, 4 * sublane_id + i] = r8[i]
                    else:
                        idx_q_fp8[token_id, head_id, 32 + 4 * sublane_id + (i - 4)] = r8[i]

            if sublane_id == 0:
                w = idx_weights[token_id, head_id].to(Float32)
                idx_weights_out[token_id, head_id] = w * scale * weight_scale


@cute.experimental.jit
def _uk_call(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    positions: cute.Tensor,
    q_pe: cute.Tensor,
    rope: cute.Tensor,
    q_scale: cute.Tensor,
    mqa: cute.Tensor,
    idx_q: cute.Tensor,
    idx_rope: cute.Tensor,
    idx_w: cute.Tensor,
    idx_q_fp8: cute.Tensor,
    idx_w_out: cute.Tensor,
    weight_scale: Float32,
    stream: _cuda.CUstream,
):
    sel = lambda t, m: cute.make_tensor(t.iterator, cute.select(t.layout, mode=m))  # noqa: E731
    gemm_op(
        sel(a, [1, 2, 0]),
        sel(b, [2, 1, 0]),
        sel(c, [1, 2, 0]),
        positions,
        q_pe,
        rope,
        q_scale,
        mqa,
        idx_q,
        idx_rope,
        idx_w,
        idx_q_fp8,
        idx_w_out,
        weight_scale,
        stream,
    )


def _dyn(t: torch.Tensor, align: int = 16):
    return _from_dlpack_dynamic(t, _detect_leading_dim_any(t), assumed_align=align)


def _detect_leading_dim_any(t: torch.Tensor) -> int:
    for dim in range(t.dim() - 1, -1, -1):
        if t.stride(dim) == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


_COMPILED: dict = {}


def _compiled(
    device_index: int,
    key: tuple,
    num_heads: int,
    num_idx_heads: int,
    has_indexer: bool,
    interleave: bool,
    tactic: SplitKTactic,
    args: tuple,
    opts: tuple = (),
):
    fn = _COMPILED.get((device_index, key, opts))
    if fn is None:
        gemm = UkQpackKernel(
            tactic=tactic,
            num_heads=num_heads,
            num_idx_heads=num_idx_heads,
            has_indexer=has_indexer,
            index_rope_interleave=interleave,
            arch=_arch(device_index),
            **dict(opts),
        )
        with torch.cuda.device(device_index):
            fn = cute_ext.compile(
                _uk_call,
                gemm,
                *args,
                Float32(0.0),
                _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            )
        _COMPILED[(device_index, key, opts)] = fn
    return fn


def run_uk_qpack(
    w_uk_t: torch.Tensor,
    q_nope_t: torch.Tensor,
    q_pe: torch.Tensor,
    positions: torch.Tensor,
    rope_cache: torch.Tensor,
    q_scale: torch.Tensor,
    mqa: torch.Tensor,
    tactic: SplitKTactic,
    *,
    index_q: torch.Tensor | None = None,
    index_rope_cache: torch.Tensor | None = None,
    index_weights: torch.Tensor | None = None,
    index_q_fp8: torch.Tensor | None = None,
    index_weights_out: torch.Tensor | None = None,
    weight_scale: float = 0.0,
    index_rope_interleave: bool = False,
    opts: tuple = (),
) -> None:
    """mqa[:, :, :512] = e4m3(bf16(q_nope @ W_UK_T) / q_scale); mqa[:, :, 512:] = e4m3(rope(q_pe) /
    q_scale); with index_q: fused_q's indexer outputs. w_uk_t [H, P, L], q_nope_t [H, M, P]
    (P contiguous), q_pe [M, H, 64], mqa [M, H, 576] (float8_e4m3fn)."""
    H, M, P = q_nope_t.shape
    L = w_uk_t.shape[2]
    assert w_uk_t.shape == (H, P, L) and L == _NOPE_DIM and q_pe.shape == (M, H, _ROPE_DIM)
    cap = _smem_capacity_bytes(q_nope_t.get_device())
    if tactic.mma_n == X1W_MMA_N:
        # kattn3 X1W: 65-128 tokens in ONE 128-token tile (grid 8 x 1 x heads = 128 CTAs, one wave at one
        # CTA per SM). The vendored low-M policy stops at 64 tokens (F1b's two 64-token tiles = 256 CTAs
        # ran two waves: 5.25 us vs ~2.7 at one wave [E3346]); tcgen05 M=64 takes any N <= 256 in steps of 8.
        assert 1 <= M <= X1W_MMA_N and tactic.split_k == 1, (M, tactic)
        # the staged epilogue addresses mqa as a contiguous [M, H, 576] byte array
        assert mqa.is_contiguous() and mqa.shape == (M, H, _NOPE_DIM + _ROPE_DIM), (
            mqa.shape,
            mqa.stride(),
        )
        validate_tactic(dataclasses.replace(tactic, mma_n=64), 64, L, P, smem_capacity=cap)
        if _smem_bytes(tactic, tactic.ab_stages) > cap:
            raise ValueError(f"tactic {tactic} needs more than {cap} B of shared memory")
    else:
        validate_tactic(tactic, M, L, P, smem_capacity=cap)
    mqa_u8 = mqa.view(torch.uint8)
    out = mqa_u8[:, :, :L].transpose(0, 1)  # [H, M, L], L contiguous
    tensors = (w_uk_t.transpose(-2, -1), q_nope_t.transpose(-2, -1), out.transpose(-2, -1))
    leading = tuple(_detect_leading_dim(t) for t in tensors)
    has_indexer = index_q is not None
    dev = q_nope_t.get_device()
    if not has_indexer:  # dummies of fixed rank/dtype, never touched (const_expr)
        index_q, index_rope_cache = q_pe, rope_cache
        index_weights = index_weights_out = _dummy_w(dev)
        index_q_fp8 = mqa_u8
    else:
        index_q_fp8 = index_q_fp8.view(torch.uint8)
    aux = (
        positions,
        q_pe,
        rope_cache,
        q_scale,
        mqa_u8,
        index_q,
        index_rope_cache,
        index_weights,
        index_q_fp8,
        index_weights_out,
    )
    args = tuple(_from_dlpack_dynamic(t, ld) for t, ld in zip(tensors, leading)) + tuple(
        _dyn(t, 4 if t.dtype in (torch.float32, torch.int64) and t.dim() <= 2 else 16) for t in aux
    )
    key = (
        tactic,
        leading,
        H,
        index_q.shape[1] if has_indexer else 0,
        has_indexer,
        bool(index_rope_interleave),
        tuple(str(t.dtype) for t in aux),
        tuple(_detect_leading_dim_any(t) for t in aux),
        tuple(t.dim() for t in aux),
    )
    with torch.cuda.device(dev):
        compiled = _compiled(
            dev,
            key,
            H,
            index_q.shape[1] if has_indexer else 0,
            has_indexer,
            bool(index_rope_interleave),
            tactic,
            args,
            opts,
        )
        compiled(
            *args, Float32(weight_scale), _cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        )


@functools.cache
def _dummy_w(dev: int) -> torch.Tensor:
    return torch.zeros(1, 4, dtype=torch.float32, device=f"cuda:{dev}")


__all__ = ["UkQpackKernel", "X1W_MMA_N", "run_uk_qpack"]
