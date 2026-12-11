# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inline-PTX pieces of the qchain kernel beyond stream_gemm's: scalar loads and the per-head readiness counters."""

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_acquire_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """``ld.acquire.gpu`` of a readiness counter (pairs with ``red_release_gpu_add``)."""
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def red_release_gpu_add(addr: Int64, value: Int32, *, loc=None, ip=None):
    """``red.release.gpu.add``: publishes every write this thread ordered before it (after a CTA barrier, every write of
    the barrier's participants, by cumulativity)."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "red.release.gpu.global.add.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_acq_rel_gpu_add(addr: Int64, value: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_relaxed_gpu_u32(addr: Int64, value: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.b32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def named_barrier_sync(barrier_id: int, threads: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {barrier_id}, {threads};", "", loc=loc, ip=ip)


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None):
    _asm(None, [], f"nanosleep.u32 {ns};", "", loc=loc, ip=ip)


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "", loc=loc, ip=ip)


@dsl_user_op
def ld_global_cg_v4_u32(addr: Int64, *, loc=None, ip=None):
    """16 bytes through L2 only (``.cg``): data another CTA of this grid published."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


__all__ = [
    "Uint32",
    "atom_acq_rel_gpu_add",
    "fence_acq_rel_gpu",
    "ld_global_cg_v4_u32",
    "ld_acquire_gpu_u32",
    "ld_global_s32",
    "named_barrier_sync",
    "nanosleep",
    "red_release_gpu_add",
    "st_relaxed_gpu_u32",
]
