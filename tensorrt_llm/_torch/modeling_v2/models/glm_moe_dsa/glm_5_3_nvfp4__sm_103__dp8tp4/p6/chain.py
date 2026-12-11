# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P6: the GLM-5.3 decode MoE chain (frecv dispatch -> swap-AB FC1 / FC2 -> finPush -> frecv close) on
TRT-LLM's MegaMoE weights. Adapted from vLLM's ``frecv.py``, ``moex_tail.py`` and ``glm53_cute_swapab.py`` (Apache-2.0,
Copyright contributors to the vLLM project; see ``__init__.py``) without their modular-kernel plumbing.

One call routes a decode step's MoE rows over the EP group:

1. ``frecv_dispatch`` (one kernel, main stream): sends this rank's NVFP4 rows, ids and weights over FlashInfer's
   one-sided Lamport transport; the received rows land in ``Buffers`` (the tensors FC1 gathers from), and one
   routing CTA writes moe_sort's outputs (route tile 64) into the call's ``CuteSlot`` during the flight.
2. swap-AB FC1 (gather, exact SwiGLU epilogue, NVFP4 output, early weights, dynamic gather) and FC2 (K=64 MMA,
   unweighted rows): the vendored glm53/fc2 fork, reading MegaMoE's FC1 / FC2 weights and scale factors in place
   (``GATE_FIRST``).
3. The finalize + combine, one kernel (``Transport.combine``):
   - ``"finpush"``: ``moex_fin_push`` (FULL, a1f): every receive row's finalized partial (its local
     top-k entries summed in FP32, rounded to BF16) goes to its source's Lamport combine landing row (own rows locally),
     then this rank's tokens are received and their partials reduced: one BF16 rounding more than the base.
   - ``"rows"`` (B, the default; ``csrc/finrows.cu``): every receive row's local entries' GEMM2 rows go unweighted to
     the source's
     landing rows ``t * top_k + k``, and this rank's tokens are received and reduced with the base tail's arithmetic
     (one FP32 FMA per k in k order from +0, one BF16 rounding): the base's rounding points, bit for bit on the same
     GEMM2 rows.
4. ``frecv_close`` on a side stream: re-arms the landed rows and the round's ids rows and advances the epoch;
   joined before the next call's dispatch (``join``) and at the end of the step (``join``).

State per process: one FlashInfer ``NVLinkOneSidedAlltoAll`` (NVFP4 dispatch format, Lamport on, CFT off), frecv's
three landing buffers (one MNNVL allocation), the a1 counters and a local own-row buffer. A layer's landing buffer
is ``beta = position % 3`` over the P6 layers (the last moved off the first one's), as in the reference.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch

from tensorrt_llm.logger import logger

_CSRC = Path(__file__).parent / "csrc"
_NUM_BUFFERS = 3
_ALIGN = 1 << 16
_ASSUMED_CLOCK_HZ = 2_000_000_000
# The FlashInfer Lamport header this port was validated with: TRT-LLM's FlashInfer 0.7.3 (the reference validated
# 0.7.4's c370c287..., which differs only in the sm_107 architecture guard).
LAMPORT_SHA256 = "5d364527d8592353d69f6bc18851738c4384436c5f0eaf3a8736c8cf2d71ff63"
ROUTE_TILE = int(os.environ.get("TRTLLM_P6_ROUTE_TILE", "64"))
# kgemm EW: FC1 loads its guessed first tile's first stages before its PDL wait (+ L2 prefetch of K tiles).
EW_STAGES = int(os.environ.get("TRTLLM_P6_EW_STAGES", "16"))
EW_L2_KTILES = int(os.environ.get("TRTLLM_P6_EW_L2", "15"))
LEAN_ROUTE = os.environ.get("TRTLLM_P6_LEAN_ROUTE", "1") != "0"
CLOSE_ON_SIDE = os.environ.get("TRTLLM_P6_CLOSE_SIDE", "1") != "0"
COMBINES = ("finpush", "rows")


def lamport_header_sha256() -> Optional[str]:
    try:
        from flashinfer.jit import env as jit_env

        header = jit_env.FLASHINFER_INCLUDE_DIR / "flashinfer" / "comm" / "moe_alltoall_lamport.cuh"
        return hashlib.sha256(header.read_bytes()).hexdigest()
    except Exception:  # noqa: BLE001
        return None


@functools.cache
def _module(name: str):
    """JIT-build ``csrc/<name>.cu`` with FlashInfer's toolchain (the module name carries the source hash)."""
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    src = _CSRC / f"{name}.cu"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:10]
    extra = ["-DENABLE_BF16"] if name == "moex_tail" else []
    spec = gen_jit_spec(
        f"trtllm_p6_{name}_{digest}",
        [src],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list() + extra,
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
    )
    return spec.build_and_load()


def _align(n: int, a: int = _ALIGN) -> int:
    return (n + a - 1) // a * a


class Buffers:
    """frecv's landing rows on every EP rank (one MNNVL allocation, every slice mapped): ``_NUM_BUFFERS`` buffers of
    [ep * T_cap] payload rows (H/2 bytes) and scale rows (H/16 bytes), armed with the sentinels; plus this rank's
    receive-id / weight rows, the re-arm mask and the routing scratch (the reference frecv.Buffers)."""

    def __init__(
        self, ws: torch.Tensor, ep: int, rank: int, tcap: int, hidden: int, top_k: int, mem=None
    ):
        self.mem = mem  # keeps the MNNVL allocation alive
        self.ws = ws  # [ep, bytes] uint8, rank r's slice = ws[r]
        self.ep, self.rank, self.tcap, self.top_k = ep, rank, tcap, top_k
        self.pay_bytes = hidden // 2
        self.sc_bytes = hidden // 16
        pay_region = _align(ep * tcap * self.pay_bytes)
        sc_region = _align(ep * tcap * self.sc_bytes)
        self.pay_region, self.sc_region = pay_region, sc_region
        self.pay_off = [b * (pay_region + sc_region) for b in range(_NUM_BUFFERS)]
        self.sc_off = [o + pay_region for o in self.pay_off]
        dev = ws.device
        self.recv_ids = torch.empty((ep * tcap, top_k), dtype=torch.int32, device=dev)
        self.recv_w = torch.empty((ep * tcap, top_k), dtype=torch.float32, device=dev)
        self.rearm = torch.zeros(tcap, dtype=torch.int64, device=dev)
        self.scratch = torch.zeros(160, dtype=torch.int32, device=dev)
        self._views: dict = {}

    @staticmethod
    def nbytes(ep: int, tcap: int, hidden: int) -> int:
        return _NUM_BUFFERS * (
            _align(ep * tcap * (hidden // 2)) + _align(ep * tcap * (hidden // 16))
        )

    def arm(self) -> None:
        """Arm this rank's slice (payload words 0x88888888, scale words 0xFFFFFFFF)."""
        mine = self.ws[self.rank]
        for b in range(_NUM_BUFFERS):
            mine.narrow(0, self.pay_off[b], self.pay_region).fill_(0x88)
            mine.narrow(0, self.sc_off[b], self.sc_region).fill_(0xFF)

    def views(self, beta: int, T: int):
        key = (beta, T)
        got = self._views.get(key)
        if got is None:
            mine = self.ws[self.rank]
            m = self.ep * T
            x = mine.narrow(0, self.pay_off[beta], m * self.pay_bytes).view(m, self.pay_bytes)
            sf = mine.narrow(0, self.sc_off[beta], m * self.sc_bytes).view(m, self.sc_bytes)
            got = (x, sf.view(torch.float8_e4m3fn), self.recv_ids[:m], self.recv_w[:m])
            self._views[key] = got
        return got


def fi_layout(comm, top_k: int, hidden: int) -> SimpleNamespace:
    """Byte offsets of FlashInfer's Lamport regions in a rank's slice (the reference frecv.fi_layout)."""
    idx = comm._index
    meta = comm.metainfo
    max_t = int(meta[idx.LAMPORT_MAX_NUM_TOKENS_INDEX])
    rows = comm.ep_size * max_t
    a = int(idx.WORKSPACE_ALIGNMENT)
    topk_row = 16 * ((top_k + 3) // 4)
    payload = _align(rows * (hidden // 2), a)
    scale = _align(rows * (hidden // 16), a)
    weights = _align(rows * topk_row, a)
    ids_set = _align(rows * topk_row, a)
    landing = int(meta[idx.LAMPORT_LANDING_OFFSET_INDEX])
    combine = int(meta[idx.LAMPORT_COMBINE_LANDING_OFFSET_INDEX])
    weights_off = landing + payload + scale
    ids_off = weights_off + weights
    if ids_off + 2 * ids_set != combine:
        raise RuntimeError(
            f"P6 frecv: FlashInfer's Lamport landing layout is not the expected one "
            f"(ids end {ids_off + 2 * ids_set} vs combine landing {combine})"
        )
    state = int(meta[idx.LAMPORT_STATE_OFFSET_INDEX])
    return SimpleNamespace(
        ids_off=ids_off,
        ids_set=ids_set,
        weights_off=weights_off,
        state=state,
        mask=state + 128,  # kLamportSourceMaskOffset = kCachelineAlignment
        ttr=int(meta[idx.TOPK_TARGET_RANKS_OFFSET_INDEX]),
        combine=combine,
        combine_rows=rows,
        timeout=int(comm.config.timeout_sec) * _ASSUMED_CLOCK_HZ,
        pdl=bool(getattr(comm, "_enable_pdl", True)),
    )


class CuteSlot:
    """moe_sort's outputs for one call size m = ep * T, written by frecv's routing CTA
    (the reference frecv.CuteSlot)."""

    def __init__(
        self, m: int, top_k: int, num_experts: int, num_local: int, tile: int, dev
    ) -> None:
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

        e = m * top_k
        max_tiles = get_max_num_tiles(m, top_k, num_local, tile)
        i32 = dict(dtype=torch.int32, device=dev)
        self.m, self.top_k, self.tile = m, top_k, tile
        self.tile2e = torch.empty(max_tiles, **i32)
        self.lim = torch.empty(max_tiles, **i32)
        self.e2p = torch.empty((m, top_k), **i32)
        self.p2e = torch.empty(max_tiles * tile, **i32)
        self.total = torch.zeros(1, **i32)
        self.nne = torch.zeros(1, **i32)
        self.w = torch.empty(
            e, dtype=torch.float32, device=dev
        )  # the kernel's weights copy (unused here)
        self.ntpe = torch.empty(num_experts, **i32)  # tokens per expert (unused here)
        self.rlist = torch.empty(2 * e, **i32)  # the lean routing CTA's (entry, code) list scratch

    def kernel_args(self):
        # frecv_dispatch's slot order: total, e2p, p2(t|e), weights, ntpe, cta_batch, cta_mn, nne
        return (self.total, self.e2p, self.p2e, self.w, self.ntpe, self.tile2e, self.lim, self.nne)


class Weights:
    """One MegaMoE layer's NVFP4 experts as the swap-AB kernels read them (views, no copies)."""

    def __init__(self, backend) -> None:
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

        e = int(backend.expert_size_per_partition)
        inter = int(backend.intermediate_size_per_partition)
        hidden = int(backend.hidden_size)
        self.w1 = backend.mega_fc1_weight.data  # (E, 2I, H/2) uint8, [gate16; up16] interleave
        self.w2 = backend.mega_fc2_weight.data  # (E, H, I/2) uint8
        sf1 = backend.mega_fc1_weight_sf.data  # (E, flat) uint8, 128x4 blocked per slot
        sf2 = backend.mega_fc2_weight_sf.data
        m1, k1 = _round(2 * inter, 128), _round(hidden // 16, 4)
        m2, k2 = _round(hidden, 128), _round(inter // 16, 4)
        if sf1.shape[1] != m1 * k1 or sf2.shape[1] != m2 * k2:
            raise RuntimeError(
                f"P6: MegaMoE SF planes {tuple(sf1.shape)} / {tuple(sf2.shape)} are not the padded blocked "
                f"[{m1} x {k1}] / [{m2} x {k2}] per slot"
            )
        if tuple(self.w1.shape) != (e, 2 * inter, hidden // 2) or tuple(self.w2.shape) != (
            e,
            hidden,
            inter // 2,
        ):
            raise RuntimeError(
                f"P6: MegaMoE weights {tuple(self.w1.shape)} / {tuple(self.w2.shape)} are not the natural "
                f"(slots, N, K/2) storage"
            )
        sf1 = sf1.view(torch.float8_e4m3fn).view(e * m1, k1)
        sf2 = sf2.view(torch.float8_e4m3fn).view(e * m2, k2)
        self.w1_sf = convert_sf_to_mma_layout(sf1, m=m1, k=k1 * 16, num_groups=e, sf_vec_size=16)
        self.w2_sf = convert_sf_to_mma_layout(sf2, m=m2, k=k2 * 16, num_groups=e, sf_vec_size=16)
        if self.w1_sf.data_ptr() != sf1.data_ptr() or self.w2_sf.data_ptr() != sf2.data_ptr():
            raise RuntimeError("P6: convert_sf_to_mma_layout no longer returns a view")
        s_gate = backend.fc31_alpha.data.float()
        # trtllm_exact: alpha [E, 2] = (scaleC, scaleGate); scaleC folds the FC2-input NVFP4 norm const.
        self.alpha2 = torch.stack(
            [backend.fc1_norm_const.data.float() * s_gate, s_gate], dim=1
        ).contiguous()
        self.alpha_fc2 = backend.fc2_alpha.data.float().contiguous()
        self.one = torch.ones(1, dtype=torch.float32, device=self.w1.device)
        self.num_local = e


def _round(n: int, a: int) -> int:
    return (n + a - 1) // a * a


class Transport:
    """Per-process P6 state over the EP group (collective construction, every EP rank alike)."""

    def __init__(
        self,
        process_group,
        ep_rank: int,
        ep_size: int,
        hidden: int,
        top_k: int,
        num_experts: int,
        tcap: int = 64,
    ):
        import torch.distributed as dist
        from flashinfer.comm.mnnvl import MnnvlMemory
        from flashinfer.fused_moe import QuantFormat
        from flashinfer.moe_ep import (
            BootstrapConfig,
            MoEEpCommParams,
            NVLinkOneSidedConfig,
            create_communication,
        )

        sha = lamport_header_sha256()
        if sha != LAMPORT_SHA256:
            logger.warning(
                f"P6: FlashInfer's Lamport header sha256 {sha} is not the validated {LAMPORT_SHA256}"
            )
        self.ep_rank, self.ep_size, self.hidden, self.top_k, self.num_experts = (
            ep_rank,
            ep_size,
            hidden,
            top_k,
            num_experts,
        )
        self.num_local = num_experts // ep_size
        dev = torch.device("cuda", torch.cuda.current_device())
        params = MoEEpCommParams(
            num_experts=num_experts,
            top_k=top_k,
            max_tokens_per_rank=tcap,
            hidden_size=hidden,
            dtype=torch.bfloat16,
            dispatch_format=QuantFormat.NVFP4,
        )
        bootstrap = BootstrapConfig(
            world_size=ep_size, rank=ep_rank, device=dev.index, process_group=process_group
        )
        config = NVLinkOneSidedConfig(lamport=True, cft=False, lamport_max_tokens=tcap)
        with torch.device("cpu"):
            comm = create_communication(bootstrap, params, backend=config)
        if not comm.lamport_max_tokens or comm._lamport_format != "NVFP4":
            raise RuntimeError(
                f"P6: FlashInfer's one-sided transport did not take the NVFP4 Lamport path "
                f"(max tokens {comm.lamport_max_tokens}, format {comm._lamport_format})"
            )
        self.comm = comm
        self.tcap = min(tcap, int(comm.lamport_max_tokens))
        self.invalid_id = int(params.invalid_expert_id)
        size = Buffers.nbytes(ep_size, self.tcap, hidden)
        mem = MnnvlMemory(comm._state["mnnvl_mem"].mapping, size)
        ws = mem.as_torch_strided_tensor(torch.uint8)
        self.buf = Buffers(ws, ep_size, ep_rank, self.tcap, hidden, top_k, mem=mem)
        self.buf.arm()
        torch.cuda.synchronize()
        dist.barrier(group=process_group)
        self.lay = fi_layout(comm, top_k, hidden)
        self.counters = torch.zeros(1024, dtype=torch.int32, device=dev)
        self.own_out = torch.empty((ep_size * self.tcap, hidden), dtype=torch.bfloat16, device=dev)
        self.side = torch.cuda.Stream(device=dev)
        self.pending: Optional[torch.cuda.Event] = None
        self.slots: dict = {}
        self.frecv = _module("frecv")
        self.moex = _module("moex_tail")
        self.combine = "finpush"
        self._finrows = None
        from .swapab import moe_swap_ab_kernel

        moe_swap_ab_kernel.GATE_FIRST = True
        if ep_rank == 0:
            logger.info(
                f"P6 MoE chain transport: EP{ep_size}, {self.num_local} local experts, Lamport up to "
                f"{self.tcap} tokens per rank, {_NUM_BUFFERS} landing buffers ({size / (1 << 20):.1f} MiB of MNNVL "
                f"per rank), route tile {ROUTE_TILE}, EW {EW_STAGES}:{EW_L2_KTILES}, close on "
                f"{'a side stream' if CLOSE_ON_SIDE else 'the main stream'}"
            )

    def slot(self, T: int) -> CuteSlot:
        got = self.slots.get(T)
        if got is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"P6: no routing slot for {T} tokens per rank before graph capture"
                )
            got = CuteSlot(
                self.ep_size * T,
                self.top_k,
                self.num_experts,
                self.num_local,
                ROUTE_TILE,
                self.counters.device,
            )
            self.slots[T] = got
        return got

    def prepare(self, max_t: int) -> None:
        """Every routing slot up to ``max_t`` tokens per rank, outside graph capture."""
        for t in range(1, min(max_t, self.tcap) + 1):
            self.slot(t)

    @property
    def finrows(self):
        if self._finrows is None:
            self._finrows = _module("finrows")
        return self._finrows

    def set_combine(self, combine: str) -> None:
        """The finalize + combine kernel of every later call: "finpush" (the vendored finPush) or "rows" (B, the
        base arithmetic)."""
        if combine not in COMBINES:
            raise ValueError(f"P6: unknown combine {combine!r} (one of {COMBINES})")
        if combine == "rows":
            self.finrows  # JIT-build now, outside any capture
        self.combine = combine

    def join(self) -> None:
        """The previous call's close must precede the next dispatch (and the end of the step)."""
        if self.pending is not None:
            torch.cuda.current_stream().wait_event(self.pending)
            self.pending = None

    # ------------------------------------------------------------------------------------- the chain
    def forward(
        self,
        weights: Weights,
        beta: int,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        ids: torch.Tensor,
        topk_w: torch.Tensor,
        T: int,
        out: Optional[torch.Tensor] = None,
        capture: Optional[dict] = None,
        fin_delay_cycles: int = 0,
    ) -> torch.Tensor:
        """This rank's ``n = ids.shape[0]`` tokens' routed MoE output [n, H] bf16 (``T`` = tokens per rank of the
        step, the same on every rank; n <= T).

        Lab and self-check only: ``capture`` receives copies of this call's GEMM2 rows and permute map (``gemm2``,
        ``e2p``); ``fin_delay_cycles`` spins the stream that long before the finalize + combine kernel (a late push and
        a late reader on this rank)."""
        from flashinfer.tllm_enums import ActivationType

        from .swapab.moe_swap_ab import launch_finalize_gemm, launch_gather_gemm

        n = int(ids.shape[0])
        if not 0 < T <= self.tcap or n > T:
            raise ValueError(f"P6: {n} tokens of a {T}-token step (cap {self.tcap})")
        ep, rank = self.ep_size, self.ep_rank
        m = ep * T
        lay, buf = self.lay, self.buf
        slot = self.slot(T)
        x_u8 = x_fp4.view(torch.uint8).reshape(n, self.hidden // 2)
        sf_u8 = x_sf.view(torch.uint8).reshape(n, self.hidden // 16)
        self.join()
        flags = 1 | (2 if LEAN_ROUTE else 0)
        self.frecv.frecv_dispatch(
            x_u8,
            sf_u8,
            ids,
            topk_w,
            self.comm.workspace,
            lay.ids_off,
            lay.ids_set,
            lay.weights_off,
            lay.state,
            lay.mask,
            lay.ttr,
            buf.ws,
            buf.pay_off[beta],
            buf.sc_off[beta],
            buf.recv_ids,
            buf.recv_w,
            buf.rearm,
            buf.scratch,
            *slot.kernel_args(),
            int(slot.tile),
            rank,
            T,
            self.num_experts,
            rank * self.num_local,
            self.num_local,
            self.invalid_id,
            lay.timeout,
            lay.pdl,
            flags,
            slot.rlist if LEAN_ROUTE else None,
        )
        x_view, sf_view, _ids_view, w_view = buf.views(beta, T)
        tile = slot.tile
        fc1_extra = {"dynamic_gather": True} if tile >= 64 else {}
        if EW_STAGES > 0 and lay.pdl:
            fc1_extra["early_weight_stages"] = EW_STAGES
            if EW_L2_KTILES > 0:
                fc1_extra["early_l2_prefetch_ktiles"] = EW_L2_KTILES
        inter, inter_sf = launch_gather_gemm(
            a=x_view,
            b=weights.w1,
            a_scale=sf_view,
            b_scale=weights.w1_sf,
            alpha=weights.alpha2,
            tile_idx_to_expert_idx=slot.tile2e,
            tile_idx_to_mn_limit=slot.lim,
            token_id_mapping=slot.p2e,
            num_non_exiting_tiles=slot.nne,
            global_scale=weights.one,
            topk=self.top_k,
            c_dtype="float4_e2m1fn",
            quantize_output=True,
            mma_tiler_mn=(128, tile),
            cluster_shape_mn=(1, 1),
            enable_pdl=lay.pdl,
            activation_type=ActivationType.Swiglu.value,
            gated=True,
            k_steps=4 if tile >= 64 else None,
            use_clc_scheduler=False,
            trtllm_exact=True,
            **fc1_extra,
        )
        gemm2 = launch_finalize_gemm(
            a=inter,
            b=weights.w2,
            a_scale=inter_sf,
            b_scale=weights.w2_sf,
            alpha=weights.alpha_fc2,
            tile_idx_to_expert_idx=slot.tile2e,
            num_non_exiting_tiles=slot.nne,
            tile_idx_to_mn_limit=slot.lim,
            permuted_idx_to_expanded_idx=slot.p2e,
            token_final_scales=w_view,
            a_dtype="float4_e2m1fn",
            b_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            out_dtype="bfloat16",
            mma_tiler_mn=(256, tile),
            cluster_shape_mn=(2, 1),
            enable_pdl=lay.pdl,
            use_fused_finalize=False,
            k_steps=None,
            use_clc_scheduler=False,
            mma_k64=True,
        )
        if out is None:
            out = torch.empty((n, self.hidden), dtype=torch.bfloat16, device=x_fp4.device)
        if capture is not None:
            capture["gemm2"] = gemm2.clone()
            capture["e2p"] = slot.e2p.clone()
        if fin_delay_cycles:
            torch.cuda._sleep(int(fin_delay_cycles))
        if self.combine == "rows":
            if ids.dtype != torch.int32 or topk_w.dtype != torch.float32:
                raise ValueError(
                    f"P6 combine rows: ids int32 and fp32 weights expected, got {ids.dtype} / {topk_w.dtype}"
                )
            self.finrows.p6_fin_rows(
                gemm2,
                slot.e2p,
                self.comm.workspace,
                lay.combine,
                lay.combine_rows,
                lay.mask,
                self.counters,
                ids,
                topk_w,
                out,
                rank,
                ep,
                T,
                self.num_experts,
                lay.timeout,
                3,
                lay.pdl,
            )
            self._close(beta, T)
            return out
        own = self.own_out[:m]
        self.moex.moex_fin_push(
            gemm2,
            w_view,
            slot.e2p,
            own,
            self.comm.workspace,
            lay.combine,
            lay.mask,
            self.counters,
            rank,
            ep,
            T,
            1,
            own,
            False,
            lay.pdl,
            out,
            n,
            True,
            lay.state,
            lay.ttr,
            lay.timeout,
            None,
            False,
        )
        self._close(beta, T)
        return out

    def _close(self, beta: int, T: int) -> None:
        lay, buf = self.lay, self.buf
        args = (
            self.comm.workspace,
            lay.ids_off,
            lay.ids_set,
            lay.state,
            buf.ws,
            buf.pay_off[beta],
            buf.sc_off[beta],
            buf.rearm,
            self.ep_rank,
            T,
            self.top_k,
            buf.pay_bytes,
            buf.sc_bytes,
            lay.pdl,
        )
        if not CLOSE_ON_SIDE:
            self.frecv.frecv_close(*args)
            return
        main = torch.cuda.current_stream()
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            self.frecv.frecv_close(*args)
            ev = torch.cuda.Event()
            ev.record(self.side)
        self.pending = ev
