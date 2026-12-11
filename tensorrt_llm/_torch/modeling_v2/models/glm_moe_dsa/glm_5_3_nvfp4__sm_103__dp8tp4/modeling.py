# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-NVFP4 decode on GB300 (SM103) as attention-DP groups: attention TP inside groups of ranks (``adp_groups``,
``TRTLLM_ADPTP_ATTN_TP=t``), MegaMoE CuTe DSL experts over every rank (EP32 for DP8xTP4).

The DEP16 / DEP32 MegaMoE target (every ship lever) plus the row-slice MoE layer: in a decode bucket each trunk MoE
layer runs

    attention (TP over the group, o_proj partial, no all-reduce)
      -> reduce-scatter of the partial + residual add + RMSNorm of this rank's rows   (one Lamport launch)
      -> MoE on this rank's ``w = ceil(R / t)`` rows (fused route+quant, one-round dispatch, MegaMoE)
      -> top-k reduce + shared-expert add + residual add + next RMSNorm on those rows (``topk_reduce_add_rmsnorm``)
      -> all-gather of the normalized rows to the group (one Lamport launch) -> the next attention

instead of the built-in group path's all-reduce, residual add + RMSNorm on every row, MoE, NCCL all-gather and a second
residual add + RMSNorm on every row. The residual stream between MoE layers is kept per slice. The arithmetic of
every step is the built-in path's (the all-reduce sums the group's partials in rank order in FP32 and rounds once;
the norms are FlashInfer's FusedAddRMSNormKernel's), see ``group_transitions``.

Every other forward (prefill chunks, mixed batches, a captured hidden state, a forward during CUDA-graph capture
before the group workspace exists) runs the built-in group path: the o_proj partial all-reduced over the group, then
``DeepseekV3DecoderLayer.forward_MoE`` (whose ``Deepseekv3MoE`` slices the rows and all-gathers them). The MTP layer
always runs the built-in group path.
"""

from __future__ import annotations

import os
import types
import weakref

import torch

from tensorrt_llm._torch import adp_groups
from tensorrt_llm._torch.distributed import AllReduceParams
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3DecoderLayer
from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3MTP as _DeepseekV3MTP
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.utils import EventType
from tensorrt_llm.logger import logger

from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.modeling import (
    ModelingV2Glm53Nvfp4Sm103Dep16MegaMoe,
    _megamoe_backend,
    _moe_tail_fusion_applies,
    _moe_with_deferred_topk_reduce,
    _next_norm_is_plain,
)

# Decode buckets of the MegaMoE target: at most this many rows per rank (the workspace's slice capacity).
_MAX_SLICE_ROWS = 256
# The two group levers of this target (module constants, as the MegaMoE target's; both on).
_ROW_SLICE_LAYER = True  # reduce-scatter + add-RMSNorm, MoE and fused tail on the slice, all-gather
_GROUP_LM_HEAD = True  # LM head vocabulary-parallel over the group
_GROUP_SPARSE_MLA_H16 = True  # decode sparse MLA on the CuTe DSL 16-head kernel (sparse_mla_h16.py)
_GROUP_INDEXER_SHARD = True  # indexer decode top-k per request on one group rank (indexer_shard.py)
_MTP_ROW_SLICE = True  # the MTP layer's transitions on the same row slices (draft steps)
# off: the decoder runner refuses vocab-sharded spec logits under attention DP
_GROUP_VOCAB_ARGMAX = False
# greedy draft tokens vocabulary-parallel over every rank (group_draft_head.py)
_GROUP_DRAFT_HEAD = True
# the MoE router GEMM of a decode slice on GLM-5.2 TEP4's CuTe DSL cell (router_cell.py)
_ROUTER_CELL = True
# fused A at 1-48 decode rows on GLM-5.2 TEP4's CuTe DSL cell (fused_a_cell.py)
_FUSED_A_CELL = True
# the MoE tail pushes its rows into the group all-gather's slot; the gather only polls (tail_push.py)
_TAIL_PUSH = True
# MTP5 verify sparse MLA over each half-sequence's union of selections (prebuilt union; sparse_mla_h16.py)
_GROUP_SPARSE_MLA_UNION = False
# off: q_b (1-48 rows), o_proj and fused A (1-16) on D32n's weight-streaming GEMM (attn_gemm.py) measured null in the
# engine (JHB 2375355, two ABAB pairs: -0.01 / -0.01 / +0.06 / -0.05 ms at B3 / 4 / 8 / 12); q_b runs after the
# layernorms' cross-stream join, so it has no PDL predecessor to stream under
_ATTN_STREAM_GEMM = False
# LT M in the group MTP forward (see _forward_mtp_group); off restores G4's r4 input path.
_LT_MTP_INPUT = True
# MX item 2 lever 1 (mla_qrope_group.py): on MTP5 verify calls the RoPE kernel (q_pe + KV half) runs ahead of w_uk,
# w_uk runs on stream_bmm with the q_nope FP8 rows from its epilogue, and the union sparse MLA right behind it takes
# its late PDL wait (sparse_mla_h16._LATE_WAIT). Bit for bit (checked on eager calls); off restores mx2's order.
_RQ2_GROUP = True
# Q-RQ2u (vprof/PROJ.md; off by default): also install RQ2 (w_uk on stream_bmm with the q_nope FP8 pack in its
# epilogue, the query RoPE on qrope_h16, the RoPE kernel's KV half forked onto the aux stream after the MLA-A norm) when
# the union sparse MLA is off, at up to _RQ2_UNION_OFF_ROWS verify rows (stream_bmm serves <= 48). Bit for bit (the
# eager byte-for-byte check of mla_qrope_group still gates every row count); the h16 kernel keeps its prologue wait.
_RQ2_UNION_OFF = False
# Q-P2 (vprof/PROJ.md; "a" by default): the decode query chain of the trunk MLA modules on one qchain launch
# (qchain_attn.py, kernels/qchain): "a" = cuBLAS q_b + one launch for w_uk + FP8 q pack + q RoPE (bitwise); "s" = the
# same with q_b on stream_gemm (split-K 4, not bitwise); "b" = q_b in the same
# launch too (split-K over _QCHAIN_CLUSTER CTAs, per-head readiness counters). The KV row runs on the aux stream.
_QCHAIN = "a"
_QCHAIN_CLUSTER = 4
# Largest verify row count qchain serves (Q-J2 measured it at 28: B <= 4 per group under MTP6).
_QCHAIN_ROWS = 28
# P2C (vprof/P2C.md; on by default): the reference pre-attention query chain on the trunk MLA modules (p2c_attn.py): q_b
# on FlashInfer's TGV GEMM at the _P2C_QB_TACTICS row counts ("rows:tactic,..."; bit-identical to cuBLAS: all 29 sm_103
# tactics in lab JHB 2824616, and the first eager call per row count is checked) and w_uk + FP8 q pack + q_pe RoPE on
# UkQpack with TRT-LLM's RoPE arithmetic (kernels/ukq; bitwise to the built-in: lab, and the first eager calls per row
# count are byte-checked) at the _P2C_UKQ_ROWS verify row counts ("lo-hi,..."); the KV half on the aux stream.
# "1" = both, "q" = TGV q_b only, "u" = UkQpack only. Installed after P2a (_QCHAIN), which keeps the rows P2C does not.
_P2C = "1"
_P2C_QB_TACTICS = "7:18,14:18,21:21,28:21,35:23,42:23,49:23,56:23"
_P2C_UKQ_ROWS = "7-56"
_RQ2_UNION_OFF_ROWS = 48
# Row width of the indexer's top-k rows through the group all-gather (2048 int32 as BF16 lane pairs).
_TOPK_GATHER_WIDTH = 4096
# Measurement only (the C140 reference profile, levers A and C's removal oracles; never on in a counted run). Trunk MoE
# layers only; every group rank takes the same branch, so the workspace's slot ring stays consistent. Outputs are wrong
# (finite), so read each arm's MoE classes as the routing control.
# "rs": the reduce-scatter is skipped; the owned rows get FlashInfer's add + RMSNorm on the first w rows of this rank's
#   own partial (the same per-row work, no exchange).
# "ag": the tail runs without its push and the all-gather is skipped; the next attention reads this rank's stale
#   o_proj partial buffer.
_XCHG_REMOVAL_ORACLE = ""
# Q4 / P4 (vprof/P4.md; qa_push.py): a trunk MoE layer whose next layer's attention runs the fused DSA projection
# without a full indexer (index-share layers) ends with the tail on its own rows (no push), and that attention's fused A
# runs on this rank's own rows with the group all-gather pushed from the GEMM epilogue; the MLA-A norm polls the slot.
# The gather launch and its PDL boundary go; the A projection's summation order changes (numerics gate). Off: today's
# tail push + gather + fused A on all group rows. Env override TRTLLM_D8_QA_PUSH=1|0 (read once at model build).
_QA_PUSH = True
# Group-row gate of the q_a push (inclusive). The base's fused A runs cuBLAS split-K partials at 17-32 rows and
# WsgCk at 33-96 (which already streams its weight under the gather wait); with the P4B v2 norm the C150 stack
# serves the push at 17-56 rows. Env override TRTLLM_D8_QA_PUSH_ROWS="lo,hi" (read once at model build).
_QA_PUSH_ROWS = (17, 56)
_qa_push_logged = set()
_xchg_oracle_logged = set()
# Measurement only (P3 removal oracle, vprof/P3ORACLE.md; never on in a counted run).
# _P3_RS_ORACLE: trunk MoE layers run the group reduce-scatter + add + RMSNorm launch in its no-exchange variant
#   (GroupRSAddRMSNormKernel(oracle_local=True)): same launch, grid, PDL wait on o_proj and per-row loads / stores /
#   norm, but no NVLink push and no peer poll. Outputs are wrong (finite).
# _P3_MOE_INPUT (routing control; both arms of a matched pair set it):
#   "dump": an eager run saves each (rank, layer, slice width) MoE input at that key's P3_MOE_DUMP_AFTER-th call
#     (default 60: past warmup, inside the real decode) to $P3_MOE_DIR/rank{r}_L{layer}_W{w}.pt; trunk layers and the
#     MTP layer.
#   "replay": the first eager call loads this rank's dumps; every later call (CUDA-graph capture included) feeds the
#     MoE (router, experts, shared expert) the dumped rows of its key instead of the norm's output, so two arms that
#     differ upstream run the same routing and MoE work. Keys without a dump keep the real input.
_P3_RS_ORACLE = False
_P3_MOE_INPUT = ""
# X (exchanges gap, vprof/EXCH.md; early3, the TGV o_proj and the resident RS on by default):
# _X_RESIDENT_RS: trunk MoE layers' o_proj writes into the workspace's sentinel buffer (``x_partial_buffer``, the
#   same cuBLAS GEMM via torch.mm(out=); checked bit for bit against the module's own forward on its first eager
#   call per row count) and the group RS + add + RMSNorm runs without its PDL wait on o_proj: it is launched as
#   o_proj's PDL dependent, clears its slot, then polls its row of the o_proj output (and puts the marker back).
#   Same arithmetic, same exchange: bitwise by construction.
# _X_STAMPS: the RS kernel writes %globaltimer stamps per CTA into per-width rings (X_STAMP_WIDTHS, default
#   6,9,14); ranks 0-3 dump them to $X_STAMP_DIR when $X_STAMP_DIR/flag appears (measurement only).
_X_RESIDENT_RS = True
_X_STAMPS = False
# _X_EARLY_RS: the RS reads its slot signal, arrives / advances the slot, clears the previous slot and loads the owned
#   rows' residual before its PDL wait (resident: before the data poll). Bitwise (GroupRSAddRMSNormKernel(early)).
_X_EARLY_RS = False
# _X_EARLY_RS2 (X2a): early with a shorter pre-wait chain (GroupRSAddRMSNormKernel(early2)): residual load first, the
#   slot counts loaded next to the signal, the arrival atomic's result read at the kernel's end. Bitwise; implies early.
_X_EARLY_RS2 = False
# _X_EARLY_RS3 (X2a, replaces early2): early with its pre-wait bookkeeping (arrival atomic, slot advance, previous-slot
#   clear) on one extra warp per CTA, same memory operations and orders (GroupRSAddRMSNormEarly3Kernel). Bitwise.
_X_EARLY_RS3 = True
# _X_OPROJ_TGV (X2b stage 1): trunk MoE layers' o_proj on FlashInfer's TGV GEMM (tgv_gemm_cute_ext.run_tgv_cute_ext,
#   PDL) at the decode row counts (requests x 7) where it beat cuBLAS with L2-cold weights in lab JHB 2819738 (us per
#   GEMM, 4 ranks: 21 rows t21 -0.42, 28 t21 -0.76, 35 t23 -2.13, 42 t23 -2.11, 49 t23 -0.72, 56 t23 -0.70); every
#   other row count keeps the module's cuBLAS GEMM. Bit-identical to cuBLAS there (one full-K FP32 chain on the same
#   MMAs: lab, and the first eager call per row count is checked against the module's own forward, raising if not).
_X_OPROJ_TGV = True
_X_OPROJ_TGV_TACTICS = {21: 21, 28: 21, 35: 23, 42: 23, 49: 23, 56: 23}
# _X_SELFCHECK (measurement only): on eager forwards (no capture), each trunk layer copies its RS inputs, runs the
#   configured RS on the real tensors in its normal place, synchronizes, then runs the stock RS on the copies and
#   compares outputs and residual bit for bit (both launches advance the slot ring identically on every group rank).
#   The stock RS must not run first: an early / resident RS launched as the PDL dependent of a stock RS (which
#   triggers its dependents right after its wait, while it still polls its slot) clears that slot under it and the
#   group hangs (JHB 2815981). Prints one line per (rows, result) seen.
_X_SELFCHECK = False
_X_OPROJ_MAX_ROWS = 64
_x_state = {"checked": set(), "logged": False, "tgv_checked": set()}


def _x_stamp_widths():
    return tuple(int(w) for w in os.environ.get("X_STAMP_WIDTHS", "6,9,14").split(",") if w)


def _x_start_stamp_dumper(ws) -> None:
    import threading
    import time

    rank = _p3_rank()
    directory = os.environ.get("X_STAMP_DIR", "")
    if not directory or rank > 3:
        return
    device = torch.cuda.current_device()
    rings = {w: ws.x_stamp_ring(w) for w in _x_stamp_widths()}

    def run():
        flag = os.path.join(directory, "flag")
        # No CUDA call from this thread until the driver script raises the flag (after every generate).
        while not os.path.exists(flag):
            time.sleep(2.0)
        torch.cuda.set_device(device)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            for w, ring in rings.items():
                host = ring.to("cpu", non_blocking=False)
                torch.save(host, os.path.join(directory, f"rank{rank}_w{w}.pt"))
        print(f"[X STAMPS] rank {rank}: dumped {sorted(rings)} to {directory}", flush=True)

    threading.Thread(target=run, name="x-stamp-dump", daemon=True).start()


def _x_install_oproj_tgv(layer) -> bool:
    """Route a trunk MoE layer's o_proj to FlashInfer's TGV GEMM at ``_X_OPROJ_TGV_TACTICS`` row counts."""
    o_proj = getattr(layer.self_attn, "o_proj", None)
    if o_proj is None:
        return False
    orig = o_proj.forward

    def forward(input, *args, **kwargs):
        weight = getattr(o_proj, "weight", None)
        if (
            not isinstance(input, torch.Tensor)
            or weight is None
            or weight.dtype != torch.bfloat16
            or getattr(o_proj, "bias", None) is not None
            or input.dtype != torch.bfloat16
            or args
            or getattr(kwargs.get("all_reduce_params"), "enable_allreduce", False)
            and getattr(o_proj, "reduce_output", False)
        ):
            return orig(input, *args, **kwargs)
        x = input.reshape(-1, input.shape[-1])
        rows = int(x.shape[0])
        tactic = _X_OPROJ_TGV_TACTICS.get(rows)
        if tactic is None or not x.is_contiguous():
            return orig(input, *args, **kwargs)
        from flashinfer.gemm.kernels import tgv_gemm_cute_ext as _tgv

        capturing = torch.cuda.is_current_stream_capturing()
        if rows not in _x_state["tgv_checked"] and capturing:
            # Never compile inside a capture: the first call per row count must be an eager one.
            if rows not in _x_state.setdefault("tgv_capture_fallback", set()):
                _x_state["tgv_capture_fallback"].add(rows)
                print(
                    f"[X OPROJ TGV] rank {_p3_rank()}: {rows} rows first seen inside a capture: that graph "
                    f"keeps the module's GEMM",
                    flush=True,
                )
            return orig(input, *args, **kwargs)
        out = torch.empty((rows, weight.shape[0]), dtype=torch.bfloat16, device=x.device)
        _tgv.run_tgv_cute_ext(x, weight.t(), None, out, True, int(tactic))
        if rows not in _x_state["tgv_checked"]:
            ref = orig(input, *args, **kwargs).reshape(rows, -1)
            if not torch.equal(ref, out):
                raise RuntimeError(
                    f"X o_proj TGV t{tactic} differs from the module's GEMM at {rows} rows"
                )
            _x_state["tgv_checked"].add(rows)
            print(
                f"[X OPROJ TGV] rank {_p3_rank()}: t{tactic} bit-identical to the module's GEMM at {rows} rows",
                flush=True,
            )
        return out.view(*input.shape[:-1], out.shape[-1])

    o_proj.forward = forward
    return True


def _x_install_oproj(layer, target_ref) -> bool:
    """Route a trunk MoE layer's o_proj into the workspace's sentinel buffer (``_X_RESIDENT_RS``)."""
    o_proj = getattr(layer.self_attn, "o_proj", None)
    if o_proj is None:
        return False
    orig = o_proj.forward

    def forward(input, *args, **kwargs):
        target = target_ref()
        ws = target._g4_ws if target is not None else None
        weight = getattr(o_proj, "weight", None)
        if (
            ws is None
            or not isinstance(input, torch.Tensor)
            or weight is None
            or weight.dtype != torch.bfloat16
            or getattr(o_proj, "bias", None) is not None
            or input.dtype != torch.bfloat16
            or args
            or getattr(kwargs.get("all_reduce_params"), "enable_allreduce", False)
            and getattr(o_proj, "reduce_output", False)
        ):
            return orig(input, *args, **kwargs)
        x = input.reshape(-1, input.shape[-1])
        rows = int(x.shape[0])
        if rows == 0 or rows > _X_OPROJ_MAX_ROWS or not x.is_contiguous():
            return orig(input, *args, **kwargs)
        out = ws.x_partial_buffer()[:rows]
        capturing = torch.cuda.is_current_stream_capturing()
        # X2c: TGV (stage 1's row table) into the sentinel buffer; it triggers its dependents at its start, so the
        # resident RS polls the tiles as they land. Never compiled inside a capture (cuBLAS until a checked eager call).
        tactic = _X_OPROJ_TGV_TACTICS.get(rows) if _X_OPROJ_TGV else None
        if tactic is not None and capturing and rows not in _x_state["checked"]:
            tactic = None
        if tactic is not None:
            from flashinfer.gemm.kernels import tgv_gemm_cute_ext as _tgv

            _tgv.run_tgv_cute_ext(x, weight.t(), None, out, True, int(tactic))
        else:
            torch.mm(x, weight.t(), out=out)
        if rows not in _x_state["checked"] and not capturing:
            ref = orig(input, *args, **kwargs).reshape(rows, -1)
            if not torch.equal(ref, out):
                raise RuntimeError(
                    f"X resident RS: the o_proj into the sentinel buffer (TGV tactic {tactic}) differs from the "
                    f"module's at {rows} rows"
                )
            _x_state["checked"].add(rows)
            print(
                f"[X RESIDENT] rank {_p3_rank()}: o_proj out-buffer ({'TGV t%d' % tactic if tactic else 'torch.mm'}) "
                f"bit-identical at {rows} rows",
                flush=True,
            )
        return out.view(*input.shape[:-1], out.shape[-1])

    o_proj.forward = forward
    return True


# M2-T2 P6 (vprof/MOE2.md; on by default): the trunk MoE layers' decode steps (<= _P6_TCAP rows per rank) run the P6 MoE
# chain (p6/chain.py): fused route + quant, frecv's one-kernel EP32 dispatch over FlashInfer's one-sided Lamport
# transport (rows land in FC1's operand), the vendored swap-AB FC1 / FC2 on MegaMoE's own NVFP4 weights, finPush
# (finalize + combine + reduce) and the round close on a side stream; the BF16 shared expert on the aux stream on the
# capped split-K GEMMs (_P6_SHARED_CAP); then the fused tail at top-k 1 (shared add + residual + RMSNorm + the group
# all-gather push). Not bitwise to MegaMoE (FC1 / FC2 accumulation order, the finalize's per-source rounding).
_P6_MOE = True
_P6_TCAP = 64
_P6_SHARED_CAP = {(4096, 6144): (128, 1), (6144, 2048): (128, 1)}
# P6's finalize + combine kernel (p6/chain.py Transport.combine): "finpush" = finPush (each source rank's partial
# rounded to BF16 before the cross-rank sum: one rounding more than the base); "rows" = combine B (p6/csrc/finrows.cu:
# unweighted FC2 rows per (token, k) to the token's rank, reduced there with the base tail's arithmetic; the base's
# rounding points, bit for bit on the same FC2 rows).
_P6_COMBINE = "rows"
# Measurement only: at P6's arming, every EP rank runs the chain on random inputs through this engine's transport,
# router and expert weights and checks the configured combine against the base tail's arithmetic on copies of the same
# FC2 rows (p6/selfcheck.py; prints "[P6] selfcheck ..." on rank 0). Never on in a timed arm.
_P6_SELFCHECK = False

# P4B (vprof/P4B.md; v2 by default): the q_a push's polling MLA-A norm variant. "v1" = today's MlaANormPollKernel;
# "v2" = qa_push.MlaANormPollV2Kernel: the slot signal / arrival / previous-slot clear on a third warp before any data,
# peer rows polled with every vector load in flight and without a PDL wait (own rows keep it). Same outputs bit for bit
# (the norm arithmetic and lane geometry are v1's). Read at each P4 front call; TLLM_D8_SWITCHES="_P4B_NORM=v1" restores
# v1.
_P4B_NORM = "v2"
# P4B stamps (measurement only; never on in a counted run): the P4 norm writes %globaltimer phase records per CTA into
# per-row-count rings (P4B_STAMP_ROWS, default 21,28,35,42,56; v1 runs its stamped copy MlaANormPollStampKernel);
# ranks 0-3 dump them to $P4B_STAMP_DIR when $P4B_STAMP_DIR/flag appears (the driver raises it after the ladder).
_P4B_STAMPS = False


from .d8_switches import apply as _d8_apply_switches  # noqa: E402

_d8_apply_switches(globals(), __name__)

# I-L1 (dep16_megamoe dsa_decode._IDX_AUX): the indexer's Q / K work on its own stream beside the query chain, on by
# default for this target only (the DEP16 / DEP32 target keeps the serial order); TLLM_D8_SWITCHES can turn it off.
from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import dsa_decode as _dsa_decode  # noqa: E402

_dsa_decode._IDX_AUX = True
_d8_apply_switches(vars(_dsa_decode), _dsa_decode.__name__)
_p3_state = {"calls": {}, "frozen": None, "hits": set(), "misses": set(), "logged": False}


def _p3_rank() -> int:
    return int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))


def _p3_moe_input(layer_idx, normed: torch.Tensor) -> torch.Tensor:
    """The P3 oracle's routing control (``_P3_MOE_INPUT``): the MoE input for this call."""
    if not _P3_MOE_INPUT:
        return normed
    directory = os.environ.get("P3_MOE_DIR", "")
    if not directory:
        raise RuntimeError("_P3_MOE_INPUT is set but P3_MOE_DIR is not")
    rank = _p3_rank()
    key = (int(layer_idx), int(normed.shape[0]))
    if _P3_MOE_INPUT == "dump":
        if torch.cuda.is_current_stream_capturing():
            return normed
        calls = _p3_state["calls"].get(key, 0) + 1
        _p3_state["calls"][key] = calls
        if calls == int(os.environ.get("P3_MOE_DUMP_AFTER", "60")):
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"rank{rank}_L{key[0]}_W{key[1]}.pt")
            torch.save(normed.detach().contiguous().cpu(), path + ".tmp")
            os.replace(path + ".tmp", path)
            if not _p3_state["logged"]:
                _p3_state["logged"] = True
                logger.warning(
                    f"P3 ORACLE routing control: dumping MoE inputs to {directory} (first {path})"
                )
        return normed
    if _P3_MOE_INPUT != "replay":
        raise RuntimeError(f"unknown _P3_MOE_INPUT {_P3_MOE_INPUT!r}")
    if _p3_state["frozen"] is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("P3 oracle replay: first call inside a CUDA-graph capture")
        import glob
        import re

        frozen = {}
        for path in glob.glob(os.path.join(directory, f"rank{rank}_L*_W*.pt")):
            m = re.search(r"_L(\d+)_W(\d+)\.pt$", path)
            frozen[(int(m.group(1)), int(m.group(2)))] = (
                torch.load(path, map_location="cpu").to(normed.device, normed.dtype).contiguous()
            )
        _p3_state["frozen"] = frozen
        print(
            f"[P3 ORACLE] rank {rank}: replaying {len(frozen)} MoE-input dumps from {directory}",
            flush=True,
        )
    frozen = _p3_state["frozen"].get(key)
    if frozen is None or tuple(frozen.shape) != tuple(normed.shape):
        if key not in _p3_state["misses"]:
            _p3_state["misses"].add(key)
            if key[1] <= _MAX_SLICE_ROWS:
                print(
                    f"[P3 ORACLE] rank {rank}: no dump for layer {key[0]} width {key[1]}; real input",
                    flush=True,
                )
        return normed
    if key not in _p3_state["hits"]:
        _p3_state["hits"].add(key)
        if len(_p3_state["hits"]) == 1:
            print(
                f"[P3 ORACLE] rank {rank}: first replayed key layer {key[0]} width {key[1]}",
                flush=True,
            )
    return frozen


# Measurement only (P2 removal oracle, vprof/P2ORACLE.md; never on in a counted run). The pre-attention query chain of
# every trunk (non-MTP) MLA module's pure-generation call, from the MLA-A norm's output to the sparse MLA launch:
# q_b GEMM -> w_uk head BMM -> the RoPE kernel (q_pe RoPE + FP8, q_nope FP8 pack, k_pe RoPE + the FP8 latent row into
# the paged KV cache, bmm scales, offsets). Outputs are wrong (finite: a stale query of real values).
# "q": q_b, w_uk, the q pack and the q RoPE cost zero. q_b returns a persistent BF16 buffer, the attention reads a
#   persistent FP8 query buffer (both written once, from the first eager generation call's real chain, rows tiled),
#   and the RoPE kernel runs its KV half only (``q_rope_applied``: k_pe RoPE + the cache row, scales, offsets), so the
#   KV write, the sparse MLA (top-k 2048 per row: same work for any query), w_uv and o_proj keep their work.
# "q2": as "q", and the KV half launch goes too (bmm scales / offsets from persistent copies of the first call's):
#   the KV write folded away, an upper bound on folding it into the norm. The cache row of the step is not written.
# Applies at <= _P2_MAX_ROWS rows; anything else (prefill, mixed, the MTP layer, a call before the first fill) runs
# the built-in chain.
_P2_CHAIN_ORACLE = ""
_P2_MAX_ROWS = 64
_p2_state = {"in_front": False, "q": {}, "attn": {}, "stats": {}, "logged": set()}


def _p2_report():
    print(
        f"[P2 ORACLE] rank {_p3_rank()}: mode {_P2_CHAIN_ORACLE!r} counts {_p2_state['stats']}",
        flush=True,
    )


def _p2_count(kind):
    s = _p2_state["stats"]
    s[kind] = s.get(kind, 0) + 1
    if kind not in _p2_state["logged"]:
        _p2_state["logged"].add(kind)
        print(
            f"[P2 ORACLE] rank {_p3_rank()}: mode {_P2_CHAIN_ORACLE!r} first '{kind}'", flush=True
        )


def _p2_tile(src: torch.Tensor, rows: int) -> torch.Tensor:
    idx = torch.arange(_P2_MAX_ROWS, device=src.device) % rows
    return src[:rows].index_select(0, idx).contiguous()


def _p2_qb_forward(linear):
    """q_b's forward under the P2 oracle: the persistent query rows inside the fused projection front of a trunk
    module's generation call; the real GEMM (the module's class forward) elsewhere, and once to fill the buffer."""
    ref = weakref.ref(linear)

    def forward(qr, *args, **kwargs):
        mod = ref()
        rows = qr.shape[0] if isinstance(qr, torch.Tensor) else -1
        if not _p2_state["in_front"] or not (0 < rows <= _P2_MAX_ROWS):
            return type(mod).forward(mod, qr, *args, **kwargs)
        buf = _p2_state["q"].get(qr.device)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                _p2_count("qb_capture_unfilled")
                return type(mod).forward(mod, qr, *args, **kwargs)
            out = type(mod).forward(mod, qr, *args, **kwargs)
            _p2_state["q"][qr.device] = _p2_tile(out, rows)
            _p2_count("qb_fill")
            return out
        _p2_count("qb_skipped")
        return buf[:rows]

    return forward


def _p2_install_front():
    """Mark the fused DSA projection front (``dsa_decode._proj_front``: fused_a -> MLA-A norm -> q_b [-> wq_b]) of the
    P2 modules, so their q_b stub knows it runs inside a pure-generation call."""
    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import dsa_decode as _dsa

    if getattr(_dsa._proj_front, "_p2", False):
        return
    builtin = _dsa._proj_front

    def front(mla, hidden_states, indexer, attn_metadata):
        if not mla.__dict__.get("_p2_on", False):
            return builtin(mla, hidden_states, indexer, attn_metadata)
        _p2_state["in_front"] = True
        try:
            return builtin(mla, hidden_states, indexer, attn_metadata)
        finally:
            _p2_state["in_front"] = False

    front._p2 = True
    _dsa._proj_front = front


def _p2_forward_absorption_generation(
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
    """``MLA.forward_absorption_generation`` (FP8 KV, BF16 w_uk / w_uv, no Helix) under the P2 oracle."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.mla import MLA

    rows = q.shape[0]
    heads, width = self.num_heads_tp, self.kv_lora_rank + self.qk_rope_head_dim
    if (
        latent_cache is None
        or attn_metadata.num_contexts != 0
        or not (0 < rows <= _P2_MAX_ROWS)
        or self._helix_v_up_before_exchange
        or getattr(attn_metadata, "has_mixed_precision_high_rows", False)
        or getattr(attn_metadata, "is_ragged_verify", False)
        or self.k_b_proj_trans.dtype != torch.bfloat16
        or self.v_b_proj.dtype != torch.bfloat16
        or not getattr(self.mqa, "has_fp8_kv_cache", False)
        or self.apply_rotary_emb
    ):
        _p2_count("builtin")
        return MLA.forward_absorption_generation(
            self, q, compressed_kv, k_pe, attn_metadata, output, position_ids=position_ids,
            latent_cache=latent_cache, **kwargs,
        )  # fmt: skip
    dev = q.device
    cu_rows = attn_metadata.num_seqs + 1
    q_nope, q_pe = q.view([-1, heads, self.qk_head_dim]).split(
        [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )
    pers = _p2_state["attn"].get(dev)
    if pers is None:
        if torch.cuda.is_current_stream_capturing():
            _p2_count("attn_capture_unfilled")
            return MLA.forward_absorption_generation(
                self, q, compressed_kv, k_pe, attn_metadata, output, position_ids=position_ids,
                latent_cache=latent_cache, **kwargs,
            )  # fmt: skip
        # The real chain once (the built-in's sequence); its query bytes and scales are kept.
        cu_q = torch.empty(cu_rows, dtype=torch.int32, device=dev)
        cu_kv = torch.empty(cu_rows, dtype=torch.int32, device=dev)
        counter = torch.empty(1, dtype=torch.uint32, device=dev)
        bmm1 = torch.empty(2, dtype=torch.float32, device=dev)
        bmm2 = torch.empty(1, dtype=torch.float32, device=dev)
        quant_q = torch.empty(rows, heads, width, dtype=torch.uint8, device=dev)
        fused_q = torch.empty(rows, heads, width, dtype=q.dtype, device=dev)
        self._bmm_bf16_out(
            q_nope.transpose(0, 1), self.k_b_proj_trans, self.k_b_proj_trans.transpose(1, 2),
            fused_q[..., : self.kv_lora_rank].transpose(0, 1), self._locality_domain_k_b_proj_trans_shards,
        )  # fmt: skip
        self.mqa.mla_rope_generation(
            fused_q, q_pe, latent_cache, attn_metadata, cu_q, cu_kv, counter, bmm1, bmm2, quant_q
        )
        pers = _p2_state["attn"][dev] = {
            "quant_q": _p2_tile(quant_q, rows),
            "fused_q": _p2_tile(fused_q, rows),
            "cu_q": torch.zeros(_P2_MAX_ROWS + 1, dtype=torch.int32, device=dev),
            "cu_kv": torch.zeros(_P2_MAX_ROWS + 1, dtype=torch.int32, device=dev),
            "counter": torch.zeros(1, dtype=torch.uint32, device=dev),
            "bmm1": bmm1.clone(),
            "bmm2": bmm2.clone(),
        }
        _p2_count("attn_fill")
    else:
        quant_q = pers["quant_q"][:rows]
        fused_q = pers["fused_q"][:rows]
        if _P2_CHAIN_ORACLE == "q2":
            cu_q, cu_kv = pers["cu_q"][:cu_rows], pers["cu_kv"][:cu_rows]
            counter, bmm1, bmm2 = pers["counter"], pers["bmm1"], pers["bmm2"]
            _p2_count("attn_q2_no_rope_kernel")
        else:
            cu_q = torch.empty(cu_rows, dtype=torch.int32, device=dev)
            cu_kv = torch.empty(cu_rows, dtype=torch.int32, device=dev)
            counter = torch.empty(1, dtype=torch.uint32, device=dev)
            bmm1 = torch.empty(2, dtype=torch.float32, device=dev)
            bmm2 = torch.empty(1, dtype=torch.float32, device=dev)
            kv_q = torch.empty(rows, heads, width, dtype=torch.uint8, device=dev)
            kv_fused = torch.empty(rows, heads, width, dtype=q.dtype, device=dev)
            # KV half only: the Q blocks are not launched (q_pe never read), the query buffers are not written.
            self.mqa.mla_rope_generation(
                kv_fused, kv_fused[..., self.kv_lora_rank :], latent_cache, attn_metadata, cu_q, cu_kv, counter,
                bmm1, bmm2, kv_q, q_rope_applied=True,
            )  # fmt: skip
            _p2_count("attn_q_kv_half")
    attn_out_latent = self._attn_forward_gen(
        self.mqa, fused_q.reshape(rows, heads * width), None, None, position_ids, attn_metadata,
        attention_input_type=AttentionInputType.generation_only, out_scale=self.out_scale,
        latent_cache=latent_cache, q_pe=q_pe, cu_q_seqlens=cu_q, cu_kv_seqlens=cu_kv,
        fmha_scheduler_counter=counter, mla_bmm1_scale=bmm1, mla_bmm2_scale=bmm2, quant_q_buffer=quant_q,
        helix_v_up=False, **kwargs,
    )  # fmt: skip
    attn_out_latent = attn_out_latent.view([-1, self.num_heads_tp_cp, self.kv_lora_rank])
    attn_output = output.view([rows, self.num_heads_tp_cp, self.v_head_dim])
    self._bmm_bf16_out(
        attn_out_latent.transpose(0, 1), self.v_b_proj, self.v_b_proj.transpose(1, 2), attn_output.transpose(0, 1),
        self._locality_domain_v_b_proj_shards,
    )  # fmt: skip
    return output


def _p2_install(model) -> int:
    """Route every trunk (non-MTP) MLA module of the group's 16 heads through the P2 oracle; returns how many."""
    from tensorrt_llm._torch.attention.mla import MLA

    if _P2_CHAIN_ORACLE not in ("q", "q2"):
        raise RuntimeError(f"unknown _P2_CHAIN_ORACLE {_P2_CHAIN_ORACLE!r}")
    trunk = model.config.num_hidden_layers
    count = 0
    for module in model.modules():
        if (
            isinstance(module, MLA)
            and getattr(module, "num_heads_tp", None) == 16
            and int(module.layer_idx) < trunk
            and "forward_absorption_generation" not in module.__dict__
        ):
            module._p2_on = True
            module.forward_absorption_generation = types.MethodType(
                _p2_forward_absorption_generation, module
            )
            module.q_b_proj.forward = _p2_qb_forward(module.q_b_proj)
            count += 1
    if count:
        _p2_install_front()
        import atexit

        atexit.register(_p2_report)
    print(
        f"[P2 ORACLE] rank {_p3_rank()}: mode {_P2_CHAIN_ORACLE!r} on {count} trunk MLA modules",
        flush=True,
    )
    return count


def _log_xchg_oracle(kind, layer_idx, rows, width):
    if kind not in _xchg_oracle_logged:
        _xchg_oracle_logged.add(kind)
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DP8xTP4: EXCHANGE REMOVAL ORACLE '{kind}' (measurement only) at layer "
            f"{layer_idx}: {rows} group rows, {width} per rank"
        )


_sp_logged = False


def _group_allgather(target, tensor: torch.Tensor, rows: int) -> torch.Tensor:
    """Every row of the group from each rank's ``w``-row slice (the rare per-layer fallback)."""
    from tensorrt_llm._torch.adp_group_rows import group_mapping
    from tensorrt_llm._torch.distributed import allgather

    gathered = allgather(
        tensor.contiguous(), group_mapping(target.g4_mapping, target.g4_group_tp), dim=0
    )
    return gathered[:rows]


def _forward_moe_group(self, hidden_states, attn_metadata, residual, spec_metadata=None):
    """``forward_MoE`` of a trunk MoE layer under attention-DP groups; ``hidden_states`` is the o_proj partial."""
    target = self._g4_target()
    t = target.g4_group_tp
    rank_in_group = target.g4_rank_in_group
    rows = int(hidden_states.shape[0])
    start, stop, width = adp_groups.row_slice(rows, t, rank_in_group)
    all_rank_num_tokens = attn_metadata.all_rank_num_tokens
    counts = (
        adp_groups.sliced_rank_tokens(all_rank_num_tokens, t)
        if all_rank_num_tokens is not None
        else None
    )
    residual_sliced = residual.shape[0] == width and rows != width
    proxy = residual if residual_sliced else residual[:width]
    workspace = target.g4_workspace()
    use_sp = (
        workspace is not None
        and width > 0
        and width <= _MAX_SLICE_ROWS
        and isinstance(hidden_states, torch.Tensor)
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and _moe_tail_fusion_applies(self, proxy, proxy, counts, spec_metadata)
    )
    if not use_sp:
        if (
            _X_RESIDENT_RS
            and workspace is not None
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.data_ptr() == workspace.x_partial_buffer().data_ptr()
        ):
            # The fallback does not consume the sentinel buffer: take a copy and put the marker back.
            copy = hidden_states.clone()
            hidden_states.view(torch.int16).fill_(-1)
            hidden_states = copy
        if residual_sliced:
            residual = _group_allgather(target, residual, rows)
        hidden_states = self.self_attn.o_proj.all_reduce(hidden_states)
        return DeepseekV3DecoderLayer.forward_MoE(
            self, hidden_states, attn_metadata, residual, spec_metadata
        )

    if not residual_sliced:
        # The first MoE layer after the dense layers: keep this rank's rows of the full residual.
        sliced = residual.new_zeros((width, residual.shape[1]))
        if stop > start:
            sliced[: stop - start].copy_(residual[start:stop])
        residual = sliced
    elif not residual.is_contiguous():
        residual = residual.contiguous()

    x_resident = (
        _X_RESIDENT_RS
        and workspace is not None
        and isinstance(hidden_states, torch.Tensor)
        and hidden_states.data_ptr() == workspace.x_partial_buffer().data_ptr()
    )
    norm = self.post_attention_layernorm
    if "rs" in _XCHG_REMOVAL_ORACLE:
        _log_xchg_oracle("rs", self.layer_idx, rows, width)
        normed, residual = norm(hidden_states[:width], residual)
    else:
        if _P3_RS_ORACLE:
            _log_xchg_oracle("p3-rs-local", self.layer_idx, rows, width)
        copies = None
        if _X_SELFCHECK and not torch.cuda.is_current_stream_capturing():
            copies = (hidden_states.clone(), residual.clone())
        normed = workspace.reduce_scatter_add_rmsnorm(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            oracle_local=_P3_RS_ORACLE,
            resident=x_resident,
            stamps=_X_STAMPS,
            early=_X_EARLY_RS,
            early2=_X_EARLY_RS2,
            early3=_X_EARLY_RS3,
        )
        if copies is not None:
            torch.cuda.synchronize()
            residual_ref = copies[1]
            normed_ref = workspace.reduce_scatter_add_rmsnorm(
                copies[0], residual_ref, norm.weight, norm.variance_epsilon
            )
            torch.cuda.synchronize()
            ok = bool(torch.equal(normed_ref, normed) and torch.equal(residual_ref, residual))
            key = (rows, ok)
            seen = _x_state.setdefault("selfcheck", {})
            seen[key] = seen.get(key, 0) + 1
            if seen[key] == 1 or (not ok and seen[key] <= 5):
                print(
                    f"[X SELFCHECK] rank {_p3_rank()}: layer {self.layer_idx} rows {rows} width {width} "
                    f"early={_X_EARLY_RS} early2={_X_EARLY_RS2} early3={_X_EARLY_RS3} resident={x_resident} "
                    f"bit-identical={ok} "
                    f"(#{seen[key]})",
                    flush=True,
                )
        if _X_RESIDENT_RS and not x_resident and not _x_state["logged"]:
            # The first trunk layer's first eager forward runs before the workspace exists.
            _x_state["logged"] = True
            print(
                f"[X RESIDENT] rank {_p3_rank()}: layer {self.layer_idx} ran the waiting RS (no workspace "
                f"buffer yet)",
                flush=True,
            )
    normed = _p3_moe_input(self.layer_idx, normed)
    if _P6_MOE and _TAIL_PUSH and counts is not None:
        p6_out = _p6_moe(self, target, normed, counts)
        if p6_out is not None:
            from .tail_push import tail_push_allgather

            routed, shared_output, st = p6_out
            if not shared_output.is_contiguous():
                shared_output = shared_output.contiguous()
            next_norm = self.next_layer_layernorm
            # R2 c150stack (vprof/moe2/track2/TRACK2.md 4c): P4's q_a push hook before P6's push tail, on P6's routed
            # rows. The non-push tail takes int32 ids and top-k 1, the same compile path as P6's push tail.
            nxt = _p4_next_attention(self, attn_metadata, workspace, width, rows)
            if nxt is not None:
                from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.topk_reduce_add_rmsnorm import (
                    topk_reduce_add_rmsnorm,
                )

                topk_reduce_add_rmsnorm(
                    routed.view(width, 1, routed.shape[1]),
                    st.tail_idx[:width],
                    st.tail_w[:width],
                    1,
                    shared_output,
                    residual,
                    next_norm.weight,
                    next_norm.variance_epsilon,
                    enable_pdl=get_env_enable_pdl(),
                )
                nxt._p4_pending = (shared_output, width, rows)
                if self.layer_idx not in _qa_push_logged:
                    _qa_push_logged.add(self.layer_idx)
                    if len(_qa_push_logged) == 1:
                        print(
                            f"[Q4-P4] rank {target.g4_mapping.rank}: q_a push engaged at layer {self.layer_idx} -> "
                            f"{nxt.layer_idx}: {rows} group rows, {width} own rows (P6 routed rows)",
                            flush=True,
                        )
                return hidden_states[:rows], residual
            gathered = tail_push_allgather(
                workspace,
                routed.view(width, 1, routed.shape[1]),
                st.tail_idx[:width],
                st.tail_w[:width],
                1,
                shared_output,
                residual,
                next_norm.weight,
                next_norm.variance_epsilon,
            )
            return gathered[:rows], residual
    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import modeling as _dep16_modeling

    _dep16_modeling._shared_dup_armed = True
    try:
        out = _moe_with_deferred_topk_reduce(self.mlp, normed, counts)
    finally:
        _dep16_modeling._shared_dup_armed = False
    next_norm = self.next_layer_layernorm
    if isinstance(out, torch.Tensor):
        next_rows, residual = next_norm(out, residual)
    else:
        deferred, shared_output = out
        if not shared_output.is_contiguous():
            shared_output = shared_output.contiguous()
        nxt = _p4_next_attention(self, attn_metadata, workspace, width, rows)
        if nxt is not None:
            from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.topk_reduce_add_rmsnorm import (
                topk_reduce_add_rmsnorm,
            )

            topk_reduce_add_rmsnorm(
                deferred.plane,
                deferred.topk_idx,
                deferred.topk_weights,
                deferred.num_experts,
                shared_output,
                residual,
                next_norm.weight,
                next_norm.variance_epsilon,
                enable_pdl=get_env_enable_pdl(),
            )
            nxt._p4_pending = (shared_output, width, rows)
            if self.layer_idx not in _qa_push_logged:
                _qa_push_logged.add(self.layer_idx)
                if len(_qa_push_logged) == 1:
                    # stdout: worker stdout reaches the run log, the logger's warnings do not (engagement proof)
                    print(
                        f"[Q4-P4] rank {target.g4_mapping.rank}: q_a push engaged at layer {self.layer_idx} -> "
                        f"{nxt.layer_idx}: {rows} group rows, {width} own rows",
                        flush=True,
                    )
            # The next attention reads nothing from this placeholder (its A projection takes the pending own rows).
            return hidden_states[:rows], residual
        if "ag" in _XCHG_REMOVAL_ORACLE:
            from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.topk_reduce_add_rmsnorm import (
                topk_reduce_add_rmsnorm,
            )

            _log_xchg_oracle("ag", self.layer_idx, rows, width)
            topk_reduce_add_rmsnorm(
                deferred.plane,
                deferred.topk_idx,
                deferred.topk_weights,
                deferred.num_experts,
                shared_output,
                residual,
                next_norm.weight,
                next_norm.variance_epsilon,
                enable_pdl=get_env_enable_pdl(),
            )
            return hidden_states[:rows], residual
        if _TAIL_PUSH:
            from .tail_push import tail_push_allgather

            gathered = tail_push_allgather(
                workspace,
                deferred.plane,
                deferred.topk_idx,
                deferred.topk_weights,
                deferred.num_experts,
                shared_output,
                residual,
                next_norm.weight,
                next_norm.variance_epsilon,
            )
            return gathered[:rows], residual
        from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.topk_reduce_add_rmsnorm import (
            topk_reduce_add_rmsnorm,
        )

        topk_reduce_add_rmsnorm(
            deferred.plane,
            deferred.topk_idx,
            deferred.topk_weights,
            deferred.num_experts,
            shared_output,
            residual,
            next_norm.weight,
            next_norm.variance_epsilon,
            enable_pdl=get_env_enable_pdl(),
        )
        next_rows = shared_output
    gathered = workspace.allgather_rows(next_rows)
    global _sp_logged
    if not _sp_logged:
        _sp_logged = True
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DP{target.g4_mapping.tp_size // t}xTP{t}: row-slice MoE layer at layer "
            f"{self.layer_idx}: {rows} group rows, {width} per rank (reduce-scatter + add-RMSNorm, MoE, fused tail, "
            f"all-gather)"
        )
    return gathered[:rows], residual


def _p4_next_attention(layer, attn_metadata, workspace, width, rows):
    """Q4 / P4: the next layer's MLA module when its A projection takes this layer's own rows (see ``_QA_PUSH``),
    else None. Same conditions on every group rank (row counts, metadata and module flags are group-uniform)."""
    link = getattr(layer, "_p4_next_mla", None)
    mla = link() if link is not None else None
    if mla is None or _XCHG_REMOVAL_ORACLE:
        return None
    ok = mla.__dict__.get("_p4_weight_ok")
    if ok is None:
        weight = mla.kv_a_proj_with_mqa.weight
        ok = mla._p4_weight_ok = bool(
            weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and weight.data_ptr() % 32 == 0
            and tuple(weight.shape) == (2624, 6144)
            and getattr(mla.kv_a_proj_with_mqa, "_locality_domain_weight_shards", None) is None
            # (has_any_quant asserts created weights: read at the first forward, not at model build)
            and not mla.kv_a_proj_with_mqa.has_any_quant
        )
    if not ok:
        return None
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.breakable_cuda_graph import (
        _current_capture,
    )
    from tensorrt_llm._torch.utils import is_torch_compiling

    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import dsa_decode
    from . import qa_push

    lo, hi = _QA_PUSH_ROWS
    if (
        not lo <= rows <= hi
        or is_torch_compiling()
        or _current_capture.get() is not None
        or not qa_push.served(width, rows, workspace)
        or not dsa_decode._applies(mla, attn_metadata)
    ):
        return None
    return mla


def _p4_front(mla, pending):
    """``dsa_decode.P4_FRONT``: the q_a push GEMM on the own rows, then the polling MLA-A norm."""
    from . import qa_push

    own_rows, width, rows = pending
    target = mla._p4_target()
    workspace = target.g4_workspace()
    qa_push.qa_push_gemm(
        workspace, own_rows, mla.kv_a_proj_with_mqa.weight, rows, enable_pdl=get_env_enable_pdl()
    )
    variant = _P4B_NORM
    if variant != "v1" and rows not in _p4b_logged:
        # stdout: worker stdout reaches the run log (engagement proof, once per group row count)
        _p4b_logged.add(rows)
        print(
            f"[P4B] rank {target.g4_mapping.rank}: q_a push norm {variant} at {rows} group rows, {width} own rows "
            f"(layer {mla.layer_idx})",
            flush=True,
        )
    ring = workspace.__dict__.get("_p4b_rings", {}).get(rows) if _P4B_STAMPS else None
    return qa_push.mla_a_norm_poll(
        workspace,
        rows,
        width,
        mla.q_a_layernorm.weight,
        mla.kv_a_layernorm.weight,
        mla.q_a_layernorm.variance_epsilon,
        mla.kv_a_layernorm.variance_epsilon,
        mla.qk_rope_head_dim,
        enable_pdl=get_env_enable_pdl(),
        variant=variant,
        stamp_ring=ring,
    )


_p4b_logged = set()


def _p4b_start_stamp_dumper(ws) -> None:
    """P4B stamps: allocate the rings (before any capture: fixed addresses) and start the dump thread (ranks 0-3)."""
    import threading
    import time

    from . import qa_push

    rows_list = tuple(
        int(r) for r in os.environ.get("P4B_STAMP_ROWS", "21,28,35,42,56").split(",") if r
    )
    rings = {r: qa_push.p4b_stamp_ring(r, ws.state.device) for r in rows_list}
    ws.__dict__["_p4b_rings"] = rings
    rank = _p3_rank()
    directory = os.environ.get("P4B_STAMP_DIR", "")
    print(f"[P4B STAMPS] rank {rank}: rings at {sorted(rings)} rows (norm {_P4B_NORM})", flush=True)
    if not directory or rank > 3:
        return
    device = torch.cuda.current_device()

    def run():
        flag = os.path.join(directory, "flag")
        # No CUDA call from this thread until the driver script raises the flag (after every generate).
        while not os.path.exists(flag):
            time.sleep(2.0)
        torch.cuda.set_device(device)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            for r, ring in rings.items():
                host = ring.to("cpu", non_blocking=False)
                torch.save(host, os.path.join(directory, f"rank{rank}_R{r}_{_P4B_NORM}.pt"))
        print(f"[P4B STAMPS] rank {rank}: dumped {sorted(rings)} to {directory}", flush=True)

    threading.Thread(target=run, name="p4b-stamp-dump", daemon=True).start()


def _install_qa_push(model, ref) -> int:
    """Link each row-slice MoE layer to the next layer's MLA module where the q_a push may take its rows: a plain
    BF16 [2624, 6144] fused A, no indexer on that layer (index-share), group TP 4. Returns the number of links."""
    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import dsa_decode
    from . import qa_push

    layers = model.model.layers[: model.config.num_hidden_layers]
    links = 0
    for i, layer in enumerate(layers[:-1]):
        layer._p4_next_mla = None
        if (
            getattr(layer, "forward_MoE", None) is None
            or getattr(layer, "_g4_target", None) is None
        ):
            continue
        mla = getattr(layers[i + 1], "self_attn", None)
        proj = getattr(mla, "kv_a_proj_with_mqa", None)
        if (
            mla is None
            or proj is None
            or getattr(getattr(mla, "mqa", None), "indexer", 1) is not None
            or getattr(proj, "in_features", 0) != qa_push._K
            or getattr(proj, "out_features", 0) != qa_push._N
            or getattr(proj, "bias", None) is not None
            or model.g4_group_tp != 4
        ):
            continue
        mla._p4_target = ref
        # A weak reference: a module attribute would register the next layer's attention as a child of this layer
        # (duplicate parameter names in the weight loader).
        layer._p4_next_mla = weakref.ref(mla)
        links += 1
    dsa_decode.P4_FRONT = _p4_front
    return links


_p6_logged = set()


def _p6_moe(self, target, x: torch.Tensor, counts):
    """``(routed [w, H], shared [w, H], state)`` of a trunk MoE layer's decode step on the P6 chain, or None where it
    does not apply (every EP rank decides alike: the step's tokens per rank is the max over the EP group)."""
    T = int(max(counts))
    if not 0 < T <= _P6_TCAP or getattr(self, "_p6_beta", None) is None:
        return None
    st = target.p6_state()
    if st is None or T > st.tcap:
        return None
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels.megamoe.dsv4_route_quant import (  # noqa: E501
        dsv4_route_nvfp4_quant,
    )

    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import modeling as dm

    mlp = self.mlp
    be = _megamoe_backend(self)
    router_logits = dm._gate_logits(mlp, x)

    def _routed():
        ids, weights, x_fp4, x_sf, _ = dsv4_route_nvfp4_quant(
            router_logits,
            be.routing_method.e_score_correction_bias,
            x,
            be.fc31_input_scale,
            be.routing_method.top_k,
            be._routed_scaling_factor(),
            torch.float32,
            sigmoid=be._route_sigmoid,
            live_bound=be._padding_bound(),
        )
        return st.forward(self._p6_weights, self._p6_beta, x_fp4, x_sf, ids, weights, T)

    def _shared():
        out = dm._shared_expert_capped(mlp.shared_experts, x, caps=_P6_SHARED_CAP)
        return out if out is not None else mlp.shared_experts(x)

    routed, shared = maybe_execute_in_parallel(
        _routed,
        _shared,
        mlp.event_dict[EventType.Main],
        mlp.event_dict[EventType.MoeShared],
        mlp.aux_stream,
    )
    if T not in _p6_logged and not torch.cuda.is_current_stream_capturing():
        _p6_logged.add(T)
        if int(be.ep_rank) == 0:
            # print, not the logger: the engine runs at warning level (the smoke gate greps this marker)
            print(
                f"[P6] modeling_v2 GLM-5.3 SM103 DP8xTP4: layer {self.layer_idx} decode MoE on the P6 MoE chain at {T} "
                f"tokens per rank (landing buffer {self._p6_beta})",
                flush=True,
            )
    return routed, shared, st


def _forward_mtp_group(
    self,
    input_ids,
    position_ids,
    hidden_states,
    embed_tokens,
    attn_metadata,
    all_rank_num_tokens=None,
    spec_metadata=None,
    pick_rows=None,
    **kwargs,
):
    """``DeepseekV3MTP.forward`` under attention-DP groups: the layer's attention (o_proj partial), then the
    reduce-scatter + add-RMSNorm, the MoE with the fused tail ending in the shared head's norm, and the all-gather, on
    this rank's row slice (as the trunk's row-slice layer). Every other call runs the built-in forward."""
    target = self._g4_target()
    workspace = target.g4_workspace() if target is not None else None
    if (
        workspace is None
        or pick_rows is not None
        or (spec_metadata is not None and spec_metadata.is_layer_capture(self.layer_idx))
    ):
        return _DeepseekV3MTP.forward(
            self, input_ids, position_ids, hidden_states, embed_tokens, attn_metadata,
            all_rank_num_tokens=all_rank_num_tokens, spec_metadata=spec_metadata, pick_rows=pick_rows, **kwargs,
        )  # fmt: skip
    if _LT_MTP_INPUT and _lt_mtp_input_fusable(self, input_ids, hidden_states, embed_tokens):
        # LT M (the DEP target's lt_mtp_input.py): embedding + enorm + hnorm + concat in one launch, FlashInfer's norm
        # bits; the DEP target routed this layer's forward there before this target's group forward replaced it.
        from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.lt_mtp_input import mtp_input

        hidden_states = self.eh_proj(
            mtp_input(
                input_ids.view(-1),
                embed_tokens.weight,
                hidden_states,
                self.enorm.weight,
                self.hnorm.weight,
                self.enorm.variance_epsilon,
                enable_pdl=get_env_enable_pdl(),
            )
        )
    else:
        inputs_embeds, hidden_states = maybe_execute_in_parallel(
            lambda: self.enorm(embed_tokens(input_ids)),
            lambda: self.hnorm(hidden_states),
            self.event_dict[EventType.Main],
            self.event_dict[EventType.MoeShared],
            self.aux_stream,
            disable_on_compile=True,
        )
        hidden_states = self.eh_proj(torch.concat([inputs_embeds, hidden_states], dim=-1))
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    partial = self.self_attn(
        position_ids=position_ids,
        hidden_states=hidden_states,
        attn_metadata=attn_metadata,
        all_reduce_params=AllReduceParams(enable_allreduce=False),
        **kwargs,
    )
    t, rank_in_group = target.g4_group_tp, target.g4_rank_in_group
    rows = int(partial.shape[0])
    start, stop, width = adp_groups.row_slice(rows, t, rank_in_group)
    counts = (
        adp_groups.sliced_rank_tokens(all_rank_num_tokens, t)
        if all_rank_num_tokens is not None
        else None
    )
    proxy = residual[:width]
    head_norm = self.shared_head.norm
    if not (
        0 < width <= _MAX_SLICE_ROWS
        and partial.dtype == torch.bfloat16
        and partial.is_contiguous()
        and counts is not None
        and max(counts) <= _MAX_SLICE_ROWS
    ):
        # The built-in tail on every row of the group.
        hidden_states, residual = self.post_attention_layernorm(
            self.self_attn.o_proj.all_reduce(partial), residual
        )
        hidden_states = self.mlp(
            hidden_states,
            all_rank_num_tokens=all_rank_num_tokens,
            final_all_reduce_params=AllReduceParams(enable_allreduce=False),
        )
        hidden_states, _ = head_norm(hidden_states, residual)
        return hidden_states
    sliced = residual.new_zeros((width, residual.shape[1]))
    if stop > start:
        sliced[: stop - start].copy_(residual[start:stop])
    norm = self.post_attention_layernorm
    normed = workspace.reduce_scatter_add_rmsnorm(
        partial, sliced, norm.weight, norm.variance_epsilon
    )
    normed = _p3_moe_input(self.layer_idx, normed)
    fused_tail = (
        _megamoe_backend(self) is not None
        and _next_norm_is_plain(head_norm)
        and _moe_tail_static_applies(self, head_norm)
        and _moe_tail_fusion_applies(self, proxy, proxy, counts, None)
    )
    if fused_tail:
        out = _moe_with_deferred_topk_reduce(self.mlp, normed, counts)
    else:
        # The layer's own MoE (the BF16 MTP experts need not run MegaMoE) on the slice, finalized.
        out = self.mlp._forward_local(
            normed, None, counts, AllReduceParams(enable_allreduce=False), True
        )
    if isinstance(out, torch.Tensor):
        next_rows, _ = head_norm(out, sliced)
    else:
        deferred, shared_output = out
        if not shared_output.is_contiguous():
            shared_output = shared_output.contiguous()
        if _TAIL_PUSH:
            from .tail_push import tail_push_allgather

            return tail_push_allgather(
                workspace,
                deferred.plane,
                deferred.topk_idx,
                deferred.topk_weights,
                deferred.num_experts,
                shared_output,
                sliced,
                head_norm.weight,
                head_norm.variance_epsilon,
            )[:rows]
        from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.topk_reduce_add_rmsnorm import (
            topk_reduce_add_rmsnorm,
        )

        topk_reduce_add_rmsnorm(
            deferred.plane,
            deferred.topk_idx,
            deferred.topk_weights,
            deferred.num_experts,
            shared_output,
            sliced,
            head_norm.weight,
            head_norm.variance_epsilon,
            enable_pdl=get_env_enable_pdl(),
        )
        next_rows = shared_output
    return workspace.allgather_rows(next_rows)[:rows]


_lt_mtp_logged = False


def _lt_mtp_input_fusable(layer, input_ids, hidden_states, embed_tokens) -> bool:
    """Whether the DEP target's LT M routed this MTP layer (``_lt_is_plain``) and this call is exact for it."""
    if "_lt_is_plain" not in layer.__dict__:
        return False
    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.lt_mtp_input import _fusable

    if not _fusable(layer, input_ids, hidden_states, embed_tokens):
        return False
    global _lt_mtp_logged
    if not _lt_mtp_logged:
        _lt_mtp_logged = True
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DP x TP: LT MTP input (embedding + enorm + hnorm + cat) in one launch in the "
            f"group MTP forward, {hidden_states.shape[0]} rows"
        )
    return True


def _moe_tail_static_applies(layer, norm) -> bool:
    """The static part of ``_moe_tail_fusion_applies`` for a layer whose tail norm is ``norm`` (the MTP layer has no
    ``next_layer_layernorm``)."""
    cached = layer.__dict__.get("_g4_tail_static")
    if cached is None:
        mlp = layer.mlp
        backend = _megamoe_backend(layer)
        cached = (
            backend is not None
            and backend.ep_size > 1
            and mlp.use_dp
            and mlp.shared_experts is not None
            and mlp.shared_output_scale is None
            and tuple(norm.weight.shape) == (layer.hidden_size,)
            and norm.weight.is_contiguous()
        )
        if cached:
            from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.topk_reduce_add_rmsnorm import (
                topk_reduce_add_rmsnorm_matches_flashinfer,
            )

            cached = topk_reduce_add_rmsnorm_matches_flashinfer(
                norm.weight.device, layer.hidden_size
            )
        layer._g4_tail_static = cached
    return cached


class ModelingV2Glm53Nvfp4Sm103Dp8Tp4(ModelingV2Glm53Nvfp4Sm103Dep16MegaMoe):
    """The DEP MegaMoE target under attention-DP groups, with the row-slice MoE layer."""

    def __init__(self, model_config):
        super().__init__(model_config)
        mapping = model_config.mapping
        t = adp_groups.group_attn_tp(mapping)
        if t <= 1:
            raise ValueError("the attention-DP group target needs TRTLLM_ADPTP_ATTN_TP > 1")
        import torch.distributed as dist

        self.g4_mapping = mapping
        self.g4_group_tp = t
        self.g4_rank_in_group = adp_groups.attn_tp_rank(mapping)
        # Every rank creates every group's process group, in group order (collective at construction).
        groups = [
            dist.new_group(ranks=adp_groups.group_tp_ranks(g, t))
            for g in range(mapping.tp_size // t)
        ]
        self._g4_pg = groups[mapping.tp_rank // t]
        self._g4_ws = None
        layers = 0
        ref = weakref.ref(self)
        for layer in self.model.layers[: self.config.num_hidden_layers]:
            if (
                _ROW_SLICE_LAYER
                and isinstance(layer, DeepseekV3DecoderLayer)
                and type(layer).forward_MoE is DeepseekV3DecoderLayer.forward_MoE
                and _megamoe_backend(layer) is not None
                and layer.attn_group_tp == t
            ):
                layer._g4_target = ref
                layer.disable_attn_allreduce = True
                layer.forward_MoE = types.MethodType(_forward_moe_group, layer)
                if _X_RESIDENT_RS:
                    _x_install_oproj(layer, ref)
                elif _X_OPROJ_TGV:
                    _x_install_oproj_tgv(layer)
                layers += 1
        qa_links = 0
        qa_on = os.environ.get("TRTLLM_D8_QA_PUSH", "1" if _QA_PUSH else "0") == "1"
        rows_env = os.environ.get("TRTLLM_D8_QA_PUSH_ROWS", "").strip()
        if rows_env:
            global _QA_PUSH_ROWS
            _QA_PUSH_ROWS = tuple(int(x) for x in rows_env.split(","))
        if qa_on and layers:
            qa_links = _install_qa_push(self, ref)
            print(
                f"[Q4-P4] rank {mapping.rank}: q_a push installed on {qa_links} MoE -> attention links "
                f"(group TP {t}, group rows {_QA_PUSH_ROWS[0]}-{_QA_PUSH_ROWS[1]})",
                flush=True,
            )
        self._p6 = None
        self._p6_layers = []
        if _P6_MOE:
            self._p6_layers = [
                layer
                for layer in self.model.layers[: self.config.num_hidden_layers]
                if getattr(layer, "_g4_target", None) is ref
            ]
            betas = [i % 3 for i in range(len(self._p6_layers))]
            if len(betas) >= 2 and betas[-1] == betas[0]:
                betas[-1] = next(b for b in range(3) if b not in (betas[0], betas[-2]))
            for layer, beta in zip(self._p6_layers, betas):
                layer._p6_beta = beta
        mtp_layers = 0
        if _MTP_ROW_SLICE:
            for module in self.modules():
                if (
                    type(module) is _DeepseekV3MTP
                    and getattr(module.mlp, "_group_rows", None) is not None
                ):
                    module._g4_target = ref
                    module.forward = types.MethodType(_forward_mtp_group, module)
                    mtp_layers += 1
        heads = self._shard_lm_head_over_group(model_config, t) if _GROUP_LM_HEAD else 0
        self._g4_draft_head = None
        if heads and _GROUP_DRAFT_HEAD:
            from .group_draft_head import build_group_draft_head

            self._g4_draft_head = build_group_draft_head(self, t)
            if self._g4_draft_head is not None:
                from .group_draft_head import install_group_draft_head

                # Again after the worker rebuilds its own head from the loaded weights (cache_derived_state).
                install_group_draft_head(self, self._g4_draft_head)
        vocab_argmax = (
            bool(heads) and _GROUP_VOCAB_ARGMAX and self._enable_group_vocab_argmax(model_config, t)
        )
        indexers = 0
        if _GROUP_INDEXER_SHARD:
            from .indexer_shard import shard_indexers_over_group

            indexers = shard_indexers_over_group(self)
        streamed = {}
        if _ATTN_STREAM_GEMM:
            from .attn_gemm import enable_attention_stream_gemm

            streamed = enable_attention_stream_gemm(self)
        fused_a = 0
        if _FUSED_A_CELL:
            from .fused_a_cell import adopt_fused_a_cells

            fused_a = adopt_fused_a_cells(self)
        routers = 0
        if _ROUTER_CELL:
            from .router_cell import adopt_router_cells

            routers = adopt_router_cells(self)
        sparse_mla = 0
        if _GROUP_SPARSE_MLA_H16:
            from .sparse_mla_h16 import adopt_attention_libraries

            sparse_mla = adopt_attention_libraries(self, union=_GROUP_SPARSE_MLA_UNION)
        rq2 = 0
        if _RQ2_GROUP and sparse_mla and (_GROUP_SPARSE_MLA_UNION or _RQ2_UNION_OFF):
            from .mla_qrope_group import enable_rope_ahead_of_wuk_group

            rq2 = enable_rope_ahead_of_wuk_group(
                self, rows_max=None if _GROUP_SPARSE_MLA_UNION else _RQ2_UNION_OFF_ROWS
            )
            if not _GROUP_SPARSE_MLA_UNION:
                import atexit

                from . import mla_qrope_group as _rq2

                print(
                    f"[Q-RQ2u] rank {_p3_rank()}: RQ2 on {rq2} MLA modules, rows <= {_rq2.ROWS_MAX}",
                    flush=True,
                )
                atexit.register(
                    lambda: print(
                        f"[Q-RQ2u] rank {_p3_rank()}: stats {_rq2._STATS} checked {_rq2._CHECKED}",
                        flush=True,
                    )
                )
        if _P2_CHAIN_ORACLE:
            _p2_install(self)
        if _QCHAIN:
            import atexit

            from . import qchain_attn as _qc

            qc_n = _qc.install(self, _QCHAIN, _QCHAIN_CLUSTER, rows_max=_QCHAIN_ROWS)
            print(
                f"[Q-P2] rank {_p3_rank()}: qchain mode {_QCHAIN} C{_QCHAIN_CLUSTER} rows <= {_qc.ROWS_MAX} "
                f"on {qc_n} MLA modules",
                flush=True,
            )
            atexit.register(
                lambda: print(
                    f"[Q-P2] rank {_p3_rank()}: stats {_qc.STATS} qb_bitwise {_qc._QB_OK} checked {_qc._rq2._CHECKED}",
                    flush=True,
                )
            )
        if _P2C:
            import atexit

            from . import p2c_attn as _p2c

            p2c_ukq, p2c_qb = _p2c.install(self, str(_P2C), _P2C_QB_TACTICS, _P2C_UKQ_ROWS)
            print(
                f"[P2C] rank {_p3_rank()}: mode {_P2C}: q_b on TGV {dict(sorted(_p2c.QB_TACTICS.items()))} on {p2c_qb} "
                f"projections; UkQpack at rows {min(_p2c.UKQ_ROWS, default=0)}-{max(_p2c.UKQ_ROWS, default=0)} on "
                f"{p2c_ukq} MLA modules (P2a below: {'on' if _QCHAIN else 'off'})",
                flush=True,
            )
            atexit.register(
                lambda: print(
                    f"[P2C] rank {_p3_rank()}: stats {_p2c.STATS} qb_checked {sorted(_p2c._QB['checked'])} "
                    f"qb_failed {sorted(_p2c._QB['failed'])} checked {_p2c._rq2._CHECKED}",
                    flush=True,
                )
            )
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DP{mapping.tp_size // t}xTP{t} MegaMoE EP{mapping.moe_ep_size}: row-slice "
            f"MoE layer on {layers} layers (group reduce-scatter + add-RMSNorm, fused MoE tail, group all-gather); "
            f"LM head vocabulary-parallel over the group ({heads} references); 16-head CuTe sparse MLA library on "
            f"{sparse_mla} DSA attention backends (union on MTP5 verify "
            f"{'on' if _GROUP_SPARSE_MLA_UNION else 'off'}; RoPE ahead of a stream_bmm w_uk + late union PDL wait on "
            f"{rq2} MLA modules); indexer top-k sharded over the group on {indexers} "
            f"indexers; "
            f"MTP row slice on {mtp_layers} layers; router GEMM on the TEP4 CuTe cell on {routers} gates; "
            f"fused A at <= 48 rows on the TEP4 CuTe cell on {fused_a} projections; "
            f"attention projections on stream_gemm {streamed or 'off'}; "
            f"vocab-parallel greedy argmax over the group "
            f"{'on' if vocab_argmax else 'off'}; draft heads vocabulary-parallel over all {mapping.tp_size} ranks "
            + (
                f"(up to {self._g4_draft_head.max_rows} rows per group, peer-memory gathers over "
                f"{self._g4_draft_head.transport})"
                if self._g4_draft_head is not None
                else "off"
            )
        )

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        if self._g4_draft_head is not None:
            from .group_draft_head import install_group_draft_head

            installed = install_group_draft_head(self, self._g4_draft_head)
            logger.info(
                f"modeling_v2 GLM-5.3 SM103 DP x TP{self.g4_group_tp}: group draft head "
                f"{'installed as the fused draft head' if installed else 'not installed (built-in head)'}"
            )

    def _enable_group_vocab_argmax(self, model_config, t: int) -> bool:
        """The spec worker's vocab-parallel greedy argmax on the group-sharded LM head (the base model enabled it
        against the replicated head, where it does not apply): greedy draft tokens from the fused shard GEMV + argmax
        + key exchange (``trtllm::lm_head_argmax``) and greedy target tokens from the shards, over the group's key
        exchange. Collective over the group (every rank builds the exchange in step, at construction)."""
        worker = getattr(self, "spec_worker", None)
        if worker is None:
            return False
        from tensorrt_llm._torch.adp_group_rows import group_mapping
        from tensorrt_llm._torch.distributed import ll_exchange
        from tensorrt_llm._torch.models.modeling_speculative import _key_exchange_max_rows
        from tensorrt_llm._torch.speculative.vocab_parallel import (
            is_vocab_sharded_lm_head,
            vocab_parallel_argmax_enabled,
        )

        if not (
            vocab_parallel_argmax_enabled()
            and worker.verifies_on_target_shard
            and is_vocab_sharded_lm_head(self.lm_head)
        ):
            return False
        exchange = ll_exchange.create_tp_key_exchange(
            group_mapping(model_config.mapping, t), _key_exchange_max_rows(model_config)
        )
        return bool(worker.enable_vocab_parallel_argmax(self.lm_head, exchange))

    def _shard_lm_head_over_group(self, model_config, t: int) -> int:
        """Replace the attention-DP replicated LM head (every rank reads the whole vocabulary for every target and
        draft head call) by one vocabulary-parallel over the attention group: the group's ranks hold the same rows, so
        each computes a 1/t vocabulary shard and the group all-gathers the logits (``gather_output``). The target's
        and the MTP draft's references to the head are both replaced, before the weights load."""
        from tensorrt_llm._torch.adp_group_rows import group_mapping
        from tensorrt_llm._torch.modules.embedding import LMHead
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        old = self.lm_head
        if getattr(self.config, "tie_word_embeddings", False) or type(old) is not LMHead:
            return 0
        if old.tp_mode is not None or getattr(old, "quant_config", None) is not None:
            return 0
        new = LMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            dtype=self.config.torch_dtype,
            mapping=group_mapping(model_config.mapping, t),
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            gather_output=True,
            reduce_output=False,
            output_dtype=model_config.lm_head_output_dtype,
        )
        replaced = 0
        for module in list(self.modules()):
            for name, child in list(module.named_children()):
                if child is old:
                    setattr(module, name, new)
                    replaced += 1
        return replaced

    def p6_state(self):
        """P6's transport and the P6 layers' weight views, built on the first forward outside CUDA-graph capture
        (collective over the EP group, whose ranks run the same forwards); None while capturing before that."""
        if self._p6 is None:
            if torch.cuda.is_current_stream_capturing() or not self._p6_layers:
                return None
            from .p6 import chain as p6_chain

            backends = [_megamoe_backend(layer) for layer in self._p6_layers]
            be = backends[0]
            for b in backends:
                local = list(getattr(b, "initial_local_expert_ids", []))
                lo = b.ep_rank * b.expert_size_per_partition
                if (
                    b._slot_of_expert is not None
                    or local != list(range(lo, lo + b.expert_size_per_partition))
                    or b.expert_size_per_partition * b.ep_size != b.num_experts
                    or getattr(b, "_ugpu_weight_layout", "none") != "none"
                ):
                    raise RuntimeError(
                        "P6 needs MegaMoE's plain contiguous expert placement (no slot table, replicas or uGPU "
                        f"layout); layer backend has slots {local[:3]}... of {b.num_experts} experts"
                    )
            state = p6_chain.Transport(
                be.ep_process_group,
                int(be.ep_rank),
                int(be.ep_size),
                int(be.hidden_size),
                int(be.routing_method.top_k),
                int(be.num_experts),
                tcap=_P6_TCAP,
            )
            state.prepare(_P6_TCAP)
            state.set_combine(_P6_COMBINE)
            for layer, b in zip(self._p6_layers, backends):
                layer._p6_weights = p6_chain.Weights(b)
            dev = state.counters.device
            state.tail_idx = torch.zeros((_MAX_SLICE_ROWS, 1), dtype=torch.int32, device=dev)
            state.tail_w = torch.ones((_MAX_SLICE_ROWS, 1), dtype=torch.float32, device=dev)
            if int(be.ep_rank) == 0:
                print(
                    f"[P6] modeling_v2 GLM-5.3 SM103 DP8xTP4 P6 MoE chain armed on {len(self._p6_layers)} "
                    f"trunk MoE layers (decode steps of <= {state.tcap} tokens per rank; combine {state.combine}; "
                    f"Lamport header {p6_chain.lamport_header_sha256()})",
                    flush=True,
                )
            if _P6_SELFCHECK:
                from .p6 import selfcheck as p6_selfcheck

                p6_selfcheck.run(state, self._p6_layers[0], backends[0])
            self._p6 = state
        return self._p6

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        if self._p6 is not None:
            # The last P6 layer's round close (side stream) joins before the step ends.
            self._p6.join()
        return out

    def g4_workspace(self):
        """The group's transition workspace, built on the first forward outside CUDA-graph capture (collective over
        the group's ranks, which run the same forwards); None while capturing before that."""
        if self._g4_ws is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            from .group_transitions import build_group_workspace

            self._g4_ws = build_group_workspace(
                self._g4_pg,
                self.g4_rank_in_group,
                self.g4_group_tp,
                self.config.hidden_size,
                _MAX_SLICE_ROWS,
                get_env_enable_pdl(),
            )
            if _X_RESIDENT_RS or _X_STAMPS or _X_EARLY_RS or _X_EARLY_RS2 or _X_EARLY_RS3:
                from . import group_transitions as _gt

                _gt._X_PRECOMPILE = (
                    bool(_P3_RS_ORACLE),
                    bool(_X_RESIDENT_RS),
                    bool(_X_STAMPS),
                    bool(_X_EARLY_RS),
                    bool(_X_EARLY_RS2),
                    bool(_X_EARLY_RS3),
                )
                self._g4_ws.x_partial_buffer()
                if _X_STAMPS:
                    for w in _x_stamp_widths():
                        self._g4_ws.x_stamp_ring(w)
                    _x_start_stamp_dumper(self._g4_ws)
                logger.warning(
                    f"modeling_v2 GLM-5.3 SM103 DP8xTP4: X switches resident_rs={_X_RESIDENT_RS} "
                    f"stamps={_X_STAMPS} early={_X_EARLY_RS} early2={_X_EARLY_RS2} early3={_X_EARLY_RS3} "
                    f"p3_rs_oracle={_P3_RS_ORACLE}"
                )
                print(
                    f"[X] rank {_p3_rank()}: resident_rs={_X_RESIDENT_RS} stamps={_X_STAMPS} early={_X_EARLY_RS} "
                    f"early2={_X_EARLY_RS2} early3={_X_EARLY_RS3} "
                    f"p3_rs_oracle={_P3_RS_ORACLE}",
                    flush=True,
                )
            if _P4B_STAMPS:
                _p4b_start_stamp_dumper(self._g4_ws)
            self._g4_ws.precompile((_TOPK_GATHER_WIDTH,) if _GROUP_INDEXER_SHARD else ())
            logger.info(
                f"modeling_v2 GLM-5.3 SM103 DP x TP{self.g4_group_tp}: group transition workspace built "
                f"({_MAX_SLICE_ROWS} rows per slice)"
            )
        return self._g4_ws
