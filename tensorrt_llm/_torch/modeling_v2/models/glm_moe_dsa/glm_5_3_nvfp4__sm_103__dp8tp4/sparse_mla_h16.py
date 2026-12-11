# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode sparse MLA of a GLM-5.3 attention-DP group (16 local heads at TP4) on the CuTe DSL 16-head kernel.

Under attention-DP groups of 4 each rank holds 16 of the 64 query heads and the whole FP8 latent cache (MLA has one
KV head), and runs sparse MLA for every query row of its group. ``GroupSparseMlaH16Fmha`` is an FMHA library placed
ahead of the registry's libraries on every DSA layer (as the DEP16 target's per-row library is): it serves
generation-only calls with an FP8 latent cache and the DSA predictor's global top-k rows at a uniform number of rows
per sequence (6 on MTP5 verify, 1 on a draft step), on the GLM-5.2 SM103 TEP4 target's 16-head decode kernel
(``self_attn_fmha_sparse_mla_wide_h16_qk576_v512_topk2048_fp8_bf16``, global row indices, split-K picked from the batch
and the SM count), instead of the TRTLLM-Gen generation kernel plus its reduction. Same inputs and FP8 P V protocol,
another kernel's FP32 summation order: within the FP8 band of the native outputs, not bitwise (the layout's numerics
gate covers it).
"""

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaPhase
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

NUM_HEADS = 16
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
HEAD_DIM_QK = KV_LORA_RANK + QK_ROPE_HEAD_DIM
TOP_K = 2048
#: Rows per sequence served, and the kernel handle width each takes (the 16-head kernel's MTP5 handle serves 6 rows,
#: its width-2 handle a draft step's 1 row).
ROWS_TO_MAX_SQ = {6: 6, 7: 7, 1: 2}
#: D8 (MTP6): the handle widths compiled at library construction; the 7-row handle (MTP6 verify) compiles on its first
#: eager call, so an MTP5 engine pays no extra compile.
_EAGER_MAX_SQ = (6, 2)
#: Sequences per call the handles are compiled for (a group's decode batch).
MAX_BATCH = 32

_HANDLES: Dict[Tuple[int, int], object] = {}
_CU: Dict[Tuple[int, int, int], torch.Tensor] = {}
_ENGAGED: Dict[int, int] = {}
_DECLINED: Dict[str, int] = {}


_OP = None

# Diagnostic only (G4_UNION_PROBE=1, not a lever): per (batch, rows per sequence), the unique top-k rows among each
# sequence's verify rows against the rows they select, accumulated on device inside the captured graphs and printed at
# exit, to size a union (deduplicated) sparse MLA gather.
_PROBE = __import__("os").environ.get("G4_UNION_PROBE", "") == "1"
_PROBE_ACC: Dict[Tuple[int, int, int], torch.Tensor] = {}


def _probe(indices: torch.Tensor, batch: int, rows_per_seq: int) -> None:
    key = (indices.device.index, batch, rows_per_seq)
    acc = _PROBE_ACC.get(key)
    if acc is None:
        with torch.inference_mode(False):
            acc = torch.zeros(3, dtype=torch.int64, device=indices.device)
        _PROBE_ACC[key] = acc
        if len(_PROBE_ACC) == 1:
            import atexit

            atexit.register(_probe_report)
    big = torch.iinfo(torch.int32).max
    idx = indices.view(batch, rows_per_seq * TOP_K)
    valid = idx >= 0
    srt = torch.where(valid, idx, torch.full_like(idx, big)).sort(dim=1).values
    new = torch.ones_like(srt, dtype=torch.bool)
    new[:, 1:] = srt[:, 1:] != srt[:, :-1]
    uniq = (new & (srt != big)).sum()
    acc[0].add_(uniq)
    acc[1].add_(valid.sum())
    acc[2].add_(1)


def _probe_report() -> None:
    for (dev, batch, rows), acc in sorted(_PROBE_ACC.items()):
        u, v, n = (int(x) for x in acc.tolist())
        if v:
            print(
                f"G4_UNION_PROBE device {dev} batch {batch} rows/seq {rows}: {n} calls, unique {u} of {v} selected "
                f"rows ({u / v:.3f})",
                flush=True,
            )


def _op():
    from ..glm_5_2_nvfp4__sm_103__tep4.ops.attention import cute_dsl_sparse_mla_decode as op

    return op


def _decode():
    global _OP
    if _OP is None:
        _OP = _op().CuteDslSparseMlaDecode()
    return _OP


def _handle(device_index: int, max_sq: int):
    key = (device_index, max_sq)
    handle = _HANDLES.get(key)
    if handle is None:
        op = _op()
        handle = op.compile(
            max_batch_size=MAX_BATCH,
            device_index=device_index,
            index_kinds=(op.INDEX_KIND_GLOBAL,),
            max_sq=max_sq,
        )
        _HANDLES[key] = handle
    return handle


#: S (gap S, on by default): serve the per-row calls (MTP6 verify, 7 rows per sequence, and draft steps, 1 row) with
#: the KMLA decode sparse MLA (``kernels/kmla_smla6.py``, vendored Apache-2.0: one CTA per (row, KV split), a row's
#: splits one cluster, LSU gather, swap-AB QK / PV on tcgen05 with 16 heads on N instead of our 128-row M tile, lazy-max
#: softmax with FP8 P biased by 2^8, split merge through an FP32 workspace) instead of the 16-head wide kernel. Same
#: inputs (FP8 query, global pool rows with a -1 tail, the FP8 pool as 576-byte rows) and FP8 P V protocol; another
#: max / split grouping, so not bitwise (numerics gate). The union path, when on, keeps its own kernel.
_KMLA_DECODE = True
#: KMLA's served flags (the reference ``glm53_kmla._kernel_flags``) and launch: PDL off as the reference serves it (a
#: KMLA CTA takes a whole SM; an early launch parks CTAs on SMs the predecessor still needs).
_KMLA_FLAGS = ("b8", "cheap", "ilv", "seed")
_KMLA_PDL = False
#: Draft steps (1 row per sequence) on KMLA too. Off: the S lab (JHB 2807956, 175k, cold L2) read KMLA +0.6 / +0.9 us
#: per draft call at B3 / B5 (-1.3 at B8) against the wide kernel, which wins there with 2-row handles.
_KMLA_DRAFT = False
#: Fewest rows a call needs to go to KMLA. The S lab (175k, cold L2, us per call, wide / KMLA): 7 rows 8.9 / 11.2,
#: 14 rows 11.0 / 11.6, 21 rows 14.6 / 12.0, 35 rows 17.7 / 12.8: KMLA's ~10.5 us floor loses below MTP6 B3.
_KMLA_MIN_ROWS = 21
_KMLA: Dict[object, object] = {}


def _kmla_splits(rows: int, sms: int) -> int:
    """The reference rule: the largest of 4 / 2 / 1 KV splits whose rows x splits CTAs fit the SMs in one wave."""
    for s in (4, 2):
        if rows * s <= sms:
            return s
    return 1


class _KmlaRunner:
    """One compiled KMLA kernel per (device, splits); dynamic row count; its own FP32 split workspace."""

    def __init__(self, device_index: int, splits: int, max_rows: int):
        from .kernels import kmla_smla6 as K

        self.splits, self.max_rows = splits, max_rows
        self.kern = K.KmlaDecode(NUM_HEADS, splits, use_pdl=_KMLA_PDL, flags=set(_KMLA_FLAGS))
        dpc = KV_LORA_RANK // splits
        device = torch.device("cuda", device_index)
        with torch.inference_mode(False):
            self.ws = torch.zeros(
                max(1, max_rows * splits * max(splits - 1, 1) * dpc * NUM_HEADS),
                dtype=torch.float32,
                device=device,
            )
            self.stamps = torch.zeros(1, 256, dtype=torch.int64, device=device)
        self.compiled = None

    def __call__(
        self,
        q: torch.Tensor,
        pool_rows: torch.Tensor,
        idx: torch.Tensor,
        out: torch.Tensor,
        scale_log2: float,
        out_scale: float,
    ) -> None:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack

        rows = q.shape[0]
        args = (
            from_dlpack(pool_rows.view(torch.uint8), assumed_align=16).mark_layout_dynamic(
                leading_dim=1
            ),
            from_dlpack(
                q.view(torch.uint8).reshape(rows * NUM_HEADS, HEAD_DIM_QK), assumed_align=16
            ).mark_layout_dynamic(leading_dim=1),
            from_dlpack(idx, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(self.ws, assumed_align=16),
            cutlass.Float32(scale_log2),
            cutlass.Float32(out_scale),
            from_dlpack(self.stamps, assumed_align=16),
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.kern, *args, stream)
        self.compiled(*args, stream)


def _kmla_runner(device_index: int, rows: int):
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    splits = _kmla_splits(rows, sms)
    return _KMLA.get((device_index, splits))


def _precompile_kmla(device_index: int) -> None:
    """Compile KMLA at every split the per-row calls reach (rows 1..MAX_BATCH x 7), on dummy tensors, eagerly."""
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    max_rows = MAX_BATCH * max(ROWS_TO_MAX_SQ)
    by_split: Dict[int, int] = {}
    for r in range(1, max_rows + 1):
        s = _kmla_splits(r, sms)
        by_split[s] = max(by_split.get(s, 0), r)
    device = torch.device("cuda", device_index)
    if all((device_index, splits) in _KMLA for splits in by_split):
        return  # every layer's library calls this; compile and log once per device
    for splits, rows in sorted(by_split.items()):
        if (device_index, splits) in _KMLA:
            continue
        runner = _KmlaRunner(device_index, splits, rows)
        with torch.inference_mode(False):
            q = torch.zeros((1, NUM_HEADS, HEAD_DIM_QK), dtype=torch.float8_e4m3fn, device=device)
            kv = torch.zeros((64, HEAD_DIM_QK), dtype=torch.float8_e4m3fn, device=device)
            idx = torch.full((1, TOP_K), -1, dtype=torch.int32, device=device)
            idx[0, 0] = 0
            out = torch.empty((1, NUM_HEADS, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
        runner(q, kv, idx, out, 1.0, 1.0)
        _KMLA[(device_index, splits)] = runner
    torch.cuda.synchronize(device)
    logger.info(
        f"modeling_v2 GLM-5.3 DP x TP4 sparse MLA: KMLA compiled (splits {sorted(by_split)}, rows <= "
        f"{dict(sorted(by_split.items()))}, PDL {_KMLA_PDL}, flags {','.join(_KMLA_FLAGS)})"
    )


def _kmla_scales(forward_args) -> Optional[Tuple[float, float]]:
    """(bmm1 x log2 e, bmm2) as host floats, read once eagerly (constant for the engine's FP8 MLA)."""
    sc = _KMLA.get("scales")
    if sc is None and not torch.cuda.is_current_stream_capturing():
        b1 = float(forward_args.mla_bmm1_scale.reshape(-1)[0].item())
        b2 = float(forward_args.mla_bmm2_scale.reshape(-1)[0].item())
        sc = (b1 * 1.4426950408889634, b2)
        _KMLA["scales"] = sc
        logger.info(f"modeling_v2 GLM-5.3 DP x TP4 sparse MLA: KMLA scales bmm1 {b1} bmm2 {b2}")
    return sc


def precompile(device_index: int) -> None:
    for max_sq in _EAGER_MAX_SQ:
        _handle(device_index, max_sq)
    if _KMLA_DECODE:
        _precompile_kmla(device_index)


# Union (deduplicated) sparse MLA on MTP5 verify steps (``union=True`` in ``adopt_attention_libraries``). The 6 verify
# rows of a sequence are consecutive positions whose top-k selections overlap; the per-row kernel gathers 2,048 FP8
# latent rows for each. Here each half of a sequence (3 rows) attends the union of its rows' selections once: K2's
# ``union_build_kernel`` (one CTA per half-sequence) builds the union per half-sequence (base pool rows in position
# order, a byte of row bits per entry, the count; one launch per DSA top-k, reused by the index-share layers that read
# the same top-k) and
# ``kernels/sparse_mla_union_h16_prebuilt`` (GLM-5.2 TEP4's 16-head union kernel reading a prebuilt union) runs the
# 3-row groups. Pool rows follow the engine's mapping (convertReqIndexToGlobal: block * page_index_scale *
# tokens_per_block + pos % tokens_per_block + layer_offset * tokens_per_block). The kernel's softmax scale is compiled
# in (1 / sqrt(256)), so it serves only where the engine's bmm1 / bmm2 scales are (1/16, 1).
UNION_ROWS_PER_SEQ = 6
UNION_ROWS_PER_GROUP = 3
#: D8 (MTP6): verify rows per sequence the union path serves. MTP5's 6 rows are two 3-row halves (G4, unchanged);
#: MTP6's 7 rows take ``_group_rows``' row groups (the union kernel's ``seq_rows`` layout: each group's union at its
#: first row, counted per (sequence, group)) on clusters of the same one-wave rule as ``union_plan``.
UNION_GROUP_ROWS = {6: 3, 7: 2}
#: D8: MTP6 verify plan by sequences per call: 0 = the per-row 16-head kernel on its 7-row handle, else the union's
#: rows per group (2 = 2 + 2 + 2 + 1, 4 = 4 + 3). From the lab sweep (JHB 2504675, GB300, 175k, union share 0.336, CUDA
#: graph, each call after a 2 us spin; us per call, best in brackets): B1 per-row [8.6] / union 2-row 10.9; B2 [10.1] /
#: 11.1; B3 14.1 / [12.5]; B4 14.8 / [12.5]; B5 17.2 / [14.0]; B6 22.0 / [15.8]; B7 22.3 / [16.4]; B8 27.0 / [15.9];
#: B10 27.3 / [17.5] (4-row 18.8); B12 2-row 22.1 / 4-row [18.7]; B16 2-row 22.3 / 4-row [20.8]. Error vs FP64 equal to
#: the per-row kernel's at every plan (mean 2.40-2.43e-4).
_PLAN7_PER_ROW_MAX = 2
_PLAN7_TWO_ROW_MAX = 11
#: D8: union plans of 7-row sequences compiled eagerly at the first 7-row call (batches 1..this); larger batches compile
#: on their own first eager call.
_UNION7_EAGER_BATCHES = 16
#: MX item 2 lever 1: union calls right behind the group RoPE-ahead path's w_uk take the kernel's late PDL wait
#: (`UnionSpecialization.wait_late`, bit for bit); off = every call waits in its prologue.
_LATE_WAIT = True
#: MX item 2 lever 3: the union kernel's cluster merge by push (`UnionSpecialization.push_merge`, bit for bit the
#: pull merge) wherever the plan's column slices allow it; off = the pull merge. Off: the lab (JHB 2420998 / 2421173)
#: read it bitwise but 1.0-1.6 us slower per call at B1-B8 (the ready handshake 1.8 us, the DSMEM receive 1.0 and the
#: proxy fence ahead of the copies outweigh the cluster barrier and pulls it removes).
_PUSH_MERGE = False
_UNION = {
    "on": False,
    # MX lever 1: set by the group RoPE-ahead path (mla_qrope_group) right before this layer's attention when its w_uk
    # (stream_bmm, dependents released after its own PDL wait) is the launch right ahead of the union call and the
    # RoPE / KV append ran before w_uk; consumed (cleared) by the next union call.
    "late_token": None,
    "late_calls": 0,
    # Side lever: batch sizes whose MTP5 verify calls the union path has served / declined.
    "served": set(),
    "declined": set(),
    "scales_ok": None,
    "logged": set(),
    "bufs": {},
    "built": {},
    # Top-k version: bumped by every generation call whose layer runs its own indexer. Every indexer layer writes
    # one shared graph buffer (indexer_topk_out_buffer_gen) and every index-share layer reads one shared_topk_indices
    # slice, so the tensor's address alone keyed one build per step for all layers; the version tells them apart.
    "topk_ver": 0,
    # The latest indexer layer's request-local top-k (its index-share layers' selection).
    "leader_topk": None,
    "last_layer": 1 << 30,
    # D8: verify rows per sequence whose union plans and build are compiled
    "compiled_sq": set(),
}


#: MX item 2 side lever: the union path reads only the request-local top-k, so on MTP5 verify steps of a batch size
#: the union path has served (and never declined) the top-k's global remap (convertReqIndexToGlobal*, the grouped
#: fan-out at the indexer layers) is skipped. A call that is then declined after all gets the remap right there
#: (`_remap_now`), before any library reads the global indices, and its batch size keeps the remap from then on.
_SKIP_REMAP = True

# R2 c150stack: TLLM_D8_SWITCHES overrides of this module's constants above (unset = unchanged; logged).
from .d8_switches import apply as _d8_apply_switches  # noqa: E402

_d8_apply_switches(globals(), __name__)


def _remap_skippable(topk_indices, metadata) -> bool:
    num_seqs = metadata.num_generations
    return bool(
        _SKIP_REMAP
        and _UNION["on"]
        and not getattr(metadata, "in_mtp_draft_loop", False)
        and metadata.num_contexts == 0
        and num_seqs > 0
        and topk_indices.shape[0] % num_seqs == 0
        and topk_indices.shape[0] // num_seqs in UNION_GROUP_ROWS
        and num_seqs in _UNION["served"]
        and num_seqs not in _UNION["declined"]
    )


def _stash_local_topk(self, topk_indices, metadata, is_generation):
    """The DSA backend's ``_remap_topk_to_global``, keeping this layer's request-local top-k for the union build (and
    skipping the remap where the union path is the only reader, see ``_SKIP_REMAP``)."""
    # Every call clears the flag (context and draft calls included): a skip belongs to this call only, so a later call
    # that is declined never remaps a stale top-k (that remap of an older generation top-k under a context call's
    # metadata corrupted the context attention's indices: illegal address in warmup, JHB 2421403).
    self._mx_remap_skipped = False
    if is_generation:
        if getattr(self, "indexer", None) is not None:
            _UNION["topk_ver"] += 1
            _UNION["leader_topk"] = topk_indices
            self._g4_local_topk = topk_indices
        else:
            # Index-share layer: on verify steps the group leader skips its copy into shared_topk_indices
            # (skip_shared_topk_copy), so topk_indices here is a stale slice (the last single-layer group's selection).
            # Use the leader's own request-local top-k: same tensor and version, so the leader's union is reused (no
            # build), and a declined call remaps the leader's selection, not the stale one.
            leader = _UNION["leader_topk"]
            self._g4_local_topk = topk_indices if leader is None else leader
        self._g4_topk_ver = _UNION["topk_ver"]
        if _remap_skippable(topk_indices, metadata):
            self._mx_remap_skipped = True
            return topk_indices
    return type(self)._remap_topk_to_global(self, topk_indices, metadata, is_generation)


def _remap_now(attn, metadata, forward_args) -> None:
    """A call whose remap was skipped and that the union path does not serve: remap now, into the field the libraries
    read, and stop skipping for this batch size."""
    if not getattr(attn, "_mx_remap_skipped", False):
        return
    attn._mx_remap_skipped = False
    if forward_args.attention_input_type != AttentionInputType.generation_only:
        return  # cannot happen (the flag is per call, set only on generation calls); never remap under another phase
    _UNION["declined"].add(metadata.num_generations)
    forward_args.sparse_runtime_params.sparse_attn_indices = type(attn)._remap_topk_to_global(
        attn, attn._g4_local_topk, metadata, True
    )
    if not _UNION.get("remap_warned"):
        _UNION["remap_warned"] = True
        logger.warning(
            f"modeling_v2 GLM-5.3 DP x TP4 union sparse MLA: declined after a skipped remap at batch "
            f"{metadata.num_generations}; remapped now, and that batch keeps the remap"
        )


def _union_scales_ok(forward_args) -> Optional[bool]:
    """Whether the engine's MLA scales are the union kernel's compiled ones; read once, eagerly."""
    if _UNION["scales_ok"] is None and not torch.cuda.is_current_stream_capturing():
        b1 = forward_args.mla_bmm1_scale.float().cpu().tolist()
        b2 = forward_args.mla_bmm2_scale.float().cpu().tolist()
        ok = abs(b1[0] - 1.0 / 16.0) < 1e-7 and abs(b2[0] - 1.0) < 1e-7
        _UNION["scales_ok"] = ok
        logger.info(
            f"modeling_v2 GLM-5.3 DP x TP4 union sparse MLA: engine bmm1 {b1[:1]} bmm2 {b2[:1]}: "
            f"{'served' if ok else 'not served (the kernel compiles 1/16, 1)'}"
        )
    return _UNION["scales_ok"]


def _group_rows(sq: int, batch: int) -> int:
    """Rows per union group for ``batch`` sequences of ``sq`` verify rows; 0 = the per-row kernel serves the call."""
    if sq != 7:
        return UNION_GROUP_ROWS[sq]
    if batch <= _PLAN7_PER_ROW_MAX:
        return 0
    return 2 if batch <= _PLAN7_TWO_ROW_MAX else 4


def _plan(batch: int, device_index: int, sq: int):
    """``(rows_per_group, num_chunks, thread_sums)`` of a ``batch``-sequence verify call of ``sq`` rows per
    sequence: G4's ``union_plan`` at MTP5 (bit for bit the served plans); at MTP6 (D8) ``_group_rows``' groups
    (2 + 2 + 2 + 1 or 4 + 3) on the same one-wave cluster rule, at least 2 chunks for 4-row groups (SMEM)."""
    from ..glm_5_2_nvfp4__sm_103__tep4.ops.attention import cute_dsl_sparse_mla_decode_union as uop

    if sq == UNION_ROWS_PER_SEQ:
        return uop.union_plan(batch, device_index=device_index, max_sq=sq)
    from ..glm_5_2_nvfp4__sm_103__tep4.kernels.attention import (
        self_attn_fmha_sparse_mla_h16_qk576_v512_topk2048_fp8_bf16 as _k,
    )
    from .kernels import sparse_mla_union_h16_prebuilt as upk

    rg = _group_rows(sq, batch)
    groups = (sq + rg - 1) // rg
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    c = max(1, min(upk.MAX_CHUNKS, sms // (batch * groups)))
    while c > 1 and batch * groups > _k._max_active_clusters(device_index, c):
        c -= 1
    if rg == 4:
        c = max(c, 2)
    return rg, c, False


def _union_spec(rg, chunks, ts, late, sq):
    from .kernels import sparse_mla_union_h16_prebuilt as upk

    return upk.UnionSpecialization(
        rows_per_group=rg,
        num_chunks=chunks,
        thread_sums=ts,
        prebuilt=True,
        wait_late=late,
        push_merge=_PUSH_MERGE and upk.push_merge_supported(rg, chunks),
        seq_rows=sq if sq % rg else 0,
    )


def _precompile_union(device: torch.device, sq: int = UNION_ROWS_PER_SEQ) -> None:
    """Compile the union build and the union plans of ``sq``-row sequences (eagerly, before any capture): MTP5 (G4) at
    every batch 1..MAX_BATCH the plan table serves; MTP6 (D8) at batches 1.._UNION7_EAGER_BATCHES; the late-wait
    variants at the batches the RoPE-ahead path serves (mla_qrope_group.ROWS_MAX rows)."""
    from .kernels import sparse_mla_union_h16_prebuilt as upk
    from .kernels import union_build_kernel as ubk

    specs = set()
    top = MAX_BATCH if sq == UNION_ROWS_PER_SEQ else _UNION7_EAGER_BATCHES
    for b in range(1, top + 1):
        rg_want = _group_rows(sq, b)
        if rg_want == 0:
            continue
        rg, chunks, ts = _plan(b, device.index, sq)
        if rg == rg_want:
            specs.add((rg, chunks, ts))
    for rg, chunks, ts in sorted(specs):
        upk.compile_union(_union_spec(rg, chunks, ts, False, sq), device.index)
    if _LATE_WAIT:
        # the late wait serves the calls right behind the RoPE-ahead path (mla_qrope_group: <= ROWS_MAX rows)
        from .mla_qrope_group import ROWS_MAX

        for b in range(1, top + 1):
            if (sq == UNION_ROWS_PER_SEQ or b * sq <= ROWS_MAX) and _group_rows(sq, b):
                rg, chunks, ts = _plan(b, device.index, sq)
                upk.compile_union(_union_spec(rg, chunks, ts, True, sq), device.index)
    for rg in sorted({spec[0] for spec in specs}):
        for tpb in (32, 64):
            ubk.compile_union_build(rg, tpb, device.index, sq if sq % rg else 0)
    _UNION["compiled_sq"].add(sq)
    logger.info(
        f"modeling_v2 GLM-5.3 DP x TP4 union sparse MLA: compiled {len(specs)} plans and the union build for "
        f"{sq}-row sequences"
    )


def _union_buffers(device: torch.device, batch: int, sq: int = UNION_ROWS_PER_SEQ):
    """Per-batch union buffers (graph-stable): rows / masks / counts of the batch's row groups (2 per sequence: 3 + 3
    rows at MTP5, 4 + 3 at MTP6), their KV lengths and block-table rows. Rows and masks hold one 2048-entry row per
    query row (a group's union starts at its first row)."""
    key = (device.index, batch, sq)
    bufs = _UNION["bufs"].get(key)
    if bufs is None:
        rg = _group_rows(sq, batch)
        gps = (sq + rg - 1) // rg
        groups = batch * gps
        if sq % rg == 0:
            shape = (groups, rg * TOP_K)
        else:
            shape = (batch * sq, TOP_K)
        with torch.inference_mode(False):
            bufs = dict(
                rows=torch.full(shape, -1, dtype=torch.int32, device=device),
                mask=torch.zeros(shape, dtype=torch.uint8, device=device),
                count=torch.zeros((groups,), dtype=torch.int32, device=device),
                kv=torch.zeros((groups,), dtype=torch.int32, device=device),
                req=torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(gps),
                shift=torch.tensor(
                    [rg * (g + 1) - sq for g in range(gps)],
                    dtype=torch.int32,
                    device=device,
                ).repeat(batch),
            )
        _UNION["bufs"][key] = bufs
    return bufs


def _cu_q_seqlens(device: torch.device, batch: int, rows_per_seq: int) -> torch.Tensor:
    """Cumulative head rows per sequence (``mla_rope_generation``'s layout), cached per shape (graph-stable)."""
    key = (device.index, batch, rows_per_seq)
    cu = _CU.get(key)
    if cu is None:
        with torch.inference_mode(False):
            cu = torch.arange(0, batch + 1, dtype=torch.int32, device=device) * (
                rows_per_seq * NUM_HEADS
            )
        _CU[key] = cu
    return cu


def static_ineligibility(attn: "TrtllmAttention") -> Optional[str]:
    if getattr(attn.sparse_params, "algorithm", None) != "dsa":
        return "not a DSA layer"
    if not attn.is_mla_enable:
        return "not MLA"
    if attn.num_heads != NUM_HEADS or attn.num_kv_heads != 1:
        return f"local heads {attn.num_heads}/{attn.num_kv_heads}"
    if attn.kv_lora_rank != KV_LORA_RANK or attn.qk_rope_head_dim != QK_ROPE_HEAD_DIM:
        return "latent dims"
    if not getattr(attn, "has_fp8_kv_cache", False) or getattr(attn, "has_fp4_kv_cache", False):
        return "KV cache is not FP8"
    if getattr(attn, "kv_cache_dtype", None) == "fp8_ds_mla":
        return "fp8_ds_mla cache layout"
    if attn.attention_chunk_size is not None:
        return "chunked attention"
    if get_sm_version() != 103:
        return f"SM {get_sm_version()}"
    return None


def request_ineligibility(q, k, v, metadata, forward_args: AttentionForwardArgs) -> Optional[str]:
    if forward_args.attention_input_type != AttentionInputType.generation_only:
        return "not generation-only"
    if k is not None or v is not None:
        return "separate K/V"
    if metadata.num_generations <= 0 or metadata.num_contexts != 0:
        return "not a pure generation batch"
    if metadata.effective_beam_width != 1:
        return "beam search"
    if metadata.helix_position_offsets is not None:
        return "helix"
    if metadata.is_spec_dec_tree:
        return "tree speculative decoding"
    if metadata.num_sparse_topk != TOP_K:
        return f"top-k {metadata.num_sparse_topk}"
    if q.dim() != 2 or q.shape[1] != NUM_HEADS * HEAD_DIM_QK:
        return "query shape"
    num_rows = q.shape[0]
    if (
        forward_args.quant_q_buffer is None
        or forward_args.mla_bmm1_scale is None
        or forward_args.mla_bmm2_scale is None
    ):
        return "no FP8 query"
    if forward_args.quant_scale_qkv is not None:
        return "pre-quantized query path"
    if forward_args.quant_q_buffer.numel() != num_rows * NUM_HEADS * HEAD_DIM_QK:
        return "query buffer shape"
    output = forward_args.output
    if (
        output is None
        or output.dtype != torch.bfloat16
        or forward_args.output_sf is not None
        or not output.is_contiguous()
        or output.numel() != num_rows * NUM_HEADS * KV_LORA_RANK
    ):
        return "output format"
    if forward_args.softmax_stats_tensor is not None or forward_args.attention_sinks is not None:
        return "softmax statistics or sinks requested"
    if getattr(forward_args, "enable_dsv4_epilogue_fusion", False):
        return "epilogue fusion"
    sparse = forward_args.sparse_runtime_params
    indices = sparse.sparse_attn_indices
    if indices is None or indices.dtype != torch.int32 or indices.dim() != 2:
        return "no sparse indices"
    if indices.shape[0] != num_rows or indices.shape[1] != TOP_K or not indices.is_contiguous():
        return "sparse index layout"
    if (
        sparse.sparse_attn_kv_lens is not None
        or sparse.aux_kv_cache_pool_ptr is not None
        or sparse.sparse_kv_indices is not None
    ):
        return "dynamic or auxiliary-pool sparse attention"
    kv_lens = metadata.kv_lens_cuda_runtime
    if kv_lens.dtype != torch.int32 or not kv_lens.is_contiguous():
        return "KV length layout"
    gen_seqs = kv_lens.shape[0] - metadata.num_contexts
    if gen_seqs <= 0 or gen_seqs > MAX_BATCH or num_rows % gen_seqs != 0:
        return "rows do not tile the generation sequences"
    if num_rows // gen_seqs not in ROWS_TO_MAX_SQ:
        return f"{num_rows // gen_seqs} rows per sequence not compiled"
    if (
        torch.cuda.is_current_stream_capturing()
        and (q.device.index, ROWS_TO_MAX_SQ[num_rows // gen_seqs]) not in _HANDLES
    ):
        return f"{num_rows // gen_seqs}-row handle not compiled before capture"
    if getattr(metadata, "_cached_pool_view", None) is None and not hasattr(
        metadata, "_ensure_pool_view_cached"
    ):
        return "no pool view"
    return None


class GroupSparseMlaH16Fmha(Fmha):
    """Generation-only sparse MLA library for GLM-5.3 DSA layers with 16 local heads and an FP8 cache."""

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        reason = static_ineligibility(attn)
        if reason is not None:
            logger.info(
                f"modeling_v2 GLM-5.3 DP x TP4 sparse MLA: layer {attn.layer_idx} keeps the native kernel ({reason})"
            )
            return False
        return True

    def __init__(self, attn: "TrtllmAttention"):
        super().__init__(attn)
        precompile(torch.cuda.current_device())

    def _is_supported(
        self, q, k, v, metadata, forward_args, *, phase: Optional[FmhaPhase] = None
    ) -> bool:
        if phase is not None and phase != FmhaPhase.GENERATION:
            return False
        reason = request_ineligibility(q, k, v, metadata, forward_args)
        if reason is not None:
            _remap_now(self.attn, metadata, forward_args)
            if reason not in _DECLINED:
                logger.info(
                    f"modeling_v2 GLM-5.3 DP x TP4 sparse MLA: declined ({reason}), first at layer "
                    f"{self.attn.layer_idx} with {q.shape[0]} rows"
                )
            _DECLINED[reason] = _DECLINED.get(reason, 0) + 1
            return False
        return True

    def forward(self, q, k, v, metadata, forward_args: AttentionForwardArgs) -> None:
        attn = self.attn
        num_rows = q.shape[0]
        gen_lens = metadata.kv_lens_cuda_runtime[metadata.num_contexts :]
        batch = gen_lens.shape[0]
        rows_per_seq = num_rows // batch
        metadata._ensure_pool_view_cached()
        pool = metadata._cached_pool_view
        op = _op()
        handle = _handle(q.device.index, ROWS_TO_MAX_SQ[rows_per_seq])
        calls = _ENGAGED.get(attn.layer_idx, 0)
        _ENGAGED[attn.layer_idx] = calls + 1
        if calls == 0:
            logger.info(
                f"modeling_v2 GLM-5.3 DP x TP4 sparse MLA: 16-head CuTe kernel at layer {attn.layer_idx}, "
                f"{num_rows} rows, {rows_per_seq} per sequence"
            )
        if _PROBE and rows_per_seq > 1:
            _probe(forward_args.sparse_runtime_params.sparse_attn_indices, batch, rows_per_seq)
        if (
            _UNION["on"]
            and rows_per_seq in UNION_GROUP_ROWS
            and self._union(q, metadata, forward_args, pool, batch, num_rows, gen_lens)
        ):
            _UNION["served"].add(batch)
            attn._mx_remap_skipped = False
            return
        _remap_now(attn, metadata, forward_args)
        if (
            _KMLA_DECODE
            and (rows_per_seq > 1 or _KMLA_DRAFT)
            and num_rows >= _KMLA_MIN_ROWS
            and self._kmla(q, metadata, forward_args, pool, num_rows)
        ):
            return
        _decode()(
            forward_args.quant_q_buffer.view(num_rows, NUM_HEADS, HEAD_DIM_QK),
            pool.view(-1, HEAD_DIM_QK),
            forward_args.sparse_runtime_params.sparse_attn_indices,
            forward_args.output,
            _cu_q_seqlens(q.device, batch, rows_per_seq),
            gen_lens,
            forward_args.mla_bmm1_scale,
            forward_args.mla_bmm2_scale,
            op.INDEX_KIND_GLOBAL,
            None,
            handle,
        )

    def _kmla(self, q, metadata, forward_args, pool, num_rows) -> bool:
        """S: the call on KMLA; False (the wide kernel serves it) when no runner or scales are ready."""
        runner = _kmla_runner(q.device.index, num_rows)
        scales = _kmla_scales(forward_args)
        if runner is None or scales is None or num_rows > runner.max_rows:
            if "kmla" not in _DECLINED:
                _DECLINED["kmla"] = 0
                logger.warning(
                    f"modeling_v2 GLM-5.3 DP x TP4 sparse MLA: KMLA not ready for {num_rows} rows; wide kernel kept"
                )
            _DECLINED["kmla"] += 1
            return False
        runner(
            forward_args.quant_q_buffer.view(num_rows, NUM_HEADS, HEAD_DIM_QK),
            pool.view(-1, HEAD_DIM_QK),
            forward_args.sparse_runtime_params.sparse_attn_indices,
            forward_args.output.view(num_rows, NUM_HEADS, KV_LORA_RANK),
            scales[0],
            scales[1],
        )
        return True

    def _union(self, q, metadata, forward_args, pool, batch, num_rows, gen_lens) -> bool:
        attn = self.attn
        local = getattr(attn, "_g4_local_topk", None)
        tpb = int(getattr(metadata, "_cached_tokens_per_block", 0) or 0)
        block_table = getattr(metadata, "_cached_block_table_gen", None)
        req_idx = getattr(metadata, "_cached_req_idx_gen", None)
        if (
            local is None
            or tuple(local.shape) != (num_rows, TOP_K)
            or local.dtype != torch.int32
            or not local.is_contiguous()
            or tpb <= 0
            or block_table is None
            or req_idx is None
            or block_table.dtype != torch.int32
            or req_idx.dtype != torch.int32
            or not block_table.is_contiguous()
            or int(block_table.shape[0]) != batch
            or _union_scales_ok(forward_args) is not True
        ):
            return False
        from .kernels import sparse_mla_union_h16_prebuilt as upk
        from .kernels import union_build_kernel as ubk

        sq = num_rows // batch
        if sq not in _UNION["compiled_sq"]:
            if torch.cuda.is_current_stream_capturing():
                return False
            _precompile_union(q.device, sq)
        rg_want = _group_rows(sq, batch)
        if rg_want == 0:
            return False
        ragged = sq if sq % rg_want else 0
        layer = attn.get_local_layer_idx(metadata)
        page_scale, layer_offset = metadata.kv_cache_manager.get_primary_pool_page_index_params(
            layer
        )
        stride = int(page_scale) * tpb
        bufs = _union_buffers(q.device, batch, sq)
        # One build per top-k tensor per forward: the index-share layers reuse their leader's selection.
        if layer <= _UNION["last_layer"]:
            _UNION["built"].clear()
        _UNION["last_layer"] = layer
        key = (local.data_ptr(), batch, getattr(attn, "_g4_topk_ver", None))
        # MX lever 1: the late PDL wait only when this layer's union was built by an earlier layer (no build launch
        # between w_uk and this call) and the RoPE-ahead path armed this call.
        token = _UNION["late_token"]
        _UNION["late_token"] = None
        late = bool(
            _LATE_WAIT and token is not None and token == id(attn) and key in _UNION["built"]
        )
        if token is not None and token != id(attn) and not _UNION.get("token_warned"):
            _UNION["token_warned"] = True
            logger.warning(
                "modeling_v2 GLM-5.3 DP x TP4 union sparse MLA: late-wait token from another backend"
            )
        if key not in _UNION["built"]:
            torch.add(
                gen_lens.repeat_interleave((sq + rg_want - 1) // rg_want),
                bufs["shift"],
                out=bufs["kv"],
            )
            ubk.union_build(
                local,
                bufs["kv"],
                block_table,
                bufs["req"],
                bufs["rows"],
                bufs["mask"],
                bufs["count"],
                rows=rg_want,
                tokens_per_block=tpb,
                page_stride=stride,
                seq_rows=ragged,
            )
            _UNION["built"][key] = True
        rg, chunks, thread_sums = _plan(batch, q.device.index, sq)
        if rg != rg_want:
            return False
        if torch.cuda.is_current_stream_capturing() and (
            (q.device.index, _union_spec(rg, chunks, thread_sums, late, sq))
            not in upk._COMPILE_CACHE
        ):
            return False
        upk.prepare_union_runner(
            forward_args.quant_q_buffer.view(num_rows, NUM_HEADS, HEAD_DIM_QK),
            pool.view(-1, HEAD_DIM_QK),
            bufs["rows"].view(num_rows, TOP_K),
            block_table,
            req_idx,
            forward_args.output.view(num_rows, NUM_HEADS, KV_LORA_RANK),
            _cu_q_seqlens(q.device, batch, sq),
            gen_lens,
            layer_offset=int(layer_offset) * tpb,
            stride_factor=stride,
            max_sq=sq,
            rows_per_group=rg,
            num_chunks=chunks,
            thread_sums=thread_sums,
            union_mask=bufs["mask"].view(num_rows, TOP_K),
            union_count=bufs["count"],
            wait_late=late,
            push_merge=_PUSH_MERGE and upk.push_merge_supported(rg, chunks),
            seq_rows=ragged,
        )()
        if late:
            _UNION["late_calls"] += 1
            if _UNION["late_calls"] == 1:
                logger.info(
                    f"modeling_v2 GLM-5.3 DP x TP4 union sparse MLA: PDL wait after the union staging (w_uk ahead, "
                    f"union built by an earlier layer) at layer {layer}, {batch} sequences"
                )
        if batch not in _UNION["logged"]:
            _UNION["logged"].add(batch)
            logger.info(
                f"modeling_v2 GLM-5.3 DP x TP4 union sparse MLA: {batch} sequences x {sq} rows as "
                f"{rg}-row groups on {chunks}-CTA clusters, prebuilt unions on {tpb}-token pages"
            )
        return True


def adopt_attention_libraries(model: torch.nn.Module, union: bool = False) -> int:
    """Put ``GroupSparseMlaH16Fmha`` ahead of the registry's libraries on every DSA attention backend of ``model``
    (rebuilding a backend's FMHA manager if it was already built). Returns the number of backends."""
    from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    count = 0
    seen = set()
    for module in model.modules():
        for name in ("mqa", "mha", "attn"):
            backend = getattr(module, name, None)
            if not isinstance(backend, TrtllmAttention) or id(backend) in seen:
                continue
            seen.add(id(backend))
            sparse_params = getattr(backend, "sparse_params", None)
            if sparse_params is None or getattr(sparse_params, "algorithm", None) != "dsa":
                continue
            backend.prepended_fmha_lib_classes = (GroupSparseMlaH16Fmha,)
            if union and hasattr(backend, "_remap_topk_to_global"):
                import types

                backend._remap_topk_to_global = types.MethodType(_stash_local_topk, backend)
                _UNION["on"] = True
            if getattr(backend, "_fmha_manager", None) is not None:
                backend._fmha_manager = FmhaManager(backend)
            count += 1
    return count
