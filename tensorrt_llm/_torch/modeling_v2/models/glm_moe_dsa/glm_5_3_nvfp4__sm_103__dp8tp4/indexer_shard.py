# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer's decode top-k of an attention-DP group, computed once per request instead of on every group rank.

Under attention-DP groups every rank of a group holds the group's requests and their indexer K cache, so each rank
would score every request's verify window against its K cache (the logits are rows x context) and run the top-k on
it: the group's indexer work four times over. Here rank ``r`` of a group of ``t`` scores and selects for its
``ceil(G / t)`` requests ``[r * w, r * w + w)`` (the MegaMoE target's one-pass verify scoring, K cache evict-first,
on that sub-batch with its own MQA-logits schedule, then the built-in decode top-k on those rows), and the group
all-gathers the selected rows (int32 indices, carried through the group transitions' Lamport all-gather as
``2 v + 3`` so no 16-bit half is the ``-0.0`` sentinel). Every rank then holds the same top-k rows for every
request: the same rows the replicated computation selects, since each request's logits and top-k depend only on that
request (the top-k's per-row arithmetic is unchanged; only which rank runs it moves).

Applies where the one-pass scoring does (a uniform six-row MTP5 verify window of a pure decode batch) and the group
workspace exists; every other call runs the replicated path.
"""

import os
import types
from pathlib import Path

import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm.logger import logger

from ..glm_5_3_nvfp4__sm_103__dp8tp4_base import indexer as one_pass

_VERIFY_ROWS = one_pass._VERIFY_ROWS
# Shard only when every rank scores at least this many requests: below it the sub-batch schedule, the encode / decode
# and the all-gather cost more than the replicated scoring of a few requests.
_MIN_REQUESTS_PER_RANK = int(
    os.environ.get("TLLM_E2_SHARD_MIN_PER", "2")
)  # gap E2: the gate as an env knob (default 2)
_TOPK_HALVES = 2  # int32 -> two BF16 lanes
_logged = False
# Gap E2 (off unless set): assign the group's requests to ranks by context length (descending order dealt
# boustrophedon over the ranks) instead of by position, so the busiest rank's scored tokens follow the group's mean
# instead of whichever requests sit next to each other. Each request's logits and top-k are unchanged (bitwise per
# row); only which rank runs it moves. Shapes, the gate and the all-gather are as in the positional shard.
_BALANCE = os.environ.get("TLLM_E2_SHARD_BALANCE") == "1"
# Hazard switch (ported from ftp/tekit user/itabrizian/glm53-d8-idx2 56cb0486bae; vprof/IDX.md 5f): the request shard
# builds its MQA-logits schedule per layer with DeepGEMM's get_paged_mqa_logits_metadata, the logits kernel's
# immediate stream predecessor, and the logits kernel loads that schedule above its griddepcontrol.wait (its "host
# metadata" contract holds on the replicated path, not here). False launches the shard path's logits kernel without
# PDL, so it starts only after the schedule kernel completes. True keeps the old launch.
# R2 c150stack: default False, i.e. the fix on (coordinator, 2026-12-09 22:40, after the soaks: base 3 faults in
# ~580k shard-exposed iterations; (g) clean over 416,640 and (g') over > 290k turnover iterations; lab repro). Set
# _SHARD_LOGITS_PDL=1 through TLLM_D8_SWITCHES only to reproduce the hazard.
_SHARD_LOGITS_PDL = False

# IDX (D8 indexer gap, vprof/IDX.md): measurement switches, never on in a counted run.
# _IDX_TOPK_IO:
#   "dump" (an eager run, NOGRAPH): each (rank, layer, generation rows) key's decode top-k rows at that key's
#     IDX_DUMP_AFTER-th call (default 60: past warmup, inside the real decode) go to $IDX_TOPK_DIR/rank{r}_L{l}_R{n}.pt.
#   "replay": the first eager call loads this rank's dumps (for _IDX_ORACLE "core").
# _IDX_ORACLE:
#   "core": the decode fill is a copy of the recorded rows of its key: no logits, schedule, top-k, group all-gather or
#     encode / decode; sparse MLA reads a real step's selection (same count, same kind). Keys without a dump keep the
#     real fill.
#   "quarter": every group rank scores all of its group's requests over the first quarter of each request's indexer KV
#     (KV lengths // 4) and selects the top-k there (the replicated one-pass logits + the same top-k launch, with a
#     quarter schedule built once per forward): the per-rank work of a KV split over the 4 group ranks, without its
#     candidate exchange and merge. The selection is wrong (valid indices, same count).
# Outputs are wrong under either oracle: pair them with the MoE-input replay (modeling._P3_MOE_INPUT) as the routing
# control.
_IDX_TOPK_IO = ""
_IDX_ORACLE = ""
# The oracles touch the target's layers only (GLM-5.3: 78 decoder layers; the MTP layer, index 78, keeps its indexer).
_IDX_ORACLE_LAYERS = 78
# IDX I3 (vprof/IDX3.md, IDX.md 6c; on by default): the decode top-k with each request's indexer KV split over the
# four group ranks (indexer_kv_split.py): rank r scores every request of its group over its KV quarter (the one-pass
# logits on a quarter block table and context), selects a local top-2048 there (the built-in decode top-k, next_n 1 on
# per-row lengths), and the group exchanges the candidates (Lamport slots) and merges them exactly on every rank.
# Target layers of pure-decode one-pass calls at <= _KVS_MAX_ROWS rows (any g, replacing the replicated fill at g <= 4
# and the request shard at g >= 5); every other call keeps the fill below. The selected set is the replicated top-k's
# set up to ties at the threshold; the index order changes (not bitwise).
_IDX_KV_SPLIT = True
_KVS_MAX_ROWS = 64
_kvs = {"key": None, "last": None, "meta": None, "x": None, "calls": 0, "logged": False}
_idx_state = {
    "calls": {},
    "rec": None,
    "hits": set(),
    "q_last": None,
    "q_key": None,
    "q_val": None,
    "logged": set(),
}


def _idx_rank() -> int:
    return int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))


def _idx_note(what: str, text: str) -> None:
    if what not in _idx_state["logged"]:
        _idx_state["logged"].add(what)
        logger.warning(f"modeling_v2 GLM-5.3 SM103 DP x TP IDX oracle: {text}")


def _idx_recorded(layer_idx, rows):
    """The recorded decode top-k rows of (this rank, ``layer_idx``, ``rows``), or None."""
    rec = _idx_state["rec"]
    if rec is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "IDX replay: the recorded top-k rows were not loaded before CUDA-graph capture"
            )
        directory = os.environ.get("IDX_TOPK_DIR", "")
        if not directory:
            raise RuntimeError("IDX replay: IDX_TOPK_DIR is not set")
        rec = {}
        dev = torch.device("cuda", torch.cuda.current_device())
        for f in sorted(Path(directory).glob(f"rank{_idx_rank()}_L*_R*.pt")):
            layer, nrows = f.stem.split("_")[1:]
            rec[(int(layer[1:]), int(nrows[1:]))] = torch.load(f).to(dev)
        _idx_state["rec"] = rec
        _idx_note("load", f"loaded {len(rec)} recorded decode top-k keys from {directory}")
    got = rec.get((int(layer_idx), int(rows)))
    if got is not None:
        _idx_state["hits"].add((int(layer_idx), int(rows)))
    return got


def _idx_dump(layer_idx, rows, dst) -> None:
    key = (int(layer_idx), int(rows))
    n = _idx_state["calls"][key] = _idx_state["calls"].get(key, 0) + 1
    if n != int(os.environ.get("IDX_DUMP_AFTER", "60")) or torch.cuda.is_current_stream_capturing():
        return
    directory = Path(os.environ["IDX_TOPK_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        dst.detach().to("cpu").clone(), directory / f"rank{_idx_rank()}_L{key[0]}_R{key[1]}.pt"
    )
    _idx_note("dump", f"dumping decode top-k rows to {directory}")


def _idx_quarter_fill(
    self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
) -> bool:
    """``_IDX_ORACLE == "quarter"``: the replicated one-pass scoring and top-k over a quarter of each request's KV."""
    if metadata.num_contexts != 0 or not one_pass._applies(self, metadata, num_gen_tokens):
        return False
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _DG_SCHEDULE_BLOCK_KV
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    ng = metadata.num_generations
    vr = num_gen_tokens // ng
    gen_lens = metadata.gen_indexer_kv_lens_cuda_runtime
    kv_lens = metadata.kv_lens_cuda_runtime[:ng]
    key = (ng, vr, gen_lens.data_ptr(), kv_lens.data_ptr())
    last = _idx_state["q_last"]
    fresh = False
    if (
        _idx_state["q_val"] is None
        or _idx_state["q_key"] != key
        or last is None
        or self.layer_idx <= last
    ):
        # once per forward (layers ascend within one): the quarter lengths and their MQA-logits schedule
        fresh = True
        gen_q = torch.div(gen_lens, 4, rounding_mode="floor").clamp_(min=vr).contiguous()
        kv_q = torch.div(kv_lens, 4, rounding_mode="floor").clamp_(min=vr).contiguous()
        sched = get_paged_mqa_logits_metadata(
            gen_q.view(-1, 1), _DG_SCHEDULE_BLOCK_KV, metadata.num_sms
        )
        _idx_state["q_val"], _idx_state["q_key"] = (gen_q, kv_q, sched), key
    _idx_state["q_last"] = self.layer_idx
    gen_q, kv_q, sched = _idx_state["q_val"]
    rows = slice(token_offset, token_offset + num_gen_tokens)
    max_len = -(-metadata.get_indexer_max_seq_len() // 4)
    logits = one_pass._OnePassLogits.run(
        q_fp8[rows].view(ng, vr, *q_fp8.shape[1:]),
        metadata.kv_cache_manager.get_indexer_k_cache_buffers(self.layer_idx),
        weights[rows],
        gen_q,
        metadata.indexer_k_cache_block_offsets[:ng],
        sched,
        max_len,
        metadata.num_sms,
        # the layer that just built the quarter schedule must not overlap its producer (IDX.md 5f)
        pdl=not fresh,
    )
    one_pass.target_top_k(
        self,
        logits,
        topk_indices_buffer[rows, :],
        is_prefill=False,
        sequence_lengths=kv_q,
        scan_lengths=gen_q,
        row_kv_lens=None,
        next_n=vr,
        max_seq_len=max_len,
        gvr_ext_kwargs=one_pass._topk_kwargs(num_gen_tokens),
        radix_aux_indices=metadata.radix_aux_indices,
        radix_aux_logits=metadata.radix_aux_logits,
    )
    _idx_note(
        "quarter", f"quarter-KV scoring + top-k at layer {self.layer_idx}, {num_gen_tokens} rows"
    )
    return True


def _fill_decode_topk_idx(
    self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
):
    """The group-sharded fill behind IDX I-L1's join and the IDX measurement switches (all off: the shard fill)."""
    from ..glm_5_3_nvfp4__sm_103__dp8tp4_base.dsa_decode import idx_aux_join

    idx_aux_join(self)
    target_layer = self.layer_idx < _IDX_ORACLE_LAYERS
    if _IDX_ORACLE == "core" and target_layer and metadata.num_contexts == 0:
        rec = _idx_recorded(self.layer_idx, num_gen_tokens)
        if rec is not None and tuple(rec.shape) == (num_gen_tokens, topk_indices_buffer.shape[1]):
            topk_indices_buffer[token_offset : token_offset + num_gen_tokens].copy_(rec)
            _idx_note(
                "core",
                f"decode top-k = recorded rows at layer {self.layer_idx}, {num_gen_tokens} rows",
            )
            return True
    if (
        _IDX_ORACLE == "quarter"
        and target_layer
        and _idx_quarter_fill(
            self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
        )
    ):
        return True
    if (
        _IDX_KV_SPLIT
        and target_layer
        and _fill_decode_topk_kv_split(
            self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
        )
    ):
        return True
    done = _fill_decode_topk_group_shard(
        self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
    )
    if _IDX_TOPK_IO == "dump" and done and metadata.num_contexts == 0:
        _idx_dump(
            self.layer_idx,
            num_gen_tokens,
            topk_indices_buffer[token_offset : token_offset + num_gen_tokens],
        )
    return done


# Hang bisection (R-c150): TLLM_D8_SWITCHES overrides of this module's constants (unset = unchanged; logged).
from .d8_switches import apply as _d8_apply_switches  # noqa: E402

_d8_apply_switches(globals(), __name__)


def _kvs_exchange(target):
    """IDX I3: the group's KV-split candidate exchange, built on the first eager call (collective over the group's
    ranks, which run the same forwards); None while capturing before that."""
    x = _kvs["x"]
    if x is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        from .indexer_kv_split import build_kv_split_exchange

        x = build_kv_split_exchange(
            target._g4_pg,
            target.g4_rank_in_group,
            target.g4_group_tp,
            _KVS_MAX_ROWS,
            get_env_enable_pdl(),
        )
        _kvs["x"] = x
    return x


def _fill_decode_topk_kv_split(
    self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
) -> bool:
    """IDX I3 (``_IDX_KV_SPLIT``): this rank's KV quarter scored and selected, the group's candidates exchanged and
    merged into the full top-k rows (indexer_kv_split.py). False (nothing launched) where it does not apply; every
    condition is the same on every rank of the group."""
    target = self._g4_target()
    if target is None or target.g4_group_tp != 4:
        return False
    ng = metadata.num_generations
    if (
        metadata.num_contexts != 0
        or ng <= 0
        or num_gen_tokens > _KVS_MAX_ROWS
        or topk_indices_buffer.dtype != torch.int32
        or topk_indices_buffer.shape[1] != 2048
        or not one_pass._applies(self, metadata, num_gen_tokens)
        or target.g4_workspace() is None
    ):
        return False
    x = _kvs_exchange(target)
    if x is None:
        return False
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _DG_SCHEDULE_BLOCK_KV
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    from .indexer_kv_split import quarter_max_len, quarter_meta

    vr = num_gen_tokens // ng
    gen_lens = metadata.gen_indexer_kv_lens_cuda_runtime
    block_table = metadata.indexer_k_cache_block_offsets[:ng]
    key = (ng, vr, gen_lens.data_ptr(), block_table.data_ptr())
    last = _kvs["last"]
    # Once per forward (target layers ascend within one): this rank's quarter metadata and its MQA-logits schedule.
    fresh = _kvs["meta"] is None or _kvs["key"] != key or last is None or self.layer_idx <= last
    if fresh:
        ctx, rowlen, rowlo, btq = quarter_meta(
            gen_lens, block_table, target.g4_rank_in_group, target.g4_group_tp, vr
        )
        schedule = get_paged_mqa_logits_metadata(
            ctx.view(-1, 1), _DG_SCHEDULE_BLOCK_KV, metadata.num_sms
        )
        _kvs["meta"], _kvs["key"] = (ctx, rowlen, rowlo, btq, schedule), key
    _kvs["last"] = self.layer_idx
    ctx, rowlen, rowlo, btq, schedule = _kvs["meta"]
    max_len = quarter_max_len(metadata.get_indexer_max_seq_len(), target.g4_group_tp)
    rows = slice(token_offset, token_offset + num_gen_tokens)
    logits = one_pass._OnePassLogits.run(
        q_fp8[rows].view(ng, vr, *q_fp8.shape[1:]),
        metadata.kv_cache_manager.get_indexer_k_cache_buffers(self.layer_idx),
        weights[rows],
        ctx,
        btq,
        schedule,
        max_len,
        metadata.num_sms,
        # The logits kernel reads its schedule and context lengths above its griddepcontrol.wait (IDX.md 5f): the
        # layer that just built them launches it without PDL; later layers read them one or more layers later.
        pdl=not fresh,
    )
    local = torch.empty(
        (num_gen_tokens, topk_indices_buffer.shape[1]),
        dtype=torch.int32,
        device=topk_indices_buffer.device,
    )
    # The built-in decode top-k on the quarter rows: next_n 1 with per-row lengths (full quarter on ranks 0-2, causal
    # on rank 3), the replicated path's launch options for this row count.
    one_pass.target_top_k(
        self,
        logits,
        local,
        is_prefill=False,
        sequence_lengths=rowlen,
        scan_lengths=rowlen,
        row_kv_lens=None,
        next_n=1,
        max_seq_len=max_len,
        gvr_ext_kwargs=one_pass._topk_kwargs(num_gen_tokens),
        radix_aux_indices=metadata.radix_aux_indices,
        radix_aux_logits=metadata.radix_aux_logits,
    )
    x.merge(local, logits, rowlo, topk_indices_buffer[rows])
    _kvs["calls"] += 1
    if not _kvs["logged"]:
        _kvs["logged"] = True
        text = (
            f"modeling_v2 GLM-5.3 SM103 DP x TP4: IDX I3 indexer KV split over the group engaged at layer "
            f"{self.layer_idx}: {ng} requests, {num_gen_tokens} rows, quarter max {max_len}, rank "
            f"{target.g4_rank_in_group} of the group"
        )
        logger.warning(text)
        print(f"[IDX3] rank {_idx_rank()}: {text}", flush=True)
    return True


def _encode(v: torch.Tensor) -> torch.Tensor:
    """int32 indices (>= -1) as BF16 lane pairs with no -0.0 half: e = 2 v + 3 = 2 (v + 1) + 1 (odd low half, high
    half below 0x8000 for v < 2^30)."""
    return torch.add(v, v).add_(3).view(torch.bfloat16)


def _decode(e: torch.Tensor) -> torch.Tensor:
    return e.view(torch.int32).sub(3).div_(2, rounding_mode="floor")


def _fill_decode_topk_group_shard(
    self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
):
    target = self._g4_target()
    workspace = target.g4_workspace() if target is not None else None
    num_generations = metadata.num_generations
    t = target.g4_group_tp if target is not None else 1
    if (
        workspace is None
        or t <= 1
        or metadata.num_contexts != 0
        or -(-num_generations // max(t, 1)) < _MIN_REQUESTS_PER_RANK
        or not one_pass._applies(self, metadata, num_gen_tokens)
        or topk_indices_buffer.dtype != torch.int32
    ):
        return self._g4_replicated_fill(
            metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
        )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _DG_SCHEDULE_BLOCK_KV
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    r = target.g4_rank_in_group
    # Verify rows per request: 6 at MTP5, 7 at MTP6 (the one-pass scoring's widths, ``one_pass._applies``).
    vr = num_gen_tokens // num_generations
    per = -(-num_generations // t)
    if _BALANCE:
        return _fill_balanced(
            self,
            metadata,
            q_fp8,
            weights,
            topk_indices_buffer,
            token_offset,
            num_gen_tokens,
            workspace,
            num_generations,
            t,
            r,
            vr,
            per,
        )
    s0 = min(num_generations, r * per)
    s1 = min(num_generations, s0 + per)
    top_k = topk_indices_buffer.shape[1]
    # Rows past this rank's requests are never read: the gathered rows past the group's last request are dropped.
    local = torch.empty((per * vr, top_k), dtype=torch.int32, device=topk_indices_buffer.device)
    if s1 > s0:
        n = s1 - s0
        rows = slice(token_offset + s0 * vr, token_offset + s1 * vr)
        gen_lens = metadata.gen_indexer_kv_lens_cuda_runtime[s0:s1]
        schedule = get_paged_mqa_logits_metadata(
            gen_lens.contiguous().view(-1, 1), _DG_SCHEDULE_BLOCK_KV, metadata.num_sms
        )
        indexer_max_seq_len = metadata.get_indexer_max_seq_len()
        logits = one_pass._OnePassLogits.run(
            q_fp8[rows].view(n, vr, *q_fp8.shape[1:]),
            metadata.kv_cache_manager.get_indexer_k_cache_buffers(self.layer_idx),
            weights[rows],
            gen_lens.contiguous(),
            metadata.indexer_k_cache_block_offsets[s0:s1].contiguous(),
            schedule,
            indexer_max_seq_len,
            metadata.num_sms,
            pdl=_SHARD_LOGITS_PDL,
        )
        # The DEP target's decode top-k launch options for this rank's rows (one_pass._topk_kwargs: PDL, split
        # sampling, cluster merge, 256K unroll by row count), as its replicated one-pass path passes them.
        one_pass.target_top_k(
            self,
            logits,
            local[: n * vr, :],
            is_prefill=False,
            sequence_lengths=metadata.kv_lens_cuda_runtime[s0:s1].contiguous(),
            scan_lengths=gen_lens.contiguous(),
            row_kv_lens=None,
            next_n=vr,
            max_seq_len=indexer_max_seq_len,
            gvr_ext_kwargs=one_pass._topk_kwargs(n * vr),
            radix_aux_indices=metadata.radix_aux_indices,
            radix_aux_logits=metadata.radix_aux_logits,
        )
    gathered = workspace.allgather_rows(_encode(local).view(per * vr, top_k * _TOPK_HALVES))
    # Decode straight into the top-k rows: v = (e - 3) / 2.
    dst = topk_indices_buffer[token_offset : token_offset + num_gen_tokens]
    torch.sub(gathered[:num_gen_tokens].view(torch.int32), 3, out=dst)
    dst.div_(2, rounding_mode="floor")
    global _logged
    if not _logged:
        _logged = True
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DP x TP{t}: indexer decode top-k sharded over the group at layer "
            f"{self.layer_idx}: {num_generations} requests, {per} per rank"
        )
    return True


def _snake_positions(j: torch.Tensor, rank: int, t: int) -> torch.Tensor:
    """Positions (in descending-length order) dealt to ``rank``: block j holds positions [j t, j t + t), dealt
    forward on even blocks and backward on odd ones."""
    return j * t + torch.where(
        j % 2 == 0, torch.full_like(j, rank), torch.full_like(j, t - 1 - rank)
    )


def _snake_count(g: int, rank: int, t: int) -> int:
    return sum(1 for p in range(g) if ((p % t) if (p // t) % 2 == 0 else (t - 1 - p % t)) == rank)


def _fill_balanced(
    self,
    metadata,
    q_fp8,
    weights,
    topk_indices_buffer,
    token_offset,
    num_gen_tokens,
    workspace,
    num_generations,
    t,
    r,
    vr,
    per,
):
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _DG_SCHEDULE_BLOCK_KV
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    dev = topk_indices_buffer.device
    g = num_generations
    lens_all = metadata.gen_indexer_kv_lens_cuda_runtime[:g]
    # Identical on every rank of the group (same requests, same lengths): a stable descending order.
    order = torch.argsort(lens_all.to(torch.int64), descending=True, stable=True)
    top_k = topk_indices_buffer.shape[1]
    local = torch.empty((per * vr, top_k), dtype=torch.int32, device=dev)
    n = _snake_count(g, r, t)
    vrr = torch.arange(vr, device=dev)
    if n > 0:
        ids = order[_snake_positions(torch.arange(n, device=dev), r, t)]
        rows = (token_offset + ids.view(-1, 1) * vr + vrr.view(1, -1)).reshape(-1)
        gen_lens = lens_all[ids].contiguous()
        schedule = get_paged_mqa_logits_metadata(
            gen_lens.view(-1, 1), _DG_SCHEDULE_BLOCK_KV, metadata.num_sms
        )
        indexer_max_seq_len = metadata.get_indexer_max_seq_len()
        logits = one_pass._OnePassLogits.run(
            q_fp8.index_select(0, rows).view(n, vr, *q_fp8.shape[1:]),
            metadata.kv_cache_manager.get_indexer_k_cache_buffers(self.layer_idx),
            weights.index_select(0, rows),
            gen_lens,
            metadata.indexer_k_cache_block_offsets[:g].index_select(0, ids).contiguous(),
            schedule,
            indexer_max_seq_len,
            metadata.num_sms,
            # R2 c150stack: the balanced shard has the same per-layer schedule -> logits pair as the positional one,
            # so it takes the same hazard switch.
            pdl=_SHARD_LOGITS_PDL,
        )
        one_pass.target_top_k(
            self,
            logits,
            local[: n * vr, :],
            is_prefill=False,
            sequence_lengths=metadata.kv_lens_cuda_runtime[:g].index_select(0, ids).contiguous(),
            scan_lengths=gen_lens,
            row_kv_lens=None,
            next_n=vr,
            max_seq_len=indexer_max_seq_len,
            gvr_ext_kwargs=one_pass._topk_kwargs(n * vr),
            radix_aux_indices=metadata.radix_aux_indices,
            radix_aux_logits=metadata.radix_aux_logits,
        )
    gathered = workspace.allgather_rows(_encode(local).view(per * vr, top_k * _TOPK_HALVES))
    # Rank q's slot j (rows [q per vr + j vr, + vr)) is request order[snake(j, q)].
    src, dst_req = [], []
    for q in range(t):
        nq = _snake_count(g, q, t)
        if nq == 0:
            continue
        jq = torch.arange(nq, device=dev)
        src.append((q * per * vr + jq.view(-1, 1) * vr + vrr.view(1, -1)).reshape(-1))
        dst_req.append(order[_snake_positions(jq, q, t)])
    src = torch.cat(src)
    dst_rows = (torch.cat(dst_req).view(-1, 1) * vr + vrr.view(1, -1)).reshape(-1)
    decoded = gathered.view(torch.int32).index_select(0, src).sub(3).div_(2, rounding_mode="floor")
    topk_indices_buffer[token_offset : token_offset + num_gen_tokens].index_copy_(
        0, dst_rows, decoded
    )
    global _logged
    if not _logged:
        _logged = True
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DP x TP{t}: indexer decode top-k sharded over the group by context length "
            f"(TLLM_E2_SHARD_BALANCE) at layer {self.layer_idx}: {g} requests, {n} on rank {r}"
        )
    return True


def shard_indexers_over_group(model) -> int:
    """Wrap every built-in DSA indexer's decode top-k fill (the one-pass scoring when the MegaMoE target installed
    it) with the group-sharded fill; returns how many."""
    import weakref

    count = 0
    ref = weakref.ref(model)
    for module in model.modules():
        if type(module) is Indexer:
            module._g4_replicated_fill = module._fill_decode_topk
            module._g4_target = ref
            module._fill_decode_topk = types.MethodType(_fill_decode_topk_idx, module)
            count += 1
    return count
