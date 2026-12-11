# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Greedy MTP draft tokens of an attention-DP group decode, vocabulary-parallel over every rank.

Under attention-DP groups of ``t`` ranks the LM head is vocabulary-parallel over the group (``_GROUP_LM_HEAD``): each
draft step projects the group's draft rows through a 1/t slice (38,720 x 6144 BF16 = 476 MB at t = 4, ~71 us on
GB300) and NCCL all-gathers the logits over the group before the argmax. Here each rank projects the draft rows of
*every* group through a 1/world slice of the vocabulary (4,840 rows at world 32: 59 MB) and only argmax keys travel:

    every rank sends a 1/t slice of its group's (padded) draft rows -> one peer-memory all-gather over the world gives
    every group's rows, group-major, once (the group's ranks hold the same rows) -> this rank's vocabulary slice for
    all of them -> each row's local first maximum as an int64 key ``(orderable(value) << 32) | (0xFFFFFFFF - token)``
    -> one peer-memory all-gather of the keys -> the maximum over the world for this group's rows = the global first
    maximum, the built-in argmax's token (the lower index among equal values).

Rank ``(g, j)`` (group ``g``, rank ``j`` in the group) owns vocabulary rows ``j * V/t + g * V/world ...``: the ``g``-th
1/groups part of the group head's own shard, a view of the loaded weight. Both exchanges are ``LowLatencyAllGather``
(NVLink-domain peer memory); their shard sizes are fixed by the engine's largest batch, so every rank launches the
same gathers on every draft step whatever its own batch. The logits are the BF16 head's in its output dtype from a
GEMM on another row count, so a token can differ from the built-in one only on a near tie (draft tokens; the target
verifies them).

Installed as the spec worker's fused draft head (``_fused_draft_head_for`` / ``_fused_draft_tokens``), only where
every draft step is greedy on every rank (no rejection sampling, no guided decoding, no d2t) and the peer buffers
exist on every rank; otherwise the built-in head runs.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.distributed.ll_allgather import LowLatencyAllGather
from tensorrt_llm._torch.distributed.ll_exchange import pack_argmax_keys, unpack_argmax_tokens
from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers
from tensorrt_llm._torch.modules.embedding import _matmul_with_output_dtype
from tensorrt_llm.logger import logger

#: Largest draft rows per group the head takes when the engine sets no max batch size.
_DEFAULT_MAX_ROWS = 32
#: LT's D for groups (group_draft_argmax.py): the per-slice maximum, the key exchange to the row's group and the maximum
#: over the ranks in one launch per draft pass instead of torch.max + key pack + key all-gather + amax + unpack. The
#: same keys, so the same tokens.
_ONE_LAUNCH_ARGMAX = True
_KEY_BYTES = 8

from .d8_switches import apply as _d8_apply_switches  # noqa: E402

_d8_apply_switches(globals(), __name__)


class GroupVocabDraftHead:
    """``sample(hidden [rows, H]) -> int32 tokens`` for ``rows <= max_rows`` (see the module docstring)."""

    def __init__(
        self, lm_head, mapping, t: int, max_rows: int, rows_gather, keys_gather, argmax=None
    ):
        self.lm_head = lm_head
        self.world = mapping.tp_size
        self.t = t
        self.groups = self.world // t
        self.group = mapping.tp_rank // t
        self.rank_in_group = mapping.tp_rank % t
        self.max_rows = max_rows
        self.padded = -(-max_rows // t) * t
        self.width = self.padded // t
        shard = lm_head.weight.shape[0]
        self.slice_rows = shard // self.groups
        self.vocab_offset = self.rank_in_group * shard + self.group * self.slice_rows
        self.rows_gather = rows_gather
        self.keys_gather = keys_gather
        self.argmax = argmax
        self.transport = rows_gather.transport

    def serves(self, lm_head) -> bool:
        return lm_head is self.lm_head

    def supports(self, rows: int) -> bool:
        return 1 <= int(rows) <= self.max_rows

    def sample(
        self, hidden_states: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        rows, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        width = self.width
        start = self.rank_in_group * width
        stop = min(start + width, rows)
        mine = hidden_states.new_zeros((width, hidden))
        if stop > start:
            mine[: stop - start].copy_(hidden_states[start:stop])
        gathered = self.rows_gather.gather(mine.view(1, -1))
        assert gathered is not None, "group draft head: row shard exceeds the gather"
        gathered = gathered.view(self.world * width, hidden)
        weight = self.lm_head.weight[
            self.group * self.slice_rows : (self.group + 1) * self.slice_rows
        ]
        logits = _matmul_with_output_dtype(gathered, weight, self.lm_head.output_dtype)
        if self.argmax is not None:
            tokens = self.argmax.argmax(logits, self.padded, self.vocab_offset)
            if tokens is not None:
                tokens = tokens[:rows]
                if out is None:
                    return tokens
                out.copy_(tokens)
                return out
        values, index = torch.max(logits, dim=-1)
        keys = pack_argmax_keys(values.float(), index.to(torch.int32), self.vocab_offset)
        every = self.keys_gather.gather(keys.view(1, -1))
        assert every is not None, "group draft head: key shard exceeds the gather"
        every = every.view(self.world, self.groups * self.padded)
        base = self.group * self.padded
        tokens = unpack_argmax_tokens(every[:, base : base + rows].amax(dim=0))
        if out is None:
            return tokens
        out.copy_(tokens)
        return out


def build_group_draft_head(model, t: int) -> Optional[GroupVocabDraftHead]:
    """The draft head of ``model`` (the group-sharded LM head of the DP x TP``t`` target), or None where it does not
    apply. Collective over the world (peer-buffer setup): every rank calls it at the same point, outside capture."""
    mapping = model.model_config.mapping
    worker = getattr(model, "spec_worker", None)
    spec = getattr(model.model_config, "spec_config", None)
    lm_head = getattr(model, "lm_head", None)
    world = mapping.tp_size
    if (
        worker is None
        or spec is None
        or not hasattr(worker, "_fused_draft_head_for")
        or not getattr(worker, "is_mtp_eagle", False)
        or getattr(spec, "use_rejection_sampling", False)
        or getattr(worker, "_d2t", None) is not None
        or lm_head is None
        or lm_head.weight.dtype != torch.bfloat16
        or getattr(lm_head, "padding_size", 0)
        or world & (world - 1)
        or world % t
    ):
        return None
    shard = lm_head.weight.shape[0]
    if shard % (world // t):
        return None
    max_rows = int(getattr(model.model_config, "max_batch_size", None) or _DEFAULT_MAX_ROWS)
    padded = -(-max_rows // t) * t
    row_bytes = (padded // t) * model.config.hidden_size * 2
    key_bytes = (world // t) * padded * _KEY_BYTES
    rows_buf = PeerBuffers.create(mapping, LowLatencyAllGather.buffer_bytes(world, row_bytes))
    keys_buf = PeerBuffers.create(mapping, LowLatencyAllGather.buffer_bytes(world, key_bytes))
    if rows_buf is None or keys_buf is None:
        logger.warning(
            "modeling_v2 GLM-5.3 DP x TP group draft head: no peer memory over the world; built-in head"
        )
        return None
    rows_gather = LowLatencyAllGather(
        mapping.tp_rank, world, rows_buf.peer_ptrs, row_bytes, keepalive=rows_buf
    )
    keys_gather = LowLatencyAllGather(
        mapping.tp_rank, world, keys_buf.peer_ptrs, key_bytes, keepalive=keys_buf
    )
    argmax = None
    if _ONE_LAUNCH_ARGMAX:
        from .group_draft_argmax import MAX_ROWS_PER_GROUP, create_group_draft_argmax

        if padded <= MAX_ROWS_PER_GROUP:
            argmax = create_group_draft_argmax(mapping, t)
    logger.info(
        f"modeling_v2 GLM-5.3 DP x TP group draft head: argmax + key exchange in one launch "
        f"{'on' if argmax is not None else 'off'} ({world // t} groups x {padded} padded rows)"
    )
    return GroupVocabDraftHead(lm_head, mapping, t, max_rows, rows_gather, keys_gather, argmax)


def install_group_draft_head(model, head: Optional[GroupVocabDraftHead]) -> bool:
    """Make ``head`` the spec worker's fused draft head (after the worker built its own, in
    ``cache_derived_state``). Returns whether it was installed."""
    worker = getattr(model, "spec_worker", None)
    if head is None or worker is None:
        return False
    if (
        getattr(worker, "draft_head", None) is not None
        or getattr(worker, "guided_decoder", None) is not None
    ):
        return False
    worker.fused_draft_head = head
    return True
