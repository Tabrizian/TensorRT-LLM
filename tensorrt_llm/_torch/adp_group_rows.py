# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a token-wise module on this rank's row slice of its attention-DP group, then all-gather the group's rows.

Under attention-DP groups (``adp_groups``, ``TRTLLM_ADPTP_ATTN_TP=t``) the ranks of a group hold the same rows after
the group's tensor-parallel attention. An expert-parallel MoE should not process those rows ``t`` times: each rank
dispatches a ``1 / t`` slice of them (``adp_groups.row_slice``, the last slice zero-padded to the common width), the
expert exchange sees the sliced per-rank counts (``adp_groups.sliced_rank_tokens``), and the group all-gathers the
slices back so every rank of the group again holds every row. Model-agnostic; stock attention DP is a no-op.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import torch

from tensorrt_llm.mapping import Mapping

from . import adp_groups


def group_mapping(mapping: Mapping, attn_tp: int) -> Mapping:
    """A plain TP mapping over this rank's attention group (``tp = attn_tp``, the groups as ``pp``).

    The same "pp as DP" sub-mapping the attention modules build, so its TP group is the attention group's ranks.
    """
    world = mapping.tp_size
    return Mapping(
        world_size=world,
        tp_size=attn_tp,
        pp_size=world // attn_tp,
        rank=mapping.rank,
        gpus_per_node=mapping.gpus_per_node,
        enable_attention_dp=False,
    )


class GroupRowSlice:
    """Per-module helper: ``attn_tp == 1`` (stock) makes ``run`` call ``fn`` on every row."""

    def __init__(self, mapping: Optional[Mapping]):
        self.attn_tp = adp_groups.group_attn_tp(mapping)
        self.rank_in_group = adp_groups.attn_tp_rank(mapping) if self.attn_tp > 1 else 0
        self.mapping = group_mapping(mapping, self.attn_tp) if self.attn_tp > 1 else None

    @property
    def enabled(self) -> bool:
        return self.attn_tp > 1

    def run(
        self,
        fn: Callable[[torch.Tensor, Optional[List[int]]], torch.Tensor],
        hidden_states: torch.Tensor,
        all_rank_num_tokens: Optional[List[int]],
    ) -> torch.Tensor:
        """``fn(rows, sliced_all_rank_num_tokens) -> rows'``, applied to this rank's slice; returns every group row."""
        if not self.enabled:
            return fn(hidden_states, all_rank_num_tokens)
        from .distributed import allgather

        rows = hidden_states.shape[0]
        start, stop, width = adp_groups.row_slice(rows, self.attn_tp, self.rank_in_group)
        local = hidden_states[start:stop]
        if stop - start < width:
            local = torch.nn.functional.pad(local, (0, 0, 0, width - (stop - start)))
        counts = (
            adp_groups.sliced_rank_tokens(all_rank_num_tokens, self.attn_tp)
            if all_rank_num_tokens is not None
            else None
        )
        out = fn(local.contiguous(), counts)
        gathered = allgather(out.contiguous(), self.mapping, dim=0)
        return gathered[:rows]
