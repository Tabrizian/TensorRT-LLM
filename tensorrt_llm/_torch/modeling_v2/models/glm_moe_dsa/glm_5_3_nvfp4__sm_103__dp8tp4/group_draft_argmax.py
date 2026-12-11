# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The group draft head's greedy tokens in one launch per draft pass (LT's D, ``lt_draft_argmax.py``, for groups).

``group_draft_head.py`` projects every group's padded draft rows, group-major (``[groups * P, hidden]``, P padded rows
per group), through this rank's 1/world slice of the vocabulary. Its sampler then ran ``torch.max`` + casts + a key
pack + a peer-memory all-gather of every rank's keys for every row + ``amax`` over the ranks + an unpack + a slice of
its group's rows: ~8 launches per draft pass, and every rank received ``world * groups * P`` keys although it needs
only its group's P rows.

Here one kernel does it, one program per gathered row, as LT's DEP kernel does with one change: a row's owner is a
group of ``t`` ranks, not one rank, so its key goes to each of them:

1. the row's first maximum over this rank's slice (fp32 compare of the logits, the lowest index on ties, as
   ``torch.max``), packed into the int64 key ``(orderable(value) << 32) | (0xFFFFFFFF - global index)`` of
   ``ll_exchange`` (``orderable`` maps -0.0 to +0.0);
2. the key goes to the ``t`` ranks of the row's group (rank ``(row // P) * t + j``) as two 8-byte LL packets
   ``(epoch << 32) | word`` stored into each one's receive slot ``[source rank][row % P]`` (two slots by epoch parity);
3. programs ``0 .. P - 1`` poll this rank's slot until the packets of every rank carry the epoch, take the maximum key
   over the ranks and write the token (``0xFFFFFFFF - low word``): the global first maximum, as the key gather + amax
   chooses it;
4. the last program to finish (an arrival ticket) advances the epoch.

So the tokens are bit for bit the chain's: the same logits, the same per-slice maximum and index, the same key order.
Every rank launches the same calls in the same order (a collective), the grid stays within one wave (``MAX_PROGRAMS``)
so a polling program never waits on an unscheduled one, and the kernel never releases its dependents early, so the next
launch reads the epoch this one wrote. Slot reuse is safe for LT's reason: a rank starts launch ``e + 2`` only after it
received every rank's ``e + 1`` packets (every rank projects every group's rows, so every rank sends to every rank),
which each rank pushed after it had read its own launch-``e`` slot.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

# Padded rows per group one launch takes (the receive slot's row stride).
MAX_ROWS_PER_GROUP = 32
# Most programs (gathered rows) per launch: within one resident wave on GB300 at this kernel's footprint.
MAX_PROGRAMS = 512
# Widest vocabulary slice one program scans in one tile.
MAX_BLOCK_V = 8192

_LO = tl.constexpr(0xFFFFFFFF)
_NEG_ZERO_BITS = tl.constexpr(-2147483648)


@triton.jit
def _orderable_hi(v):
    """Signed int32 whose order is the float order of ``v`` (fp32), -0.0 taken as +0.0 (``ll_exchange``)."""
    bits = v.to(tl.int32, bitcast=True)
    bits = tl.where(bits == _NEG_ZERO_BITS, 0, bits)
    return tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)


@triton.jit(do_not_specialize=["padded", "v_shard", "stride_m", "rank", "vocab_offset", "num_rows"])
def _group_draft_argmax_kernel(
    logits_ptr,
    stride_m,
    v_shard,
    tok_out_ptr,
    state_ptr,
    peers_ptr,
    padded,
    num_rows,
    rank,
    vocab_offset,
    NRANKS: tl.constexpr,
    T: tl.constexpr,
    SLOT_ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    WAIT: tl.constexpr,
):
    pv = tl.load(
        peers_ptr + tl.arange(0, NRANKS)
    )  # host-written table: ahead of the dependency wait
    if WAIT:
        gdc_wait_with_memory_clobber()
    row = tl.program_id(0)
    epoch = tl.load(state_ptr, volatile=True)
    slot = (epoch & 1).to(tl.int64) * (NRANKS * SLOT_ROWS * 2)
    tag = epoch.to(tl.uint32, bitcast=True).to(tl.uint64) << 32

    # 1. First maximum of this row over this rank's vocabulary slice.
    cols = tl.arange(0, BLOCK_V)
    x = tl.load(
        logits_ptr + row.to(tl.int64) * stride_m + cols, mask=cols < v_shard, other=-float("inf")
    ).to(tl.float32)
    v, i = tl.max(x, axis=0, return_indices=True, return_indices_tie_break_left=True)
    hi_w = _orderable_hi(v).to(tl.int64) & _LO
    lo_w = (_LO - (i.to(tl.int64) + vocab_offset)) & _LO
    pkt_lo = (tag | lo_w.to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True)
    pkt_hi = (tag | hi_w.to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True)

    # 2. To the t ranks of the row's group, as two LL packets each.
    owner = row // padded
    r = row - owner * padded
    ar_n = tl.arange(0, NRANKS)
    off = slot + (rank * SLOT_ROWS + r) * 2
    for j in tl.static_range(T):
        dst = (
            tl.sum(tl.where(ar_n == owner * T + j, pv, 0))
            .to(tl.uint64)
            .to(tl.pointer_type(tl.int64))
        )
        tl.store(dst + off, pkt_lo)
        tl.store(dst + off + 1, pkt_hi)

    # 3. This rank's group's rows: every rank's key, then the maximum.
    if row < padded:
        mine = tl.sum(tl.where(ar_n == rank, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
        offs = slot + (ar_n * SLOT_ROWS + row) * 2
        got_lo = tl.load(mine + offs, volatile=True)
        got_hi = tl.load(mine + offs + 1, volatile=True)
        stale = ((got_lo >> 32).to(tl.int32) != epoch) | ((got_hi >> 32).to(tl.int32) != epoch)
        waiting = tl.sum(stale.to(tl.int32))
        while waiting > 0:
            got_lo = tl.load(mine + offs, volatile=True)
            got_hi = tl.load(mine + offs + 1, volatile=True)
            stale = ((got_lo >> 32).to(tl.int32) != epoch) | ((got_hi >> 32).to(tl.int32) != epoch)
            waiting = tl.sum(stale.to(tl.int32))
        keys = ((got_hi & _LO) << 32) | (got_lo & _LO)
        kmax = tl.max(keys, axis=0)
        tl.store(tok_out_ptr + row, (_LO - (kmax & _LO)).to(tl.int32))

    # 4. The last program advances the epoch (every program read it above). Epoch 0 is never used: zeroed buffers
    # hold epoch-0 packets.
    ticket = tl.atomic_add(state_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == num_rows - 1:
        nxt = epoch + 1
        nxt = tl.where(nxt == 0, 2, nxt)
        tl.store(state_ptr, nxt)
        tl.store(state_ptr + 1, 0)


class GroupDraftArgmax:
    """Greedy draft tokens of a group draft head's vocabulary-sliced logits, one launch per draft pass (see the module
    docstring). Collective over the world: every rank builds it at the same point and makes the same calls in order."""

    def __init__(self, rank: int, nranks: int, t: int, buffers: PeerBuffers):
        if (
            nranks & (nranks - 1)
            or t < 1
            or nranks % t
            or len(buffers.peer_ptrs) != nranks
            or not 0 <= rank < nranks
        ):
            raise ValueError(f"unsupported group: rank {rank} of {nranks}, groups of {t}")
        self.rank = rank
        self.nranks = nranks
        self.t = t
        self.groups = nranks // t
        device = torch.device("cuda", torch.cuda.current_device())
        self._peers = torch.tensor(list(buffers.peer_ptrs), dtype=torch.int64, device=device)
        # Zero-filled receive buffers carry epoch 0, so the first launch's epoch is 1.
        self._state = torch.tensor([1, 0], dtype=torch.int32, device=device)
        self._buffers = buffers
        self._pdl = get_env_enable_pdl()

    @staticmethod
    def buffer_bytes(nranks: int) -> int:
        """One rank's receive buffer: two slots of ``nranks x MAX_ROWS_PER_GROUP`` keys, two 8-byte packets each."""
        return 2 * nranks * MAX_ROWS_PER_GROUP * 2 * 8

    @property
    def transport(self) -> str:
        return self._buffers.transport.value

    def supports(self, logits: torch.Tensor, padded: int) -> bool:
        if not (logits.is_cuda and logits.dim() == 2 and logits.stride(-1) == 1):
            return False
        m, v_shard = logits.shape
        return (
            1 <= padded <= MAX_ROWS_PER_GROUP
            and m == self.groups * padded
            and m <= MAX_PROGRAMS
            and 1 <= v_shard <= MAX_BLOCK_V
            and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )

    def argmax(
        self,
        logits: torch.Tensor,
        padded: int,
        vocab_offset: int,
        out: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Tokens (int32 [P]) of this rank's group's padded rows from this rank's vocabulary slice ``logits``
        [groups * P, V_slice] whose first column is vocabulary row ``vocab_offset``; None when the shape is not taken
        (then no rank launches: the shapes agree across the world)."""
        if not self.supports(logits, padded):
            return None
        m, v_shard = logits.shape
        if out is None:
            out = torch.empty(padded, dtype=torch.int32, device=logits.device)
        _group_draft_argmax_kernel[(m,)](
            logits,
            logits.stride(0),
            v_shard,
            out,
            self._state,
            self._peers,
            padded,
            m,
            self.rank,
            vocab_offset,
            NRANKS=self.nranks,
            T=self.t,
            SLOT_ROWS=MAX_ROWS_PER_GROUP,
            BLOCK_V=max(16, triton.next_power_of_2(v_shard)),
            WAIT=self._pdl,
            num_warps=4,
            launch_pdl=self._pdl,
        )
        return out


def create_group_draft_argmax(mapping, t: int) -> Optional[GroupDraftArgmax]:
    """The exchange over ``mapping``'s world in groups of ``t`` (collective), or None without peer memory."""
    buffers = PeerBuffers.create(mapping, GroupDraftArgmax.buffer_bytes(mapping.tp_size))
    if buffers is None:
        return None
    return GroupDraftArgmax(mapping.tp_rank, mapping.tp_size, t, buffers)


__all__ = ["GroupDraftArgmax", "create_group_draft_argmax", "MAX_ROWS_PER_GROUP"]
