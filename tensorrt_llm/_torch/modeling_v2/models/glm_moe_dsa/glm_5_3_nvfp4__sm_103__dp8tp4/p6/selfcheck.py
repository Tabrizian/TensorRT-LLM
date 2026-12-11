# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P6 combine self-check (``modeling._P6_SELFCHECK``, measurement only; never on in a timed arm).

At P6's arming every EP rank runs the chain on random MoE inputs through this engine's transport, router and expert
weights (the first P6 layer's), at 2 / 4 / 6 / 7 / 9 / 11 / 13 / 14 tokens per rank (the group rows 7-56 of B1-B8 over
TP4) and one mixed step (1-14 tokens per rank), and checks the configured combine against the base tail's arithmetic:

- every rank's GEMM2 rows and permute map of the call are gathered over the EP group, and the token's plane
  ``[t, k] = FC2 row of (this rank, t, k)`` is rebuilt from the owners' copies (each valid (t, k) has exactly one
  owner);
- the base row-slice tail (``topk_reduce_add_rmsnorm``, top-k K) runs on that plane, with zero shared / residual (its
  residual output is then the routed row) and with random shared / residual / the layer's next norm weight;
- the P6 path's tail (top-k 1, weight 1) runs on the chain's routed rows with the same shared / residual;
- routed rows and both tail outputs are compared bit for bit, and the Lamport invariants are read after the round: this
  rank's landing rows re-armed (0xFF bytes) and its source mask cleared.

For context the same inputs then run through finPush (the other combine), whose routed rows are compared with the same
reference (and its GEMM2 rows with the first call's). Results are summed over the EP group and printed on rank 0.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

SIZES = (2, 4, 6, 7, 9, 11, 13, 14)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _cases(rank: int):
    for T in SIZES:
        yield f"T={T}", T, T
    # the mixed step: ranks at different widths, 1..14 (rank 11 mod 14 at 14), padding rows on some ranks
    yield "mixed", 14, 1 + (rank * 5) % 14


def run(state, layer, be) -> bool:
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels.megamoe.dsv4_route_quant import (  # noqa: E501
        dsv4_route_nvfp4_quant,
    )

    from ...glm_5_3_nvfp4__sm_103__dp8tp4_base.topk_reduce_add_rmsnorm import (
        topk_reduce_add_rmsnorm,
    )

    pg = be.ep_process_group
    rank, ep = int(be.ep_rank), int(be.ep_size)
    E, K, H = int(be.num_experts), int(be.routing_method.top_k), int(be.hidden_size)
    dev = state.counters.device
    lay = state.lay
    ws = state.comm.workspace
    mlp = layer.mlp
    norm = layer.next_layer_layernorm
    eps = float(norm.variance_epsilon)
    configured = state.combine
    other_name = "finpush" if configured == "rows" else "rows"
    per_rank = E // ep
    ok_all = True
    lines = []
    for ci, (name, T, n) in enumerate(_cases(rank)):
        g = torch.Generator(device=dev)
        g.manual_seed(7919 * (ci + 1) + rank)
        x = (torch.randn((n, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        logits = mlp.gate(x)
        ids, w, x_fp4, x_sf, _ = dsv4_route_nvfp4_quant(
            logits,
            be.routing_method.e_score_correction_bias,
            x,
            be.fc31_input_scale,
            K,
            be._routed_scaling_factor(),
            torch.float32,
            sigmoid=be._route_sigmoid,
            live_bound=None,
        )
        if name == "mixed" and n > 1 and rank % 3 == 0:
            ids[-1] = -1  # a padding row (the attention-DP dummy / graph padding): no expert
        cap: dict = {}
        state.combine = configured
        routed = state.forward(
            layer._p6_weights, layer._p6_beta, x_fp4, x_sf, ids, w, T, capture=cap
        )
        state.join()
        torch.cuda.synchronize()
        # Lamport invariants after the round (every rank's kernel of this round has ended once the gather below ends)
        g2 = cap["gemm2"][:, :H].contiguous()
        p_local = torch.tensor([g2.shape[0]], device=dev, dtype=torch.int64)
        dist.all_reduce(p_local, op=dist.ReduceOp.MAX, group=pg)
        pmax = int(p_local.item())
        g2p = torch.zeros((pmax, H), dtype=torch.bfloat16, device=dev)
        g2p[: g2.shape[0]] = g2
        all_g2 = [torch.empty_like(g2p) for _ in range(ep)]
        dist.all_gather(all_g2, g2p, group=pg)
        all_e2p = [torch.empty_like(cap["e2p"]) for _ in range(ep)]
        dist.all_gather(all_e2p, cap["e2p"].contiguous(), group=pg)
        region = ws[rank, lay.combine : lay.combine + lay.combine_rows * H * 2]
        not_armed = int((region != 0xFF).sum().item())
        mask = ws[rank, lay.mask : lay.mask + 8 * T].view(torch.int64)
        mask_set = int((mask != 0).sum().item())
        # the plane from the owners' copies
        plane = torch.zeros((n, K, H), dtype=torch.bfloat16, device=dev)
        owners = torch.zeros((n, K), dtype=torch.int32, device=dev)
        for o in range(ep):
            sub = all_e2p[o][rank * T : rank * T + n]
            m = sub >= 0
            if bool(m.any()):
                plane[m] = all_g2[o][sub[m].long()]
                owners += m.to(torch.int32)
        valid = (ids >= 0) & (ids < E)
        owner_bad = int((owners != valid.to(torch.int32)).sum().item())
        # base arithmetic on the copies, and the P6 tail on the chain's routed rows
        zs, zr = (
            torch.zeros((n, H), dtype=torch.bfloat16, device=dev),
            torch.zeros((n, H), dtype=torch.bfloat16, device=dev),
        )
        ones_w = torch.ones((H,), dtype=torch.bfloat16, device=dev)
        topk_reduce_add_rmsnorm(plane, ids, w, E, zs, zr, ones_w, eps, enable_pdl=False)
        routed_ref = zr
        sh = (torch.randn((n, H), generator=g, device=dev) * 0.3).to(torch.bfloat16)
        res = torch.randn((n, H), generator=g, device=dev).to(torch.bfloat16)
        s1, r1, s2, r2 = sh.clone(), res.clone(), sh.clone(), res.clone()
        topk_reduce_add_rmsnorm(plane, ids, w, E, s1, r1, norm.weight, eps, enable_pdl=False)
        one_idx = torch.zeros((n, 1), dtype=torch.int32, device=dev)
        one_w = torch.ones((n, 1), dtype=torch.float32, device=dev)
        topk_reduce_add_rmsnorm(
            routed.view(n, 1, H).contiguous(),
            one_idx,
            one_w,
            1,
            s2,
            r2,
            norm.weight,
            eps,
            enable_pdl=False,
        )
        routed_bad = int((_bits(routed) != _bits(routed_ref)).sum().item())
        out_bad = int((_bits(s1) != _bits(s2)).sum().item() + (_bits(r1) != _bits(r2)).sum().item())
        # context: finPush on the same inputs against the same reference
        cap2: dict = {}
        state.combine = other_name
        other = state.forward(
            layer._p6_weights, layer._p6_beta, x_fp4, x_sf, ids, w, T, capture=cap2
        )
        state.join()
        torch.cuda.synchronize()
        state.combine = configured
        other_bad = int((_bits(other) != _bits(routed_ref)).sum().item())
        g2_repeat_bad = int((_bits(cap2["gemm2"][:, :H]) != _bits(g2)).sum().item())
        dist.barrier(
            group=pg
        )  # every rank's second round has ended: both protocols' rows (src * T + t, t * K + k)
        not_armed2 = int(
            (ws[rank, lay.combine : lay.combine + lay.combine_rows * H * 2] != 0xFF).sum().item()
        )
        # routing mix: distinct target ranks per token
        owner_rank = torch.where(valid, ids // per_rank, torch.full_like(ids, -1))
        distinct = torch.tensor(
            [sum(len(set(r) - {-1}) for r in owner_rank.tolist()), int(valid.any(1).sum().item())],
            device=dev,
            dtype=torch.int64,
        )
        stats = torch.tensor(
            [
                routed_bad,
                out_bad,
                owner_bad,
                not_armed + not_armed2,
                mask_set,
                n * H,
                other_bad,
                g2_repeat_bad,
                n,
            ],
            device=dev,
            dtype=torch.int64,
        )
        dist.all_reduce(stats, group=pg)
        dist.all_reduce(distinct, group=pg)
        nmin = torch.tensor([n], device=dev)
        nmax = torch.tensor([n], device=dev)
        dist.all_reduce(nmin, op=dist.ReduceOp.MIN, group=pg)
        dist.all_reduce(nmax, op=dist.ReduceOp.MAX, group=pg)
        rb, ob, owb, na, ms, el, xb, gb, rows = (int(v) for v in stats.tolist())
        case_ok = rb == 0 and ob == 0 and owb == 0 and na == 0 and ms == 0
        ok_all &= case_ok
        lo, hi = int(nmin.item()), int(nmax.item())
        targets = distinct[0].item() / max(1, distinct[1].item())
        pct = 100.0 * xb / max(1, el)
        lines.append(
            f"[P6] selfcheck {name}: T {T}, {rows} rows on {ep} ranks ({lo}-{hi} per rank), {targets:.2f} target "
            f"ranks per token; combine {configured}: routed {rb} / {el} elements != base tail arithmetic, tail "
            f"outputs {ob} / {2 * el}, owner map {owb} bad, landing rows not re-armed {na} B, masks left set {ms}; "
            f"{other_name} on the same inputs: routed {xb} / {el} differ ({pct:.1f} %), its GEMM2 rows {gb} differ "
            f"from the first call's -> {'PASS' if case_ok else 'FAIL'}"
        )
    if rank == 0:
        for line in lines:
            print(line, flush=True)
        print(
            f"[P6] selfcheck {'PASS' if ok_all else 'FAIL'}: combine {configured} vs the base tail's arithmetic on "
            f"copies of the same FC2 rows, {ep} ranks, {len(lines)} cases",
            flush=True,
        )
    dist.barrier(group=pg)
    return ok_all
