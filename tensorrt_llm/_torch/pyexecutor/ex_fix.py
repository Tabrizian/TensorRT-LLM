# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EX bench-only helpers for the RT (run-like turnover) bench; inert unless their env is set.

``TLLM_EX_KVFILL=1``: at every overlap-loop entry, fill this rank's whole KV pool (every layer's latent buffer and
every full-indexer layer's indexer-K buffer, target and draft managers) with plausible FP8 content, as the layer
bench (d32/lab/layerbench/lb_attn.py fill_kv) does: latent bytes N(0, 1) in e4m3, indexer keys N(0, 64) in e4m3 with
FP32 scales ~ U(0.75, 1.25) / 448 per token. In the gen-only benchmark mode no context server writes the prompt's KV,
so without this the decode step reads whatever the pool held (zeros at first): the indexer's top-k then sees tied
scores and the step runs ~2x the run's (RT g5 first boot, 35 ms vs ~16.5). One random block is generated per buffer
shape and tiled along the page dimension, so the fill costs a few seconds per rank. Timing-only: no request in the
gen-only mode has a real KV anyway.

``TLLM_EX_GENONLY_NOWAIT=1`` (gen-only benchmark mode only): skip the coordinator's synchronous admission readiness
wait. In the gen-only mode ``uses_async_gen_transfer()`` is False, so ``receive_gen_init`` calls
``_wait_gen_receive_ready``, which blocks the owner rank's host until the forward in flight ends (RT g5 first boot:
28.6 ms on every admission pass, the fleet's GPU idle 3.9 ms after it). The served decode role runs the asynchronous
path (readiness fences polled, no host wait), and the gen-only mode writes no KV, so the wait only guards writes
that never happen. Bench-only.

``TLLM_EX_KVFILL_ON_DECODE=1`` (gap E, D8 content control): fill the pool as above each time this rank's batch turns
from prefill to pure decode, i.e. after a resident bench's real prefill wrote its prompts' KV. The resident bench then
decodes over the same synthetic KV content as the gen-only bench, so the two differ in the serving path only. Timing
only: the decoded tokens are meaningless.
"""

import os
import time

import torch

from tensorrt_llm.logger import logger


def _block_like(buf_u8, rows, gen, kind, tpb=64):
    shape = (rows,) + tuple(buf_u8.shape[1:])
    if kind == "latent":
        v = torch.randn(shape, device=buf_u8.device, generator=gen)
        return v.clamp_(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    # indexer K page: tpb x 128 e4m3 values, then tpb fp32 scales
    flat = torch.empty((rows, buf_u8[0].numel()), dtype=torch.uint8, device=buf_u8.device)
    v = torch.randn((rows, tpb * 128), device=buf_u8.device, generator=gen) * 64.0
    flat[:, : tpb * 128].copy_(v.clamp_(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8))
    sc = torch.rand((rows, tpb), device=buf_u8.device, generator=gen) * 0.5 + 0.75
    flat[:, tpb * 128 : tpb * 132].copy_(
        (sc / 448.0).contiguous().view(torch.uint8).view(rows, tpb * 4)
    )
    return flat.view(shape)


def _tile(buf_u8, block):
    n0, per = buf_u8.shape[0], block.shape[0]
    for a in range(0, n0, per):
        k = min(per, n0 - a)
        buf_u8[a : a + k].copy_(block[:k])


def _fill_manager(mgr, gen, tag, report):
    if mgr is None:
        return
    tpb = int(getattr(mgr, "tokens_per_block", 64))
    for i in range(0, 128):
        try:
            buf = mgr.get_buffers(i)
        except Exception:  # noqa: BLE001 - not a layer of this manager
            buf = None
        if buf is not None:
            u8 = buf.view(torch.uint8)
            rows = max(1, min(u8.shape[0], (1 << 24) // max(1, u8[0].numel())))
            _tile(u8, _block_like(u8, rows, gen, "latent"))
            report.append((tag, "lat", i, tuple(buf.shape)))
        try:
            ib = mgr.get_indexer_k_cache_buffers(i)
        except Exception:  # noqa: BLE001 - not a full-indexer layer
            ib = None
        if ib is not None:
            pages = ib.shape[0]
            u8 = ib.reshape(pages, -1).view(torch.uint8)
            rows = max(1, min(pages, (1 << 24) // max(1, u8[0].numel())))
            _tile(u8, _block_like(u8, rows, gen, "idx", tpb))
            report.append((tag, "idx", i, tuple(ib.shape)))


def genonly_nowait(executor) -> None:
    if (
        os.environ.get("TLLM_EX_GENONLY_NOWAIT") != "1"
        or os.environ.get("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY") != "1"
    ):
        return
    coord = getattr(executor, "disagg", None)
    if coord is None or not hasattr(coord, "_wait_gen_receive_ready"):
        logger.warning("[ex_fix] genonly_nowait: no coordinator wait to skip")
        return
    if getattr(coord, "_ex_nowait", False):
        return
    coord._wait_gen_receive_ready = lambda requests: None
    coord._ex_nowait = True
    logger.info(f"[ex_fix] genonly_nowait on rank {getattr(executor.dist, 'rank', 0)}")


def install(executor) -> None:
    genonly_nowait(executor)
    kv_fill(executor)
    kv_fill_on_decode(executor)


def kv_fill_on_decode(executor) -> None:
    if os.environ.get("TLLM_EX_KVFILL_ON_DECODE") != "1" or getattr(
        executor, "_ex_fill_wrapped", False
    ):
        return
    inner = executor._forward_step
    state = {"had_ctx": False, "fills": 0}

    def _forward_step(scheduled_requests, *args, **kwargs):
        n_ctx = len(getattr(scheduled_requests, "context_requests", ()) or ())
        n_gen = len(getattr(scheduled_requests, "generation_requests", ()) or ())
        if n_ctx:
            state["had_ctx"] = True
        elif n_gen and state["had_ctx"] and not getattr(executor, "is_warmup", False):
            state["had_ctx"] = False
            state["fills"] += 1
            os.environ["TLLM_EX_KVFILL"] = "1"
            kv_fill(executor)
            logger.info(
                f"[ex_fix] kv_fill_on_decode rank {getattr(executor.dist, 'rank', 0)} fill {state['fills']}"
            )
        return inner(scheduled_requests, *args, **kwargs)

    executor._forward_step = _forward_step
    executor._ex_fill_wrapped = True


def kv_fill(executor) -> None:
    if os.environ.get("TLLM_EX_KVFILL") != "1":
        return
    t = time.time()
    report = []
    try:
        gen = torch.Generator(device="cuda").manual_seed(
            4242 + int(getattr(executor.dist, "rank", 0))
        )
        with torch.no_grad():
            _fill_manager(getattr(executor, "kv_cache_manager", None), gen, "target", report)
            _fill_manager(getattr(executor, "draft_kv_cache_manager", None), gen, "draft", report)
        torch.cuda.synchronize()
        logger.info(
            f"[ex_fix] kv_fill rank {getattr(executor.dist, 'rank', 0)}: {len(report)} buffers in "
            f"{time.time() - t:.1f} s; first {report[:2]} last {report[-2:]}"
        )
    except Exception as exc:  # noqa: BLE001 - bench helper: report, never raise into the executor
        logger.warning(f"[ex_fix] kv_fill failed: {type(exc).__name__}: {exc}")
