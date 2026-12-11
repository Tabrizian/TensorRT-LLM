# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Per-pass host / GPU tracer of the overlap executor loop (diagnostic, off unless set).

``TLLM_AD_TRACE_DIR=<dir>`` makes every rank write one fixed-size record per
executor pass to ``<dir>/r<rank>.bin`` (header ``<dir>/r<rank>.json``):

* inclusive host time and call count of the loop's main methods, of the
  request broadcaster, attention-DP router, disaggregated transfer
  coordinator, KV cache manager and of every host collective of ``dist``;
* the loop's stage marks (``_stage_mark``), the time to the first CUDA graph
  replay and the time blocked on the previous step's sampler event;
* admissions, landings, terminations and their prompt tokens;
* GPU timestamps of the step boundaries (CUDA events at the forward-step
  entry, at the graph replay and after sampling), from which the reader gets
  the GPU idle gap before each replay and the device cycle per pass;
* process-wide host pauses inside the pass: Python garbage collection (all
  generations and generation 2 alone, from ``gc.callbacks``; any thread's
  collection stops the executor thread too) and time inside
  ``logging.StreamHandler.emit`` (the iteration log's stdout writes, which
  block when the pipe to the job's log is full);
* the loop thread's own CPU time and its involuntary / voluntary context
  switches and page faults over the pass (``getrusage(RUSAGE_THREAD)``): wall
  time without CPU time is time the thread was not running (preempted,
  blocked or faulting), not Python work.

Records carry the executor iteration counter, which every attention-DP rank
advances in lockstep, so ranks are joined by iteration. The tracer never
raises into the executor: on any internal error it switches itself off.
"""

import json
import os
import queue
import resource
import struct
import threading
import time
from array import array
from collections import deque

import torch

from tensorrt_llm.logger import logger

_STAGES = (
    "schedule",
    "pre_forward",
    "forward",
    "update_requests",
    "send_kv",
    "first_tok_enqueue",
    "update_prev",
    "sample",
    "process_prev",
    "tail",
)

# (attribute path from the executor, method, label)
_EXECUTOR_METHODS = (
    "_fetch_and_activate_new_requests",
    "_fetch_new_requests",
    "_fetch_and_enqueue_requests",
    "_pop_from_waiting_queue",
    "_schedule",
    "_pad_attention_dp_dummy_request",
    "_prepare_disagg_gen_resources",
    "_prepare_disagg_gen_transmission_complete",
    "_handle_first_token_response",
    "_forward_step",
    "_flush_staged_responses",
    "_update_requests",
    "_send_kv_async",
    "_flush_pending_transfer_responses",
    "_sample_async",
    "_update_request_states",
    "_process_previous_batch",
    "_handle_responses",
    "_enqueue_responses",
    "_do_terminate_request",
    "_flush_iter_stats_synced",
    "_wait_for_model_engine_input_copy",
    "_commit_kv_cache_stats",
    "_emit_first_token_responses",
    "_update_generation_requests_that_will_complete_next_iteration",
)
_OBJECT_METHODS = (
    ("request_broadcaster", ("broadcast", "deliver_prompts")),
    ("adp_router", ("gather_all_rank_states", "pop_requests", "route_requests")),
    (
        "disagg",
        (
            "handle_errors_synced",
            "start_deferred_gen_receives",
            "prepare_context_schedulable",
            "poll_gen_transfers",
            "check_transfer_timeouts",
            "admit",
            "receive_gen_init",
            "poll_progress_when_idle",
            "completed_gen_receives",
            "handle_timeouts_synced",
            "reap_gen_receives",
            "send_completed_context",
        ),
    ),
    ("kv_cache_manager", ("flush_deferred_closes", "free_resources")),
    ("resource_manager", ("prepare_resources", "free_resources", "update_resources")),
)
_DIST_WORDS = ("allgather", "gather", "broadcast", "allreduce", "barrier", "bcast", "send", "recv")

_FIXED = (
    "iter",
    "busy",
    "arm",
    "wall_ms",
    "launch_ms",
    "launch_dist_ms",
    "wait_ms",
    "waitend_ms",
    "n_active",
    "n_sched",
    "n_dummy",
    "n_xfer",
    "kv_ktok",
    "n_fetch",
    "n_adm",
    "adm_ktok",
    "n_land",
    "n_term",
    "term_ktok",
    "gpu_lag",
    "gap_ms",
    "gapf_ms",
    "cyc_ms",
    "fwd_ms",
    "grf_ms",
    "replays",
    "gc_ms",
    "gc2_ms",
    "n_gc2",
    "log_ms",
    "n_log",
    "cpu_ms",
    "n_ivcsw",
    "n_vcsw",
    "n_minflt",
    "n_majflt",
)
_FLUSH_EVERY = 256


def _thread_rusage():
    """(CPU seconds, involuntary switches, voluntary switches, minor faults, major faults) of the calling thread."""
    try:
        r = resource.getrusage(resource.RUSAGE_THREAD)
    except (AttributeError, OSError, ValueError):
        return None
    return (r.ru_utime + r.ru_stime, r.ru_nivcsw, r.ru_nvcsw, r.ru_minflt, r.ru_majflt)


# The tracer whose current record the process-wide probes (GC callback, log emit) charge; set at install.
_ACTIVE = None
_PROBES_INSTALLED = False


def _install_host_probes() -> None:
    """GC pauses and log-emit time charged to the active tracer's current pass (installed once per process)."""
    global _PROBES_INSTALLED
    if _PROBES_INSTALLED:
        return
    _PROBES_INSTALLED = True
    import gc
    import logging

    state = {"t": None}

    def gc_cb(phase, info):
        tr = _ACTIVE
        if phase == "start":
            state["t"] = time.perf_counter()
            return
        t, state["t"] = state["t"], None
        if t is None or tr is None or not tr.on or tr.cur is None:
            return
        d = (time.perf_counter() - t) * 1e3
        try:
            tr._add("gc_ms", d)
            if info.get("generation") == 2:
                tr._add("gc2_ms", d)
                tr._add("n_gc2", 1)
        except Exception:  # noqa: BLE001 - the record may be swapped by the loop thread
            pass

    gc.callbacks.append(gc_cb)
    orig = logging.StreamHandler.emit

    def emit(handler, record, _orig=orig):
        t = time.perf_counter()
        try:
            return _orig(handler, record)
        finally:
            tr = _ACTIVE
            try:
                if tr is not None and tr.on and tr.cur is not None:
                    tr._add("log_ms", (time.perf_counter() - t) * 1e3)
                    tr._add("n_log", 1)
            except Exception:  # noqa: BLE001 - never let the probe break logging
                pass

    logging.StreamHandler.emit = emit


def _prompt_len(request) -> int:
    for name in ("py_orig_prompt_len", "prompt_len", "orig_prompt_len"):
        value = getattr(request, name, None)
        if isinstance(value, int):
            return value
    return 0


class _Tracer:
    def __init__(self, executor, out_dir: str):
        self.ex = executor
        self.on = True
        self.main_thread = threading.get_ident()
        self.rank = int(getattr(executor.dist, "rank", 0))
        self.labels = []
        self.slot = {}
        self.cur = None
        self.t_pass = 0.0
        self.t_mark = 0.0
        self.t0_wall = 0.0
        self.pass_events = None
        self.pending = deque()
        self.event_pool = []
        self.buf = bytearray()
        self.n_buf = 0
        self.q = queue.Queue()
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"r{self.rank:03d}.bin")
        self.frozen = False
        self._wrap_all()
        self.frozen = True
        self.fields = list(_FIXED) + [f"st_{s}" for s in _STAGES]
        for label in self.labels:
            self.fields += [f"t_{label}", f"c_{label}"]
        self.idx = {name: i for i, name in enumerate(self.fields)}
        self.dist_t = [self.idx[f"t_{label}"] for label in self.labels if label.startswith("dist.")]
        self.rec_fmt_bytes = 8 + 4 * len(self.fields)
        with open(os.path.join(out_dir, f"r{self.rank:03d}.json"), "w") as f:
            json.dump(
                {
                    "rank": self.rank,
                    "fields": self.fields,
                    "record_bytes": self.rec_fmt_bytes,
                    "layout": "<d t0_wall then float32 fields",
                    "host": os.uname().nodename,
                    "pid": os.getpid(),
                    "start": time.time(),
                },
                f,
            )
        open(self.path, "wb").close()
        self.writer = threading.Thread(target=self._write_loop, name="ad_trace_writer", daemon=True)
        self.writer.start()
        logger.info(
            f"[ad_trace] rank {self.rank}: {len(self.labels)} timed "
            f"methods, {len(self.fields)} fields -> {self.path}"
        )

    # -- wrapping -----------------------------------------------------------

    def _label(self, label: str) -> int:
        if label not in self.slot:
            self.slot[label] = len(self.labels)
            self.labels.append(label)
        return self.slot[label]

    def _wrap(self, obj, name: str, label: str, after=None, before=None):
        orig = getattr(obj, name, None)
        if orig is None or not callable(orig) or getattr(orig, "_ad_wrapped", False):
            return False
        if self.frozen and label not in self.slot:
            return False  # a method the first install did not see has no field
        self._label(label)
        tracer = self

        def wrapper(*args, **kwargs):
            if not tracer.on or tracer.cur is None or threading.get_ident() != tracer.main_thread:
                return orig(*args, **kwargs)
            if before is not None:
                tracer._safe(before, args, kwargs)
            t = time.perf_counter()
            try:
                result = orig(*args, **kwargs)
            finally:
                dt = time.perf_counter() - t
                cur = tracer.cur
                if cur is not None:
                    i = tracer.idx_t[label]
                    cur[i] += dt * 1e3
                    cur[i + 1] += 1.0
            if after is not None:
                tracer._safe(after, args, kwargs, result)
            return result

        wrapper._ad_wrapped = True
        try:
            setattr(obj, name, wrapper)
        except Exception:  # noqa: BLE001 - slots / properties: not timed
            return False
        return True

    def rewrap(self) -> None:
        """At every overlap-loop entry: the executor may have rebuilt its components (the serving phase replaces
        the profiling phase's resources) and runs the loop on a new thread. Wrap what is not wrapped yet."""
        self.main_thread = threading.get_ident()
        self._idx_t = None
        # The iteration counter restarts with the loop: drop the previous loop's step events.
        self.pending.clear()
        try:
            self._wrap_all()
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)
        logger.info(f"[ad_trace] rank {self.rank}: loop entry, thread {self.main_thread}")

    def _safe(self, fn, *args):
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - the tracer must not raise
            self._disable(exc)

    def _disable(self, exc) -> None:
        if self.on:
            self.on = False
            logger.warning(f"[ad_trace] rank {self.rank} off: {type(exc).__name__}: {exc}")

    def _wrap_all(self) -> None:
        ex = self.ex
        for name in _EXECUTOR_METHODS:
            after = before = None
            if name == "_fetch_and_activate_new_requests":
                after = self._after_fetch
            elif name == "_do_terminate_request":
                before = self._before_terminate
            elif name == "_forward_step":
                before = self._before_forward
            elif name == "_sample_async":
                after = self._after_sample
            elif name == "_update_requests":
                before = self._before_update
            self._wrap(ex, name, name.lstrip("_"), after=after, before=before)
        for attr, names in _OBJECT_METHODS:
            obj = getattr(ex, attr, None)
            if obj is None:
                continue
            for name in names:
                after = None
                if attr == "disagg" and name == "receive_gen_init":
                    after = self._after_receive
                elif attr == "disagg" and name == "completed_gen_receives":
                    after = self._after_completed
                self._wrap(obj, name, f"{attr}.{name}", after=after)
        kv_pool = getattr(getattr(ex, "kv_cache_manager", None), "kv_pool", None)
        if kv_pool is not None:
            self._wrap(kv_pool, "poll", "kv_pool.poll")
        dist = getattr(ex, "dist", None)
        if dist is not None:
            for name in sorted(dir(type(dist))):
                if name.startswith("_") or not any(w in name for w in _DIST_WORDS):
                    continue
                if isinstance(getattr(type(dist), name, None), property):
                    continue
                self._wrap(dist, name, f"dist.{name}")
        runner = getattr(getattr(ex, "model_engine", None), "cuda_graph_runner", None)
        if runner is not None:
            self._wrap(
                runner,
                "replay",
                "graph.replay",
                before=self._before_replay,
                after=self._after_replay,
            )

    # -- per-call hooks -----------------------------------------------------

    def _add(self, field: str, value: float) -> None:
        self.cur[self.idx[field]] += value

    def _after_fetch(self, args, kwargs, result) -> None:
        self._add("n_fetch", len(result) if result is not None else 0)

    def _before_terminate(self, args, kwargs) -> None:
        request = args[0] if args else kwargs.get("request")
        if getattr(request, "is_attention_dp_dummy", False) or getattr(request, "is_dummy", False):
            return  # the attention-DP padding dummy terminates on every pass it runs
        self._add("n_term", 1)
        self._add("term_ktok", _prompt_len(request) / 1e3)

    def _after_receive(self, args, kwargs, result) -> None:
        admitted = args[0] if args else kwargs.get("admitted", [])
        admitted = admitted or []
        self._add("n_adm", len(admitted))
        self._add("adm_ktok", sum(_prompt_len(r) for r in admitted) / 1e3)

    def _after_completed(self, args, kwargs, result) -> None:
        self._add("n_land", len(result) if result else 0)

    def _event(self):
        if self.event_pool:
            return self.event_pool.pop()
        return torch.cuda.Event(enable_timing=True)

    def _before_forward(self, args, kwargs) -> None:
        if self.pass_events is not None and self.pass_events[1] is None:
            ev = self._event()
            ev.record()
            self.pass_events[1] = ev

    def _before_replay(self, args, kwargs) -> None:
        self._add("replays", 1)
        if self.pass_events is not None and self.pass_events[2] is None:
            ev = self._event()
            ev.record()
            self.pass_events[2] = ev
            cur = self.cur
            cur[self.idx["launch_ms"]] = (time.perf_counter() - self.t_pass) * 1e3
            cur[self.idx["launch_dist_ms"]] = sum(cur[i] for i in self.dist_t)

    def _after_replay(self, args, kwargs, result) -> None:
        # GPU time of the graph's end on this rank (the replay is enqueued; the event follows it).
        if self.pass_events is not None and self.pass_events[4] is None:
            ev = self._event()
            ev.record()
            self.pass_events[4] = ev

    def _after_sample(self, args, kwargs, result) -> None:
        if self.pass_events is not None and self.pass_events[3] is None:
            ev = self._event()
            ev.record()
            self.pass_events[3] = ev

    def _before_update(self, args, kwargs) -> None:
        sample_state = args[0] if args else kwargs.get("sample_state")
        event = getattr(sample_state, "sampler_event", None)
        sync = getattr(event, "synchronize", None)
        if sync is None:
            return
        t = time.perf_counter()
        sync()
        now = time.perf_counter()
        self._add("wait_ms", (now - t) * 1e3)
        self.cur[self.idx["waitend_ms"]] = (now - self.t_pass) * 1e3

    # -- pass boundaries ----------------------------------------------------

    def stage_begin(self) -> None:
        if not self.on:
            return
        self.main_thread = threading.get_ident()
        try:
            if self.cur is not None:
                # A pass that left the loop body early (retry / continue).
                self._finish(busy=-1.0)
            self.cur = array("f", bytes(4 * len(self.fields)))
            self.t_pass = self.t_mark = time.perf_counter()
            self.t0_wall = time.time()
            self.ru0 = _thread_rusage()
            self.pass_events = [self.ex.iter_counter, None, None, None, None]
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    def stage_mark(self, name: str) -> None:
        if not self.on or self.cur is None:
            return
        now = time.perf_counter()
        i = self.idx.get(f"st_{name}")
        if i is not None:
            self.cur[i] += (now - self.t_mark) * 1e3
        self.t_mark = now

    def stage_end(self, busy: bool) -> None:
        if not self.on or self.cur is None:
            return
        try:
            self._finish(busy=1.0 if busy else 0.0)
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    def _finish(self, busy: float) -> None:
        ex = self.ex
        cur = self.cur
        idx = self.idx
        cur[idx["iter"]] = float(self.pass_events[0])
        cur[idx["busy"]] = busy
        cur[idx["arm"]] = float(getattr(ex, "_ad_arm", 0))
        cur[idx["wall_ms"]] = (time.perf_counter() - self.t_pass) * 1e3
        ru0, ru1 = getattr(self, "ru0", None), _thread_rusage()
        if ru0 is not None and ru1 is not None:
            cur[idx["cpu_ms"]] = (ru1[0] - ru0[0]) * 1e3
            cur[idx["n_ivcsw"]] = float(ru1[1] - ru0[1])
            cur[idx["n_vcsw"]] = float(ru1[2] - ru0[2])
            cur[idx["n_minflt"]] = float(ru1[3] - ru0[3])
            cur[idx["n_majflt"]] = float(ru1[4] - ru0[4])
        cur[idx["n_active"]] = float(len(ex.active_requests))
        cur[idx["n_sched"]] = float(getattr(ex, "num_scheduled_requests", 0))
        cur[idx["n_dummy"]] = float(getattr(ex, "num_dummy_requests", 0))
        # Receives in flight on this rank and the KV tokens of its decoding requests (the context mix of the step).
        xfer = 0
        kv = 0
        for req in ex.active_requests:
            if getattr(req, "is_attention_dp_dummy", False):
                continue
            if getattr(req, "is_disagg_generation_transmission_in_progress", False):
                xfer += 1
            elif getattr(req, "is_generation_in_progress_state", False):
                kv += _prompt_len(req) + getattr(req, "py_decoding_iter", 0) * 3
        cur[idx["n_xfer"]] = float(xfer)
        cur[idx["kv_ktok"]] = kv / 1e3
        it, ef, er, es, er2 = self.pass_events
        if es is not None and (er is not None or ef is not None):
            self.pending.append((it, ef, er, es, er2))
        elif any(e is not None for e in (ef, er, es, er2)):
            self.event_pool.extend(e for e in (ef, er, es, er2) if e is not None)
        self._gpu_times(cur)
        self.buf += struct.pack("<d", self.t0_wall)
        self.buf += cur.tobytes()
        self.n_buf += 1
        self.cur = None
        self.pass_events = None
        if self.n_buf >= _FLUSH_EVERY:
            self.q.put(bytes(self.buf))
            self.buf = bytearray()
            self.n_buf = 0

    def _gpu_times(self, cur) -> None:
        idx = self.idx
        done = None
        # Keep at most a few steps in flight; report the newest completed one.
        while len(self.pending) >= 2:
            prev, nxt = self.pending[0], self.pending[1]
            if not nxt[3].query():
                break
            p_it, p_ef, p_er, p_es, _ = prev
            n_it, n_ef, n_er, n_es, n_er2 = nxt
            gap = p_es.elapsed_time(n_er) if n_er is not None else -1.0
            gapf = p_es.elapsed_time(n_ef) if n_ef is not None else -1.0
            cyc = p_er.elapsed_time(n_er) if (p_er is not None and n_er is not None) else -1.0
            fwd = n_er.elapsed_time(n_es) if n_er is not None else -1.0
            grf = n_er.elapsed_time(n_er2) if (n_er is not None and n_er2 is not None) else -1.0
            done = (n_it, gap, gapf, cyc, fwd, grf)
            self.pending.popleft()
            self.event_pool.extend(e for e in prev[1:] if e is not None)
        if done is not None:
            cur[idx["gpu_lag"]] = float(self.pass_events[0] - done[0])
            cur[idx["gap_ms"]] = done[1]
            cur[idx["gapf_ms"]] = done[2]
            cur[idx["cyc_ms"]] = done[3]
            cur[idx["fwd_ms"]] = done[4]
            cur[idx["grf_ms"]] = done[5]
        else:
            cur[idx["gpu_lag"]] = -1.0

    def _write_loop(self) -> None:
        while True:
            chunk = self.q.get()
            try:
                with open(self.path, "ab") as f:
                    f.write(chunk)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[ad_trace] write failed: {exc}")

    @property
    def idx_t(self):
        # label -> index of its t_ field (c_ is the next one)
        cache = getattr(self, "_idx_t", None)
        if cache is None:
            cache = {label: self.idx[f"t_{label}"] for label in self.labels}
            self._idx_t = cache
        return cache


def install(executor) -> None:
    """Install the tracer on ``executor`` when ``TLLM_AD_TRACE_DIR`` is set."""
    out_dir = os.environ.get("TLLM_AD_TRACE_DIR")
    if not out_dir:
        return
    if getattr(executor, "_ad_tracer", None) is not None:
        executor._ad_tracer.rewrap()
        return
    try:
        tracer = _Tracer(executor, out_dir)
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        logger.warning(f"[ad_trace] not installed: {type(exc).__name__}: {exc}")
        return
    executor._ad_tracer = tracer
    global _ACTIVE
    _ACTIVE = tracer
    try:
        _install_host_probes()
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        logger.warning(f"[ad_trace] host probes not installed: {type(exc).__name__}: {exc}")
    # The loop's stage timers become the tracer's pass boundaries.
    executor._stage_timing = True
    executor._stage_begin = tracer.stage_begin
    executor._stage_mark = tracer.stage_mark
    executor._stage_end = tracer.stage_end
