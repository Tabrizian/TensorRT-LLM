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
"""Keep kernel compaction from changing this process's page tables during decode (diagnostic fix, off unless set).

On Grace + GB300 in ATS mode the GPU is bound to the process's address space (SVA). Every page-table change in the
process's own mm (a page migrated by kcompactd, a munmap / madvise / mprotect) sends an ATS invalidation to the GPU,
and the GPU's TLB-miss-heavy kernels (random gathers over the KV pool: the sparse-MLA gather, the indexer's K reads)
then run up to tens of times slower until their translations are walked again. Migrations of pages no process of ours
maps do not reach our GPU at all (COMPACT_SENS.md, Z-lab). The engine's pages that kcompactd can migrate under the
decode are its anonymous memory and the page cache its file mappings (shared libraries, JIT modules) still map.

``TLLM_Z_FIX`` = comma list:

* ``pin``: long-term pin every resident page of this process's private writable anonymous memory (anonymous
  mappings, ``[heap]``, ``[stack]``, the interpreter's RW segment; mappings over ``TLLM_Z_PIN_MAX_GIB``, default 64,
  skipped) with io_uring ``IORING_REGISTER_BUFFERS`` (``pin_user_pages(FOLL_WRITE | FOLL_LONGTERM)``, no privilege).
  Compaction skips pinned anonymous folios before isolating them, so they are never unmapped. Ported from AD's
  ``ad_fix.py`` pin arm (MuseSpark ``_pin_resident_private_memory``). ``TLLM_Z_REPIN_ITERS=N`` re-pins every N
  iterations (new rings first, then the old ones are closed), so memory faulted in later is covered too.
* ``dropfile``: once, unmap (``MADV_DONTNEED``) every read-only file-backed mapping that holds no anonymous
  (copy-on-write) page: library text and read-only data, JIT modules. The page cache keeps the pages; the ones the
  decode touches fault back in (minor faults, no invalidation), the rest stay unmapped, so kcompactd migrating them
  no longer touches this mm. Writable, locked, device (``/dev``), shared-memory and ``memfd`` mappings are skipped.
* ``report``: log this process's resident memory by kind (anonymous / file read-only / file writable / shared, THP,
  locked), RLIMIT_MEMLOCK, VmPin / VmLck and the GPU's free memory, before and after the fixes apply.

``TLLM_Z_FIX_AT`` (default 64): the executor iteration at which the fixes apply, at every loop entry.
``TLLM_Z_ALT_ITERS=N`` alternates the arms every N iterations from ``TLLM_Z_ALT_START`` (default 0): base (unpinned,
file mappings populated again with ``MADV_POPULATE_READ``), on, base, on, ... The arm of each pass goes to
``executor._ad_arm`` (1 on), which AD's tracer records. Unset, the fixes stay on from ``TLLM_Z_FIX_AT``.
Every action is logged per rank; a failure leaves the process as it was and turns the fixer off.
"""

import ctypes
import os
import time
from typing import List, Tuple

from tensorrt_llm.logger import logger

_MADV_DONTNEED = 4
_MADV_POPULATE_READ = 22
_SYS_IO_URING_SETUP = 425
_SYS_IO_URING_REGISTER = 427
_IORING_REGISTER_BUFFERS = 0


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def _smaps() -> List[dict]:
    """/proc/self/smaps as a list of mappings (lo, hi, perms, path, kB fields, VmFlags)."""
    out = []
    cur = None
    with open("/proc/self/smaps") as f:
        for line in f:
            head = line.split(None, 5)
            if "-" in head[0] and len(head) >= 5 and not head[0].endswith(":"):
                lo, hi = (int(x, 16) for x in head[0].split("-"))
                cur = {
                    "lo": lo,
                    "hi": hi,
                    "perms": head[1],
                    "path": head[5].strip() if len(head) > 5 else "",
                    "flags": "",
                }
                out.append(cur)
            elif cur is not None:
                key = head[0].rstrip(":")
                if key == "VmFlags":
                    cur["flags"] = line.split(":", 1)[1].strip()
                elif len(head) >= 2 and head[1].isdigit():
                    cur[key] = int(head[1])
    return out


def _kind(m: dict) -> str:
    path, perms = m["path"], m["perms"]
    if not path or path.startswith("[anon") or path in ("[heap]", "[stack]"):
        return "anon"
    if path.startswith("["):
        return "special"
    if perms[3] == "s" or path.startswith(("/dev/", "/memfd:", "memfd:")) or "/dev/shm/" in path:  # nosec B108
        return "shared"
    return "file_rw" if perms[1] == "w" or m.get("Anonymous", 0) else "file_ro"


def memory_report() -> str:
    tot = {}
    for m in _smaps():
        k = _kind(m)
        t = tot.setdefault(k, [0, 0, 0, 0, 0, 0])
        t[0] += m.get("Rss", 0)
        t[1] += m.get("Anonymous", 0)
        t[2] += m.get("AnonHugePages", 0)
        t[3] += m.get("FilePmdMapped", 0) + m.get("ShmemPmdMapped", 0)
        t[4] += m.get("Locked", 0)
        t[5] += 1
    parts = [
        f"{k} rss {v[0] / 2**20:.2f} GiB anon {v[1] / 2**20:.2f} thp {v[2] / 2**10:.0f} MiB "
        f"pmd {v[3] / 2**10:.0f} MiB locked {v[4] / 2**20:.2f} GiB maps {v[5]}"
        for k, v in sorted(tot.items())
    ]
    return "; ".join(parts)


def pin_private_memory(max_gib: float) -> Tuple[list, str]:
    """Long-term pin the resident pages of this process's private writable anonymous memory (AD's port).

    /proc/self/maps for the private ``rw-p`` anonymous / heap / stack / interpreter mappings up to ``max_gib`` each,
    /proc/self/pagemap for the present, exclusively mapped pages, then io_uring_setup +
    io_uring_register(IORING_REGISTER_BUFFERS) on
    <= 16384 iovecs (<= 1 GiB each) per ring; a group the kernel refuses is split in halves down to single iovecs,
    which are counted as failed. Returns (ring fds, summary).
    """
    libc = _libc()
    page = os.sysconf("SC_PAGE_SIZE")
    max_map = max_gib * 2**30
    exe = os.path.realpath("/proc/self/exe")
    # pagemap bit 63 = present, bit 56 = exclusively mapped (both readable without privilege): a present page that
    # is not exclusive is the shared zero page or a copy-on-write page, which a FOLL_WRITE pin would copy (a page-table
    # change, i.e. an ATS invalidation), so only exclusive pages are pinned.
    present = bytes(1 if (b & 0x81) == 0x81 else 0 for b in range(256))
    t0 = time.time()
    iovs = []
    fd = os.open("/proc/self/pagemap", os.O_RDONLY)
    try:
        with open("/proc/self/maps") as maps:
            lines = maps.read().splitlines()
        for ln in lines:
            a = ln.split(None, 5)
            lo, hi = (int(x, 16) for x in a[0].split("-"))
            path = a[5].strip() if len(a) > 5 else ""
            if not a[1].startswith("rw") or a[1][3] != "p" or hi - lo > max_map:
                continue
            if path and path not in ("[heap]", "[stack]", exe) and not path.startswith("[anon"):
                continue
            n = (hi - lo) // page
            in_core = os.pread(fd, n * 8, lo // page * 8)[7::8].translate(present)
            i = in_core.find(1)
            while i >= 0:
                j = in_core.find(0, i)
                j = n if j < 0 else j
                base, length = lo + i * page, (j - i) * page
                while length > 0:
                    c = min(length, 1 << 30)
                    iovs.append((base, c))
                    base, length = base + c, length - c
                i = in_core.find(1, j)
    finally:
        os.close(fd)
    rings = []
    failed = [0, 0]

    def register(group):
        ring = libc.syscall(_SYS_IO_URING_SETUP, 1, ctypes.create_string_buffer(120))
        if ring < 0:
            raise OSError(ctypes.get_errno(), "io_uring_setup")
        arr = (ctypes.c_uint64 * (2 * len(group)))(*[v for iov in group for v in iov])
        if (
            libc.syscall(_SYS_IO_URING_REGISTER, ring, _IORING_REGISTER_BUFFERS, arr, len(group))
            >= 0
        ):
            rings.append(ring)
            return
        os.close(ring)
        if len(group) == 1:
            failed[0] += 1
            failed[1] += group[0][1]
            return
        register(group[: len(group) // 2])
        register(group[len(group) // 2 :])

    for k in range(0, len(iovs), 16384):
        register(iovs[k : k + 16384])
    with open("/proc/self/status") as f:
        vmpin = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("VmPin")), "?")
    return rings, (
        f"pin iovecs {len(iovs)} {sum(c for _, c in iovs) / 2**30:.2f} GiB rings {len(rings)} "
        f"failed {failed[0]} ({failed[1] / 2**20:.0f} MiB) VmPin {vmpin} "
        f"in {(time.time() - t0) * 1e3:.0f} ms"
    )


def limits_report() -> str:
    """RLIMIT_MEMLOCK (io_uring's registered buffers count against it), VmPin / VmLck, and the GPU's free memory
    (the pin is host memory and must leave the KV pool alone)."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)

    def fmt(v):
        return "unlimited" if v == resource.RLIM_INFINITY else f"{v / 2**30:.2f} GiB"

    with open("/proc/self/status") as f:
        st = {
            ln.split(":", 1)[0]: ln.split(":", 1)[1].strip()
            for ln in f
            if ln.startswith(("VmPin", "VmLck"))
        }
    gpu = ""
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        gpu = f" gpu free {free / 2**30:.2f} / {total / 2**30:.2f} GiB"
    except Exception as exc:  # noqa: BLE001 - informational only
        gpu = f" gpu mem_get_info failed {type(exc).__name__}"
    return (
        f"RLIMIT_MEMLOCK soft {fmt(soft)} hard {fmt(hard)} VmPin {st.get('VmPin', '?')} "
        f"VmLck {st.get('VmLck', '?')}{gpu}"
    )


def _droppable(m: dict) -> bool:
    if _kind(m) != "file_ro" or m["perms"][1] == "w" or m.get("Anonymous", 0) or m.get("Locked", 0):
        return False
    flags = m["flags"].split()
    return not any(x in flags for x in ("io", "pf", "ht", "lo", "dd", "um", "uw"))


def drop_file_mappings(populate: bool = False) -> str:
    """MADV_DONTNEED (or, with populate, MADV_POPULATE_READ) on every droppable read-only file mapping."""
    libc = _libc()
    t0 = time.time()
    n = rss = fail = 0
    for m in _smaps():
        if not _droppable(m):
            continue
        if not populate and m.get("Rss", 0) == 0:
            continue
        r = libc.madvise(
            ctypes.c_void_p(m["lo"]),
            ctypes.c_size_t(m["hi"] - m["lo"]),
            _MADV_POPULATE_READ if populate else _MADV_DONTNEED,
        )
        if r != 0:
            fail += 1
            continue
        n += 1
        rss += m.get("Rss", 0)
    what = "populate" if populate else "drop"
    return f"{what} file mappings {n} rss {rss / 2**20:.2f} GiB failed {fail} in {(time.time() - t0) * 1e3:.0f} ms"


class _Fixer:
    def __init__(self, executor, fixes):
        self.ex = executor
        self.fixes = fixes
        self.rank = int(getattr(executor.dist, "rank", 0))
        self.at = int(os.environ.get("TLLM_Z_FIX_AT", "64") or 64)
        self.repin = int(os.environ.get("TLLM_Z_REPIN_ITERS", "0") or 0)
        alt = os.environ.get("TLLM_Z_ALT_ITERS")
        self.alt = int(alt) if alt else None
        self.alt_start = int(os.environ.get("TLLM_Z_ALT_START", "0") or 0)
        self.pin_max_gib = float(os.environ.get("TLLM_Z_PIN_MAX_GIB", "64") or 64)
        self.on = True
        self.arm = None
        self.rings = None
        self.dropped = False
        self.applied_entry = -1
        self.entry = 0
        self.last_pin = None
        executor._ad_arm = 0
        prev = executor._stage_begin
        fixer = self

        def stage_begin():
            fixer.step(fixer.ex.iter_counter)
            prev()

        executor._stage_begin = stage_begin
        logger.info(
            f"[z_fix] rank {self.rank}: fixes {sorted(fixes)} at iteration {self.at}, repin every "
            f"{self.repin or 'never'}, alternate every {self.alt or 'never'} from {self.alt_start}"
        )

    def reenter(self) -> None:
        self.entry += 1

    def _log(self, it, msg):
        logger.info(f"[z_fix] rank {self.rank} iter {it}: {msg}")

    def _pin(self, it):
        try:
            rings, msg = pin_private_memory(self.pin_max_gib)
        except Exception as exc:  # noqa: BLE001 - a failed pin leaves the process as it was
            self._log(it, f"pin failed {type(exc).__name__}: {exc}")
            return
        old, self.rings = self.rings, rings
        for ring in old or []:
            try:
                os.close(ring)
            except OSError:
                pass
        self.last_pin = it
        self._log(it, msg + (f" (replaced {len(old)} rings)" if old else ""))

    def _unpin(self, it):
        t = time.time()
        for ring in self.rings or []:
            try:
                os.close(ring)
            except OSError:
                pass
        self._log(it, f"unpin {len(self.rings or [])} rings in {(time.time() - t) * 1e3:.0f} ms")
        self.rings = None

    def _set(self, it, on: bool):
        if "report" in self.fixes:
            self._log(it, f"before {'on' if on else 'base'}: {memory_report()}")
            self._log(it, f"before {'on' if on else 'base'}: {limits_report()}")
        if on:
            if "dropfile" in self.fixes:
                self._log(it, drop_file_mappings())
                self.dropped = True
            if "pin" in self.fixes:
                self._pin(it)
        else:
            if "pin" in self.fixes and self.rings is not None:
                self._unpin(it)
            if "dropfile" in self.fixes and self.dropped:
                self._log(it, drop_file_mappings(populate=True))
                self.dropped = False
        if "report" in self.fixes:
            self._log(it, f"after {'on' if on else 'base'}: {memory_report()}")
            self._log(it, f"after {'on' if on else 'base'}: {limits_report()}")
        self.arm = on
        self.ex._ad_arm = 1 if on else 0

    def step(self, it: int) -> None:
        if not self.on or it < self.at:
            return
        try:
            if self.alt is None:
                want = True
            else:
                want = it >= self.alt_start and ((it - self.alt_start) // self.alt) % 2 == 1
            if self.applied_entry != self.entry or want != self.arm:
                self.applied_entry = self.entry
                self._set(it, want)
            elif (
                want
                and self.repin
                and "pin" in self.fixes
                and self.last_pin is not None
                and it - self.last_pin >= self.repin
            ):
                self._pin(it)
        except Exception as exc:  # noqa: BLE001 - diagnostic fix: never raise into the executor
            self.on = False
            logger.warning(f"[z_fix] rank {self.rank} off: {type(exc).__name__}: {exc}")


def install(executor) -> None:
    """Install the fixer on ``executor`` when ``TLLM_Z_FIX`` is set (once; later loop entries re-apply)."""
    fixes = {x.strip() for x in os.environ.get("TLLM_Z_FIX", "").split(",") if x.strip()}
    if not fixes:
        return
    fixer = getattr(executor, "_z_fixer", None)
    if fixer is not None:
        fixer.reenter()
        return
    try:
        executor._z_fixer = _Fixer(executor, fixes)
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        logger.warning(f"[z_fix] not installed: {type(exc).__name__}: {exc}")
