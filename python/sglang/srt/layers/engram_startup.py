"""Startup accounting and bounded CPU work for private Engram shards."""

import logging
import mmap
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil

from sglang.srt.environ import envs
from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes

logger = logging.getLogger(__name__)
_CHUNK_BYTES = 64 << 20


def _read_bytes():
    try:
        return psutil.Process().io_counters().read_bytes
    except (AttributeError, psutil.Error, OSError):
        return None


@contextmanager
def load_stage(name: str, logical_bytes: int = 0):
    """Process-wide counters include concurrent loader threads and nested stages."""
    start = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_SELF)
    reads = _read_bytes()
    try:
        yield
    finally:
        after = resource.getrusage(resource.RUSAGE_SELF)
        end_reads = _read_bytes()
        try:
            rss = psutil.Process().memory_info().rss
        except (psutil.Error, OSError):
            rss = None
        logger.info(
            "load stage=%s seconds=%.3f logical_bytes=%d read_bytes=%s "
            "minor_faults=%d major_faults=%d rss_bytes=%s",
            name,
            time.monotonic() - start,
            logical_bytes,
            end_reads - reads if None not in (reads, end_reads) else None,
            after.ru_minflt - before.ru_minflt,
            after.ru_majflt - before.ru_majflt,
            rss,
        )


def should_drop_cache(mode: str, model_path: str, table_bytes: int) -> bool:
    if mode in ("always", "never"):
        return mode == "always"
    if mode != "auto":
        raise ValueError("SGLANG_ENGRAM_DROP_PAGE_CACHE must be auto, always or never")
    if not model_path or not table_bytes:
        return True
    try:
        checkpoint = sum(
            p.stat().st_size for p in Path(model_path).glob("*.safetensors")
        )
        # Headroom counts reclaimable cache. Budget the entire snapshot once,
        # all TP ranks' tables, and the same 10 GiB reserve as HiCache.
        available = host_memory_headroom_bytes()
    except (OSError, ValueError, RuntimeError, KeyError):
        logger.warning("Engram memory budget unavailable, dropping checkpoint cache")
        return True
    drop = not checkpoint or available < checkpoint + table_bytes + (10 << 30)
    logger.info(
        "Engram auto drop_cache=%s available_bytes=%d "
        "checkpoint_bytes=%d table_bytes=%d",
        drop,
        available,
        checkpoint,
        table_bytes,
    )
    return drop


def _chunks(size, step, work):
    threads = envs.SGLANG_ENGRAM_PREFAULT_THREADS.get()
    if threads < 1:
        raise ValueError("SGLANG_ENGRAM_PREFAULT_THREADS must be positive")
    starts = range(0, size, step)
    if threads == 1 or len(starts) <= 1:
        for start in starts:
            work(start)
        return
    with ThreadPoolExecutor(max_workers=min(threads, len(starts))) as pool:
        list(pool.map(work, starts))


def prefault(mm):
    pages = np.frombuffer(mm, dtype=np.uint8)[:: mmap.PAGESIZE]
    step = _CHUNK_BYTES // mmap.PAGESIZE

    def touch(start):
        pages[start : start + step] = 0

    with load_stage("engram_prefault", len(mm)):
        _chunks(len(pages), step, touch)


def copy_rows(dst, src, unmap=None):
    # Bound strided casts and retire only completed checkpoint ranges.
    step = max(1, _CHUNK_BYTES // (dst.shape[1] * dst.element_size()))

    def copy(start):
        chunk = src[start : start + step]
        dst[start : start + step].copy_(chunk)
        if unmap is not None:
            unmap(chunk)

    with load_stage("engram_copy", src.nbytes):
        if src.device.type == "cpu":
            _chunks(len(src), step, copy)
        else:
            # Device copies must stay on the caller's stream.
            for start in range(0, len(src), step):
                copy(start)
