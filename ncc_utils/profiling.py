"""Small helpers to report computation time and memory usage."""

from __future__ import annotations

import time
import tracemalloc
from contextlib import contextmanager

from .sdtf import _human_bytes


@contextmanager
def profile(label: str = "", verbose: bool = True):
    """Context manager measuring wall time, peak Python/numpy allocation and process RSS.

    >>> with profile("sdtf") as stats:
    ...     res = sdtf(epochs)
    >>> stats["seconds"], stats["peak_bytes"]

    ``peak_bytes`` is the peak of memory allocated *inside* the block (numpy arrays are
    tracked by ``tracemalloc``); ``rss`` is the resident memory of the whole process after
    the block.
    """
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:  # pragma: no cover
        proc = None
    rss0 = proc.memory_info().rss if proc else 0
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base, _ = tracemalloc.get_traced_memory()
    stats = {}
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        dt = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        rss1 = proc.memory_info().rss if proc else 0
        stats.update(seconds=dt, peak_bytes=max(peak - base, 0), rss=rss1, rss_delta=rss1 - rss0)
        if verbose:
            print(f"[{label}] {dt:.2f} s | peak allocation {_human_bytes(stats['peak_bytes'])} | "
                  f"process RSS {_human_bytes(rss1)} (change {_human_bytes(rss1 - rss0)})")
