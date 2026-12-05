"""CPU measurement helpers (Chapter 3, "Evaluation metrics": timing boundaries and memory).

* ``time_calls``       - latency of a callable: discarded warm-up calls, then repeated timed calls; median, p95, mean, min, max.
* ``peak_process_memory_bytes`` - peak memory of THIS process as reported by the operating system (Windows: peak working set;
  Linux: peak resident set).  It is compared with the 16 GiB deployment budget; the installed RAM does not enforce the budget.
* ``current_process_memory_bytes`` - resident memory now (for before/after differences).
* ``state_dict_bytes`` - bytes of the parameters as stored (numel x element size); the file size on disk is measured separately.

The peak value is a high-water mark of the process: measure one configuration per process (the sweep script does this), otherwise an
earlier, larger model sets the peak for the later ones.
"""
from __future__ import annotations

import statistics
import sys
import time

import torch

GIB = 2 ** 30
BUDGET_BYTES = 16 * GIB


def time_calls(fn, warmup: int = 10, repeats: int = 100) -> dict:
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000.0)
    t.sort()
    p95 = t[min(len(t) - 1, int(round(0.95 * (len(t) - 1))))]
    return dict(median_ms=statistics.median(t), p95_ms=p95, mean_ms=statistics.fmean(t), min_ms=t[0], max_ms=t[-1],
                warmup=warmup, repeats=repeats)


def calibration_probe(reps: int = 15, n: int = 384, inner: int = 20) -> float:
    """Median time (ms) of a FIXED amount of work (inner matrix products of n x n) at the current torch thread count.  Measured
    before and after a benchmark point, it shows whether the machine itself got slower or faster (thermal or power limits, background
    load) between points: if the probe changes by x %, a latency change of about x % is not caused by the model."""
    import torch
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)
    ts = []
    for _ in range(reps + 3):
        t0 = time.perf_counter()
        for _ in range(inner):
            torch.mm(a, b)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts[3:])


def burn_in(seconds: float, n: int = 512) -> float:
    """Keep all current torch threads busy for ``seconds`` so that the CPU reaches its sustained (not its burst) speed before timing."""
    import torch
    a = torch.randn(n, n)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            torch.mm(a, a)
    return time.perf_counter() - t0


def pin_process(cpus) -> list:
    """Restrict this process to the given logical CPUs (those that exist); returns the effective list, or [] if unsupported."""
    import psutil
    try:
        avail = psutil.Process().cpu_affinity()
        eff = [c for c in cpus if c in avail] or avail
        psutil.Process().cpu_affinity(eff)
        return list(eff)
    except Exception:  # noqa: BLE001
        return []


def current_process_memory_bytes() -> int:
    import psutil
    return psutil.Process().memory_info().rss


def peak_process_memory_bytes() -> int:
    """High-water mark of the process's resident memory."""
    import psutil
    mi = psutil.Process().memory_info()
    if sys.platform == "win32":
        return int(mi.peak_wset)                       # psutil exposes the Windows peak working set
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # kilobytes on Linux
        return int(kb) * 1024
    except Exception:  # noqa: BLE001
        return int(mi.rss)


def state_dict_bytes(module: torch.nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in module.parameters())


def within_budget(peak_bytes: int, budget_bytes: int = BUDGET_BYTES) -> bool:
    return peak_bytes < budget_bytes
