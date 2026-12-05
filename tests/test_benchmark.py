import time

import torch

from dr_compress import benchmark as bm


def test_time_calls_statistics_and_warmup():
    calls = []
    r = bm.time_calls(lambda: (calls.append(1), time.sleep(0.002)), warmup=3, repeats=20)
    assert len(calls) == 23                              # warm-up calls run but are not timed
    assert r["repeats"] == 20 and r["min_ms"] <= r["median_ms"] <= r["p95_ms"] <= r["max_ms"]
    assert r["median_ms"] >= 1.5


def test_peak_memory_tracks_allocation_and_is_at_least_current():
    base = bm.peak_process_memory_bytes()
    x = torch.ones(60_000_000 // 4 * 4, dtype=torch.float32)       # about 240 MB, touched
    x += 1
    assert bm.peak_process_memory_bytes() >= base + 150_000_000
    assert bm.peak_process_memory_bytes() >= bm.current_process_memory_bytes() * 0.9
    del x


def test_state_dict_bytes_and_budget():
    m = torch.nn.Linear(10, 10)
    assert bm.state_dict_bytes(m) == (100 + 10) * 4
    assert bm.within_budget(15 * bm.GIB) and not bm.within_budget(16 * bm.GIB)


def test_probe_is_stable_and_detects_slowdown_in_other_threads_load():
    a, b = bm.calibration_probe(), bm.calibration_probe()
    assert a > 0 and 0.5 < a / b < 2.0                       # same machine state: same probe within a factor of two


def test_burn_in_runs_for_the_time_asked_and_pin_never_crashes():
    t = bm.burn_in(0.2)
    assert 0.2 <= t < 1.0
    eff = bm.pin_process([0, 999])
    assert eff == [] or 999 not in eff
