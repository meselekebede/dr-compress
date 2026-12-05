import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cpu_sweep.py"


def test_tiny_sweep_runs_and_is_consistent(tmp_path):
    out = tmp_path / "s.jsonl"
    r = subprocess.run([sys.executable, str(SCRIPT), "--tiny", "--threads", "1", "--repeats", "15", "--warmup", "3",
                        "--passage-repeats", "2", "--passage-batch", "4", "--out", str(out)], capture_output=True, text=True,
                       env={"PYTHONPATH": str(SCRIPT.parents[1] / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"})
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 3
    by = {(r["grid_point"]["layers"], r["grid_point"]["ffn"], r["grid_point"]["heads"]): r for r in rows}   # points run in shuffled order
    full, half, narrow = by[(6, None, None)], by[(3, None, None)], by[(6, 32, 2)]
    assert full["structure"]["n_layers"] == 6 and half["structure"]["n_layers"] == 3
    assert narrow["structure"]["heads"][0] == 2 and narrow["structure"]["ffn"][0] == 32
    assert half["params_non_embedding"] < full["params_non_embedding"] and narrow["params_non_embedding"] < full["params_non_embedding"]
    assert half["params_embedding"] == full["params_embedding"]
    assert all(x["query_ms"]["median_ms"] > 0 and x["peak_process_bytes"] > 0 for x in rows)
    assert "random initialisation" in full["weights"]


def test_rounds_are_shuffled_and_summarised(tmp_path):
    out = tmp_path / "s.jsonl"
    env = {"PYTHONPATH": str(SCRIPT.parents[1] / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    r = subprocess.run([sys.executable, str(SCRIPT), "--tiny", "--threads", "1", "--rounds", "2", "--repeats", "10", "--warmup", "2",
                        "--passage-repeats", "2", "--passage-batch", "4", "--out", str(out)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 6 and sorted({x["round"] for x in rows}) == [0, 1]
    sys.path.insert(0, str(SCRIPT.parent))
    import summarise_sweep
    s = summarise_sweep.summarise(out)
    assert len(s) == 3 and all(x["rounds"] == 2 and x["query_ms_min"] <= x["query_ms_median"] <= x["query_ms_max"] for x in s)
