"""Tests of the analysis script, the final CPU measurement, the search index and the demo server on tiny finished runs."""
import json
import subprocess
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from dr_compress import evaluate, pipeline
from test_pipeline import ctx, tiny6  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "demo"))
sys.path.insert(0, str(REPO / "scripts"))

TASKS = ["C0:bert", "C1:minilm", "C2:bert:minilm", "C3:minilm:L1", "C3:minilm:L2", "C4:bert:minilm:L1", "C4:bert:minilm:L2",
         "C5:bert:minilm:L1", "C5:bert:minilm:L2"]


@pytest.fixture()
def finished(ctx, tmp_path):  # noqa: F811
    c, col = ctx
    for t in TASKS:
        pipeline.run_task(c, pipeline.parse_task(t, c.cfg))
    root = c.runs_root / "seed1"
    queries = {i: col.get(i) for i in range(30)}
    qrels = {str(i): {str(i): 1} for i in range(30)}
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "qrels.dev.small.tsv").write_text("".join(f"{q}\t0\t{p}\t1\n" for q, r in qrels.items() for p in r))
    for run in root.rglob("run_summary.json"):
        d = run.parent
        m = pipeline.load_checkpoint(d / "final")
        evaluate.evaluate_set(m, "dev-small", queries, qrels, col, d / "eval", k=1000, chunk_size=32, batch_size=16, fp16=False)
    return root, data_root, col


def test_analyze_results(finished, tmp_path):
    root, data_root, _ = finished
    out = tmp_path / "res"
    sys.path.insert(0, str(REPO / "scripts"))
    import analyze_results
    assert analyze_results.main(["--runs-root", str(root), "--data-root", str(data_root), "--out", str(out),
                                 "--permutations", "300", "--bootstrap", "100"]) == 0
    rows = (out / "results.csv").read_text().splitlines()
    assert len(rows) == 1 + len(TASKS)
    comps = (out / "comparisons.csv").read_text().splitlines()
    assert any(l.startswith("C4 vs C5") for l in comps) and any(l.startswith("C2 vs C1") for l in comps)
    assert "\\toprule" in (out / "table_main.tex").read_text()


def test_final_cpu_measure_and_plot(finished, tmp_path):
    root, data_root, _ = finished
    cpu = tmp_path / "cpu.jsonl"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "final_cpu_measure.py"), "--runs-root", str(root), "--out", str(cpu),
                        "--rounds", "2", "--repeats", "20", "--warmup", "2", "--passage-batch", "4", "--passage-repeats", "2",
                        "--search-sizes", "1000"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    recs = [json.loads(l) for l in cpu.read_text().splitlines()]
    assert len(recs) == 2 * len(TASKS)
    assert all(x["within_16_gib"] and x["size_bytes"] > 0 for x in recs)
    summ = json.loads(Path(str(cpu) + ".summary.json").read_text())
    assert len(summ) == len(TASKS)
    two = [str(p.parent) for p in sorted(root.rglob("run_summary.json"))[:2]]            # the --run option (used by the Colab test)
    cpu2 = tmp_path / "cpu2.jsonl"
    r2 = subprocess.run([sys.executable, str(REPO / "scripts" / "final_cpu_measure.py"), "--run", two[0], "--run", two[1], "--out", str(cpu2),
                         "--rounds", "1", "--repeats", "10", "--warmup", "1", "--passage-batch", "2", "--passage-repeats", "1",
                         "--search-sizes", "100"], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr[-600:]
    assert len(cpu2.read_text().splitlines()) == 2
    import analyze_results
    out = tmp_path / "res2"
    assert analyze_results.main(["--runs-root", str(root), "--data-root", str(data_root), "--cpu", str(cpu) + ".summary.json",
                                 "--out", str(out), "--permutations", "200", "--bootstrap", "50"]) == 0
    assert (out / "tradeoff.png").exists()


def test_demo_server(finished, tmp_path):
    root, _, _ = finished
    import app
    from dr_compress.search_index import read_documents
    specs = app.discover(root)
    assert "C4 bert>minilm L1" in specs and "C0 bert" in specs
    docs = read_documents(REPO / "demo" / "sample_docs.jsonl")
    reg = app.Registry({k: specs[k] for k in ("C1 minilm", "C3 minilm L2")}, docs, tmp_path / "cache", 1, 8)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(reg))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"Semantic search" in urllib.request.urlopen(base + "/").read()
        info = json.loads(urllib.request.urlopen(base + "/api/models").read())
        assert info["docs"] == 25 and len(info["models"]) == 2
        req = urllib.request.Request(base + "/api/search", json.dumps(dict(query="how what the", k=3, models=["C1 minilm", "C3 minilm L2", "nope"])).encode(),
                                     {"Content-Type": "application/json"})
        res = json.loads(urllib.request.urlopen(req).read())["results"]
        assert len(res[0]["hits"]) == 3 and res[0]["info"]["n_layers"] == 6 and res[1]["info"]["n_layers"] == 2
        assert res[0]["hits"][0]["score"] >= res[0]["hits"][1]["score"] and res[2]["error"] == "unknown model"
        assert list((tmp_path / "cache").glob("emb_*.npy"))              # embeddings cached for the next start
    finally:
        srv.shutdown()
