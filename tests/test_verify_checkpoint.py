import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from dr_compress import data
from dr_compress.modeling import save_dual_encoder
from dr_compress.retrieval import encode_texts
from test_pipeline import tiny6
from test_train import WORDS

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_checkpoint_cpu", REPO / "scripts" / "verify_checkpoint_cpu.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def make_run(tmp_path, noise):
    rng = np.random.default_rng(0)
    n = 60
    phrases = [" ".join(rng.choice(WORDS, 4)) for _ in range(n)]
    (tmp_path / "collection.tsv").write_text("".join(f"{i}\t{p}\n" for i, p in enumerate(phrases)), encoding="utf-8")
    qs = {100 + i: " ".join(rng.choice(WORDS, 3)) for i in range(12)}
    (tmp_path / "queries.dev.small.tsv").write_text("".join(f"{q}\t{t}\n" for q, t in qs.items()), encoding="utf-8")
    model = tiny6("m").eval()
    run = tmp_path / "run"
    save_dual_encoder(model, run / "final")
    col = data.Collection(tmp_path / "collection.tsv")
    qe = encode_texts(model, list(qs.values()), "q", 8)
    de = encode_texts(model, [col.get(i) for i in range(n)], "p", 8)
    s = (qe @ de.T).numpy()
    top = np.argsort(-s, 1)[:, :30]
    sc = np.take_along_axis(s, top, 1) + noise * rng.standard_normal(top.shape)       # stands in for fp16 rounding on the GPU
    sc, top = np.take_along_axis(sc, np.argsort(-sc, 1), 1), np.take_along_axis(top, np.argsort(-sc, 1), 1)
    (run / "eval").mkdir()
    np.savez(run / "eval" / "dev-small_top1000.npz", qids=np.array(list(qs)), scores=sc.astype(np.float32), pids=top)
    return run


def test_matching_scores_pass_and_corrupted_scores_are_flagged(tmp_path):
    run = make_run(tmp_path, noise=1e-4)
    assert mod.main(["--run", str(run), "--data-root", str(tmp_path), "--n-queries", "8", "--top", "10", "--threads", "1"]) == 0
    rec = json.loads((run / "eval" / "laptop_check.json").read_text())
    assert rec["passed"] and rec["results"]["max_abs_diff"] < 0.01 and rec["n_queries"] == 8 and rec["environment"]["transformers"]
    bad = make_run(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, noise=0.5)
    assert mod.main(["--run", str(bad), "--data-root", str(tmp_path / "x"), "--n-queries", "8", "--top", "10", "--threads", "1"]) == 1


def test_missing_kaggle_retrieval_is_reported(tmp_path):
    run = make_run(tmp_path, noise=0.0)
    (run / "eval" / "dev-small_top1000.npz").unlink()
    assert mod.main(["--run", str(run), "--data-root", str(tmp_path)]) == 2
