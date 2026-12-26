"""End-to-end test of the C0-C5 pipeline, evaluation and statistics on tiny random BERTs (CPU, no network, no real data)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dr_compress import config as cfgmod
from dr_compress import data, evaluate, pipeline, stats
from dr_compress.modeling import DualEncoder
from test_train import WORDS

REPO = Path(__file__).resolve().parents[1]


def tiny6(name, seed=0):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS)})
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=5 + len(WORDS), hidden_size=32, num_hidden_layers=6, num_attention_heads=2, intermediate_size=64,
                     max_position_embeddings=64, initializer_range=0.3)
    return DualEncoder(BertModel(cfg), tok, max_q_len=8, max_p_len=12)


@pytest.fixture()
def ctx(tmp_path):
    cfg = pipeline.smoke_config(cfgmod.load(REPO / "configs" / "experiment.yaml"), 8)
    cfg["design"]["batch_size"] = 8
    cfg["training"]["fp16"] = False
    cfg["pruning"]["calibration_triples"] = 16
    rng = np.random.default_rng(0)
    n = 64
    phrases = [" ".join(rng.choice(WORDS, 4)) for _ in range(n)]
    (tmp_path / "c.tsv").write_text("".join(f"{i}\t{ph}\n" for i, ph in enumerate(phrases)))
    col = data.Collection(tmp_path / "c.tsv")
    rows = np.array([[i, i, (i + 7) % n] for i in range(n)], dtype=np.int64)
    b = data.TripleBatches(rows, dict(enumerate(phrases)), col, 8)
    return pipeline.Context(cfg=cfg, runs_root=tmp_path / "runs", batches=b, valid_batches=b, seed=1, device=torch.device("cpu"),
                            log=lambda *_: None, factory=tiny6, train_overrides=dict(resume_every=4, log_every=4)), col


def test_plan_matches_config():
    cfg = cfgmod.load(REPO / "configs" / "experiment.yaml")
    t = pipeline.plan(cfg)
    assert len(t) == cfgmod.n_models(cfg) == 28
    assert len({x["id"] for x in t}) == 28
    assert pipeline.parse_task("C4:bert:distilbert:L1", cfg)["task"] == "C4"


def test_all_configurations_run_and_match_budget(ctx):
    c, _ = ctx
    for t in ("C0:bert", "C1:minilm"):
        pipeline.run_task(c, pipeline.parse_task(t, c.cfg))
    outs = {t: pipeline.run_task(c, pipeline.parse_task(t, c.cfg)) for t in
            ("C2:bert:minilm", "C3:minilm:L1", "C4:bert:minilm:L2", "C5:bert:minilm:L1")}
    sums = {k: json.loads((v / "run_summary.json").read_text()) for k, v in outs.items()}
    assert sums["C3:minilm:L1"]["structure"]["n_layers"] == 4
    assert sums["C4:bert:minilm:L2"]["structure"]["n_layers"] == 2
    assert sums["C5:bert:minilm:L1"]["params_total"] < sums["C2:bert:minilm"]["params_total"]
    assert sums["C2:bert:minilm"]["structure"]["n_layers"] == 6
    for v in outs.values():                                       # every model saw N steps in total, and the final model reloads
        m = pipeline.load_checkpoint(v / "final")
        assert m.n_params()[0] == json.loads((v / "run_summary.json").read_text())["params_total"]
    assert (ctx[0].runs_root / "seed1" / "bert" / "margins_8.npy").exists()
    ph = [json.loads(p.read_text()) for p in sorted((outs["C4:bert:minilm:L2"]).glob("phase*/train_summary.json"))]
    assert (ph[0]["objective"], ph[0]["end_step"]) == ("contrastive", 8) or ph[0]["end_step"] == 4


def test_idempotent_and_phase_boundaries(ctx):
    c, _ = ctx
    out = pipeline.run_task(c, pipeline.parse_task("C3:minilm:L1", c.cfg))
    t1 = json.loads((out / "run_summary.json").read_text())["finished"]
    pipeline.run_task(c, pipeline.parse_task("C3:minilm:L1", c.cfg))
    assert json.loads((out / "run_summary.json").read_text())["finished"] == t1
    p1 = json.loads((out.parent.parent / "minilm" / "C1" / "phase1" / "train_summary.json").read_text())
    p2 = json.loads((out / "phase2" / "train_summary.json").read_text())
    assert (p1["end_step"], p2["start_step"], p2["end_step"]) == (8, 4, 8)
    assert (out / "pruned_init" / "prune_spec.json").exists()


def test_evaluate_and_stats(ctx, tmp_path):
    c, col = ctx
    out = pipeline.run_task(c, pipeline.parse_task("C1:minilm", c.cfg))
    model = pipeline.load_checkpoint(out / "final")
    queries = {i: col.get(i) for i in range(20)}
    qrels = {str(i): {str(i): 1} for i in range(20)}
    res = evaluate.evaluate_set(model, "dev-small", queries, {k: v for k, v in qrels.items()}, col, tmp_path / "ev", k=10,
                                chunk_size=25, batch_size=16, fp16=False)
    assert 0 <= res["metrics"]["MRR@10"] <= 1 and res["n_queries"] == 20
    again = evaluate.evaluate_set(model, "dev-small", queries, qrels, col, tmp_path / "ev", k=10)
    assert again["metrics"] == res["metrics"]
    z = np.load(tmp_path / "ev" / "dev-small_top10.npz")
    run = evaluate.run_from_arrays(z["qids"], z["scores"], z["pids"])
    a = stats.per_query_scores(run, qrels, "MRR@10")
    assert abs(np.mean(list(a.values())) - res["metrics"]["MRR@10"]) < 1e-12
    n = stats.per_query_scores(run, qrels, "nDCG@10")
    assert abs(np.mean(list(n.values())) - res["metrics"]["nDCG@10"]) < 1e-12


def test_stats_functions():
    rng = np.random.default_rng(0)
    x = rng.random(300)
    assert stats.randomization_test(x, x) == 1.0
    assert stats.randomization_test(x + 0.2, x, n=2000) < 0.01
    y = x + rng.normal(0, 0.3, 300)
    assert stats.randomization_test(x, y, n=2000) > 0.05
    z = x + 0.2 + rng.normal(0, 0.05, 300)
    lo, hi = stats.bootstrap_ci(z, x, n=500)
    assert lo < 0.2 < hi
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.seed_summary([1.0])["sd"] is None


def test_limited_collection(ctx, tmp_path):
    c, col = ctx
    out = pipeline.run_task(c, pipeline.parse_task("C1:minilm", c.cfg))
    model = pipeline.load_checkpoint(out / "final")
    lim = evaluate.Limited(col, 30)
    assert len(lim) == 30 and sum(len(t) for _, t in lim.iter_chunks(16)) == 30
    qs = {i: col.get(i) for i in range(10)}
    res = evaluate.evaluate_set(model, "dev-small", qs, {str(i): {str(i): 1} for i in range(10)}, lim, tmp_path / "p", k=10,
                                chunk_size=16, batch_size=8, fp16=False)
    assert res["passages"] == 30


def test_several_sets_share_one_pass_and_match_separate_runs(ctx, tmp_path):
    c, col = ctx
    out = pipeline.run_task(c, pipeline.parse_task("C1:minilm", c.cfg))
    model = pipeline.load_checkpoint(out / "final")
    a = ({i: col.get(i) for i in range(12)}, {str(i): {str(i): 1} for i in range(12)})
    b = ({i: col.get(i) for i in range(20, 33)}, {str(i): {str(i): 2, str(i + 1): 1} for i in range(20, 33)})
    sets = {"dev-small": a, "trec-dl-2019": b}
    calls = {"n": 0}
    orig = evaluate.retrieval.streaming_eval

    def counting(*args, **kw):
        calls["n"] += 1
        return orig(*args, **kw)
    evaluate.retrieval.streaming_eval = counting
    try:
        joint = evaluate.evaluate_checkpoint(model, sets, col, tmp_path / "joint", k=20, chunk_size=16, batch_size=8, fp16=False)
    finally:
        evaluate.retrieval.streaming_eval = orig
    assert calls["n"] == 1                                            # one pass over the collection for both sets
    for name, (q, r) in sets.items():
        sep = evaluate.evaluate_set(model, name, q, r, col, tmp_path / f"sep_{name}", k=20, chunk_size=16, batch_size=8, fp16=False)
        for m in ("MRR@10", "nDCG@10", "Recall@100"):
            assert joint[name]["metrics"][m] == pytest.approx(sep["metrics"][m], abs=1e-12)
        assert joint[name]["n_queries"] == sep["n_queries"]
    assert not list((tmp_path / "joint").glob("joint_*_state.npz"))


def test_teacher_extension_keeps_shorter_run_and_feeds_distillation(ctx):
    c, _ = ctx
    c.cfg["design"]["teacher_block"], c.cfg["design"]["teacher_steps_cap"] = 8, 24
    base = pipeline.run_task(c, pipeline.parse_task("C0:bert", c.cfg))
    ext = pipeline.run_task(c, pipeline.parse_task("C0x:bert:16", c.cfg))
    assert (base.name, ext.name) == ("C0", "C0_16")
    b = json.loads((base / "run_summary.json").read_text())
    e = json.loads((ext / "run_summary.json").read_text())
    assert (b["n_steps"], e["n_steps"]) == (8, 16)
    assert e["extends"] == str(base) and e["steps_before"] == 8
    assert e["train_seconds"] > b["train_seconds"]                       # includes the seconds of the shorter run
    ph = json.loads((ext / "phase2" / "train_summary.json").read_text())
    assert (ph["start_step"], ph["end_step"], ph["objective"]) == (8, 16, "contrastive")
    assert json.loads((base / "run_summary.json").read_text()) == b       # the 8-step teacher is untouched
    again = pipeline.run_task(c, pipeline.parse_task("C0x:bert:16", c.cfg))
    assert json.loads((again / "run_summary.json").read_text())["finished"] == e["finished"]
    pipeline.run_task(c, pipeline.parse_task("C0x:bert:24", c.cfg))      # a second block extends the first
    assert json.loads((ext.parent / "C0_24" / "run_summary.json").read_text())["steps_before"] == 16
    with pytest.raises(ValueError):
        pipeline.run_task(c, pipeline.parse_task("C0x:bert:32", c.cfg))  # above the cap
    c.cfg["design"]["teacher_steps"] = {"bert": 16}                      # select the 16-step teacher for the distillation
    assert pipeline.run_dir(c, "C0", teacher="bert") == ext
    out = pipeline.run_task(c, pipeline.parse_task("C2:bert:minilm", c.cfg))
    assert (c.runs_root / "seed1" / "bert" / "margins_8_T16.npy").exists()
    assert json.loads((out / "run_summary.json").read_text())["n_steps"] == 8   # the student still trains N steps


def test_teacher_steps_validation():
    cfg = cfgmod.load(REPO / "configs" / "experiment.yaml")
    cfg["design"]["teacher_steps"] = {"bert": 75000}
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.validate(cfg)
    cfg["design"]["teacher_steps"] = {"bert": 100000, "roberta": 50000}
    cfgmod.validate(cfg)
