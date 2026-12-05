"""Regression test for the tie-break convention: with exact score ties, our metrics must equal pytrec_eval (trec_eval)."""
import random

import pytest

import irmetrics

pytrec_eval = pytest.importorskip("pytrec_eval")


def make(seed, nq=300):
    rnd = random.Random(seed)
    run, qrels = {}, {}
    for q in range(nq):
        docs = [str(rnd.randrange(10_000_000)) for _ in range(40)]
        scores = {d: float(rnd.randrange(6)) for d in docs}                       # few distinct values: many exact ties
        run[str(q)] = scores
        rel = rnd.sample(docs, rnd.randint(1, 3))
        qrels[str(q)] = {d: rnd.choice([1, 1, 2]) for d in rel}
    return run, qrels


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_metrics_equal_pytrec_eval_under_ties(seed):
    run, qrels = make(seed)
    cc = irmetrics.cross_check_pytrec(run, qrels)
    for name, v in cc.items():
        assert v["abs_diff"] < 1e-12, (name, v)
