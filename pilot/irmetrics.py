"""irmetrics.py -- small, dependency-free IR metrics, cross-checked against ir_measures.

run:   {qid: {docid: score}}      qrels: {qid: {docid: graded_relevance}}
Ranking: score descending, ties broken by docid ascending (ties should be avoided in checks;
trec_eval breaks ties differently, so cross-checks use tie-free scores).

Run `python irmetrics.py --selftest` to verify against hand-computed values (and ir_measures if installed).
"""
import math


def _ranked(scores):
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def mrr_at_k(run, qrels, k=10, rel_threshold=1):
    """Mean over *all queries in qrels* of 1/rank of first relevant doc within top-k (0 if none)."""
    total = 0.0
    for qid, rels in qrels.items():
        rr = 0.0
        for rank, d in enumerate(_ranked(run.get(qid, {}))[:k], start=1):
            if rels.get(d, 0) >= rel_threshold:
                rr = 1.0 / rank
                break
        total += rr
    return total / len(qrels)


def recall_at_k(run, qrels, k=1000, rel_threshold=1):
    """Mean over queries of (relevant retrieved in top-k) / (total relevant). Queries with no relevant docs are skipped."""
    vals = []
    for qid, rels in qrels.items():
        relevant = {d for d, r in rels.items() if r >= rel_threshold}
        if not relevant:
            continue
        got = set(_ranked(run.get(qid, {}))[:k]) & relevant
        vals.append(len(got) / len(relevant))
    return sum(vals) / len(vals)


def ndcg_at_k(run, qrels, k=10):
    """nDCG with linear gain (gain = relevance label) and log2(rank+1) discount, as in trec_eval."""
    vals = []
    for qid, rels in qrels.items():
        gains = [rels.get(d, 0) for d in _ranked(run.get(qid, {}))[:k]]
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        ideal = sorted(rels.values(), reverse=True)[:k]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
        if idcg > 0:
            vals.append(dcg / idcg)
    return sum(vals) / len(vals)


def evaluate(run, qrels, mrr_k=10, recall_ks=(100, 1000), ndcg_k=10):
    out = {f"MRR@{mrr_k}": mrr_at_k(run, qrels, mrr_k), f"nDCG@{ndcg_k}": ndcg_at_k(run, qrels, ndcg_k)}
    for k in recall_ks:
        out[f"Recall@{k}"] = recall_at_k(run, qrels, k)
    return out


def cross_check(run, qrels, tol=1e-9):
    """Compare our metrics with ir_measures (pytrec_eval-free backend). Returns dict of differences, or None."""
    try:
        import ir_measures
        from ir_measures import RR, R, nDCG
    except ImportError:
        return None
    qr = [ir_measures.Qrel(q, d, r) for q, ds in qrels.items() for d, r in ds.items()]
    sc = [ir_measures.ScoredDoc(q, d, s) for q, ds in run.items() for d, s in ds.items()]
    ref = ir_measures.calc_aggregate([RR @ 10, R @ 100, nDCG @ 10], qr, sc)
    ours = {"RR@10": mrr_at_k(run, qrels, 10), "R@100": recall_at_k(run, qrels, 100), "nDCG@10": ndcg_at_k(run, qrels, 10)}
    return {str(m): {"ours": ours[str(m)], "ir_measures": v, "abs_diff": abs(ours[str(m)] - v)} for m, v in ref.items()}


def _selftest():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1, "c": 1}, "q3": {"z": 1}}
    run = {"q1": {"x": 0.9, "a": 0.8, "y": 0.1},         # first relevant at rank 2 -> RR 0.5
           "q2": {"b": 0.9, "x": 0.8, "c": 0.7},         # first relevant at rank 1 -> RR 1.0
           "q3": {"x": 0.9, "y": 0.8}}                   # none retrieved -> RR 0
    assert abs(mrr_at_k(run, qrels, 10) - (0.5 + 1.0 + 0.0) / 3) < 1e-12
    assert abs(mrr_at_k(run, qrels, 1) - (0.0 + 1.0 + 0.0) / 3) < 1e-12     # cut-off matters
    assert abs(recall_at_k(run, qrels, 100) - (1.0 + 1.0 + 0.0) / 3) < 1e-12
    assert abs(recall_at_k(run, qrels, 2) - (1.0 + 0.5 + 0.0) / 3) < 1e-12  # q2: only b in top-2
    # nDCG q1: gains [0,1] -> dcg = 1/log2(3); ideal [1] -> 1.0
    exp_q1 = (1 / math.log2(3)) / 1.0
    exp_q2 = (1 / math.log2(2) + 0 + 1 / math.log2(4)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert abs(ndcg_at_k(run, qrels, 10) - (exp_q1 + exp_q2 + 0.0) / 3) < 1e-12
    print("hand-computed checks: OK")
    chk = cross_check(run, qrels)
    if chk is None:
        print("ir_measures not installed: cross-check skipped")
    else:
        for m, v in chk.items():
            print(f"  {m}: ours={v['ours']:.6f} ir_measures={v['ir_measures']:.6f} diff={v['abs_diff']:.2e}")
        assert all(v["abs_diff"] < 1e-9 for v in chk.values()), "mismatch with ir_measures"
        print("ir_measures cross-check: OK")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
