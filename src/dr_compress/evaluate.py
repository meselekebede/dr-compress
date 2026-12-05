"""Effectiveness evaluation of one checkpoint against the FULL collection (Chapter 3, "Evaluation protocol").

The collection is encoded chunk by chunk on the GPU and scored exactly against all query embeddings with a running top-k
(``retrieval.streaming_eval``), so no index is built. The top-k run is saved and scored with the project's metric code, which was
validated against pytrec_eval (tie rule of trec_eval) and, for one published model, against its reported MRR@10 and Recall@1000.

Relevance thresholds: MS MARCO dev-small has binary labels (threshold 1). The TREC Deep Learning passage judgements use four levels
and only the two highest count as relevant for the binary measures MRR@10 and Recall@k, so those sets use threshold 2; nDCG@10 uses
the graded labels. Queries without a relevant passage at the threshold are left out, as in the track's own evaluation.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
try:
    import irmetrics
except ImportError:                                            # pilot/ is not an installed package
    sys.path.insert(0, str(REPO / "pilot"))
    import irmetrics

from . import data, retrieval

SETS = {                                                       # name -> relevance threshold for the binary measures
    "dev-small": 1,
    "trec-dl-2019": 2,
    "trec-dl-2020": 2,
}


class Limited:
    """The first ``n`` passages of a collection. ONLY for checking the pipeline: relevant passages outside the subset are missing, so the
    metrics are not results and are written to a separate folder (see scripts/evaluate_run.py --limit-passages)."""

    def __init__(self, collection, n: int):
        self.c, self.n = collection, min(int(n), len(collection))

    def __len__(self):
        return self.n

    def iter_chunks(self, chunk_size: int, start: int = 0, stop=None):
        return self.c.iter_chunks(chunk_size, start=start, stop=self.n if stop is None else min(stop, self.n))


def load_qrels(path, keep_zero: bool = False) -> dict[str, dict[str, int]]:
    """TREC qrels 'qid 0 pid rel' -> {qid: {pid: rel}}. Zero labels are dropped unless keep_zero."""
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            q, _, p, r = parts[:4]
            if int(r) > 0 or keep_zero:
                qrels.setdefault(q, {})[p] = int(r)
    return qrels


def restrict_qrels(qrels: dict, threshold: int) -> dict:
    """Queries with at least one passage at or above ``threshold``."""
    return {q: r for q, r in qrels.items() if any(v >= threshold for v in r.values())}


def run_from_arrays(qids, scores, pids) -> dict:
    return {str(q): {str(int(p)): float(s) for p, s in zip(pids[i], scores[i])} for i, q in enumerate(qids)}


def score_run(run: dict, qrels: dict, threshold: int = 1, k_recall=(100, 1000), cross_check: bool = True) -> dict:
    """MRR@10, nDCG@10, Recall@k with the project's metric code, plus the pytrec_eval cross-check when installed."""
    q = restrict_qrels(qrels, threshold)
    out = {"MRR@10": irmetrics.mrr_at_k(run, q, 10, rel_threshold=threshold),
           "nDCG@10": irmetrics.ndcg_at_k(run, q, 10)}
    for k in k_recall:
        out[f"Recall@{k}"] = irmetrics.recall_at_k(run, q, k, rel_threshold=threshold)
    res = dict(metrics=out, n_queries=len(q), threshold=threshold)
    if cross_check and threshold == 1:                        # the cross-check helper uses the binary convention
        try:
            cc = irmetrics.cross_check_pytrec(run, q)
            res["cross_check_pytrec_eval"] = cc
            res["cross_check_ok"] = bool(cc is not None and all(v["abs_diff"] <= 1e-6 for v in cc.values()))
        except Exception as e:  # noqa: BLE001
            res["cross_check_error"] = repr(e)
    return res


def _finish_set(name, qids, scores, pids, qrels, collection, out_dir, k, seconds, fp16, threshold=None) -> dict:
    """Saves the top-k run of one query set and scores it."""
    out_dir = Path(out_dir)
    thr = SETS.get(name, 1) if threshold is None else threshold
    np.savez(out_dir / f"{name}_top{k}.npz", qids=np.asarray(qids, dtype=np.int64), scores=scores, pids=pids)
    res = score_run(run_from_arrays(qids, scores, pids), qrels, thr)
    res.update(set=name, k=k, seconds=seconds, passages=len(collection), fp16=fp16)
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _done(out_dir: Path, name: str, k: int) -> bool:
    return (out_dir / f"{name}_metrics.json").exists() and (out_dir / f"{name}_top{k}.npz").exists()


def evaluate_set(model, name: str, queries: dict, qrels: dict, collection, out_dir, k: int = 1000, chunk_size: int = 25_000,
                 batch_size: int = 256, fp16: bool = True, save_every: int = 10, progress=None, threshold: int | None = None) -> dict:
    """Full-collection retrieval for ONE query set, saved under out_dir as <name>_top<k>.npz and <name>_metrics.json.
    Resumable: the running top-k is written to <name>_state.npz every ``save_every`` chunks. For several sets use evaluate_checkpoint,
    which encodes the collection once for all of them."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if _done(out_dir, name, k):
        return json.loads((out_dir / f"{name}_metrics.json").read_text(encoding="utf-8"))
    qids = [q for q in queries if str(q) in qrels]
    model.eval()
    t0 = time.time()
    scores, pids = retrieval.streaming_eval(model, [queries[q] for q in qids], collection, k=k, chunk_size=chunk_size,
                                            batch_size=batch_size, fp16=fp16, state_path=out_dir / f"{name}_state.npz",
                                            save_every=save_every, progress=progress)
    res = _finish_set(name, qids, scores, pids, qrels, collection, out_dir, k, time.time() - t0, fp16, threshold)
    (out_dir / f"{name}_state.npz").unlink(missing_ok=True)
    return res


def evaluate_checkpoint(model, sets: dict, collection, out_dir, k: int = 1000, chunk_size: int = 25_000, batch_size: int = 256,
                        fp16: bool = True, save_every: int = 10, progress=None) -> dict:
    """sets: {name: (queries dict, qrels dict)}. The collection is encoded ONCE for all sets that are not finished yet: their queries
    are stacked, searched together, and the result is split again (encoding the 8.8 M passages is the expensive part, not the queries).
    Resumable through one joint state file whose name carries a hash of the stacked queries."""
    import hashlib
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = {n: sr for n, sr in sets.items() if not _done(out_dir, n, k)}
    if len(pending) == 1:
        n, (q, r) = next(iter(pending.items()))
        evaluate_set(model, n, q, r, collection, out_dir, k, chunk_size, batch_size, fp16, save_every, progress)
    elif pending:
        parts = {n: [qid for qid in q if str(qid) in r] for n, (q, r) in pending.items()}
        texts = [pending[n][0][qid] for n in pending for qid in parts[n]]
        key = hashlib.sha256("\n".join(f"{n}:{qid}" for n in pending for qid in parts[n]).encode()).hexdigest()[:12]
        state = out_dir / f"joint_{key}_state.npz"
        model.eval()
        t0 = time.time()
        scores, pids = retrieval.streaming_eval(model, texts, collection, k=k, chunk_size=chunk_size, batch_size=batch_size,
                                                fp16=fp16, state_path=state, save_every=save_every, progress=progress)
        seconds, row = time.time() - t0, 0
        for n in pending:
            m = len(parts[n])
            _finish_set(n, parts[n], scores[row:row + m], pids[row:row + m], pending[n][1], collection, out_dir, k, seconds, fp16)
            row += m
        state.unlink(missing_ok=True)
    return {n: json.loads((out_dir / f"{n}_metrics.json").read_text(encoding="utf-8")) for n in sets}


def load_set(queries_path, qrels_path) -> tuple[dict, dict]:
    return data.read_queries(queries_path), load_qrels(qrels_path)
