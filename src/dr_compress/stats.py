"""Statistical analysis (Chapter 3, "Statistical analysis").

Comparisons between two configurations are paired on the same queries: per-query scores are compared with a two-sided paired
randomisation (sign-flip) test, with a paired bootstrap confidence interval for the mean difference as a check. Smucker et al. (2007)
found the randomisation test, the bootstrap test and the t-test in close agreement for retrieval evaluation. Many pairwise comparisons
are corrected with the Holm procedure. Variability due to training is reported from repeated seeds, where there are any.

Nothing here decides what is "significant enough": the practical size of a difference is judged against the thresholds of the thesis.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
try:
    import irmetrics
except ImportError:
    sys.path.insert(0, str(REPO / "pilot"))
    import irmetrics


def per_query_scores(run: dict, qrels: dict, metric: str = "MRR@10", threshold: int = 1) -> dict[str, float]:
    """Per-query RR@10 or nDCG@10 with the same ranking and tie rule as irmetrics (the trec_eval convention)."""
    out = {}
    for qid, rels in qrels.items():
        if not any(v >= threshold for v in rels.values()):
            continue
        ranked = irmetrics._ranked(run.get(qid, {}))[:10]
        if metric == "MRR@10":
            rr = 0.0
            for rank, d in enumerate(ranked, start=1):
                if rels.get(d, 0) >= threshold:
                    rr = 1.0 / rank
                    break
            out[qid] = rr
        elif metric == "nDCG@10":
            gains = [rels.get(d, 0) for d in ranked]
            dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
            ideal = sorted(rels.values(), reverse=True)[:10]
            idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
            out[qid] = dcg / idcg if idcg > 0 else 0.0
        else:
            raise ValueError(metric)
    return out


def aligned(a: dict, b: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The queries both runs were scored on, in a fixed order, as two arrays."""
    keys = sorted(set(a) & set(b))
    if not keys:
        raise ValueError("no common queries")
    return keys, np.array([a[k] for k in keys], dtype=float), np.array([b[k] for k in keys], dtype=float)


def randomization_test(x: np.ndarray, y: np.ndarray, n: int = 100_000, seed: int = 0, chunk: int = 2000) -> float:
    """Two-sided paired randomisation test of the mean difference: random sign flips of the per-query differences.
    p = (1 + #{|mean of flipped| >= |observed|}) / (1 + n), the usual add-one estimate, never exactly zero."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if len(d) == 0:
        raise ValueError("empty")
    obs = abs(d.mean())
    if obs == 0.0 or not np.any(d):
        return 1.0
    rng = np.random.default_rng(seed)
    ge, done = 0, 0
    while done < n:
        m = min(chunk, n - done)
        signs = rng.integers(0, 2, size=(m, len(d)), dtype=np.int8) * 2 - 1
        means = np.abs((signs * d).mean(axis=1))
        ge += int((means >= obs - 1e-15).sum())
        done += m
    return (1 + ge) / (1 + n)


def bootstrap_ci(x: np.ndarray, y: np.ndarray, n: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean paired difference (resampling queries)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order given."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adj[i] = min(1.0, running)
    return adj


def effect_size_dz(x: np.ndarray, y: np.ndarray) -> float:
    """Standardised mean difference of paired scores (mean of differences / sd of differences)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    sd = d.std(ddof=1) if len(d) > 1 else 0.0
    return float(d.mean() / sd) if sd > 0 else 0.0


def compare(a: dict, b: dict, n_perm: int = 100_000, n_boot: int = 10_000, seed: int = 0) -> dict:
    """a, b: {qid: score}. Difference is a - b."""
    keys, x, y = aligned(a, b)
    lo, hi = bootstrap_ci(x, y, n_boot, seed)
    return dict(n_queries=len(keys), mean_a=float(x.mean()), mean_b=float(y.mean()), diff=float((x - y).mean()),
                ci95=(lo, hi), p_randomization=randomization_test(x, y, n_perm, seed), dz=effect_size_dz(x, y))


def seed_summary(values: list[float]) -> dict:
    """Mean and sample standard deviation across seeds (sd is None for one seed: only query-sampling variability is then known)."""
    v = np.asarray(values, dtype=float)
    return dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None)


def retained_fraction(student_metric: float, teacher_metric: float) -> float:
    """Share of the teacher's effectiveness kept by a compressed model (the 90 % rule of the deployment thresholds)."""
    return student_metric / teacher_metric if teacher_metric else float("nan")
