"""Score a saved top-k run (npz with qids, scores, pids) on dev-small and compare with a published reference. CPU only.

Same computation as Section 4 of eval_validation_colab.ipynb, so it can be run without a GPU:
  python scripts/score_run_npz.py --npz top1000_dev_small.npz --qrels qrels.dev.small.tsv --out eval_validation_results.json \
      --ref MRR@10=0.323 --ref Recall@1000=0.957 --tol 0.010
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
import irmetrics  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True); ap.add_argument("--qrels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ref", action="append", default=[], help="metric=value, e.g. MRR@10=0.323")
    ap.add_argument("--tol", type=float, default=0.010)
    a = ap.parse_args(argv)
    z = np.load(a.npz)
    qids, scores, pids = z["qids"], z["scores"], z["pids"]
    run = {str(q): {str(int(p)): float(s) for p, s in zip(pids[i], scores[i])} for i, q in enumerate(qids)}
    qrels = {}
    for line in open(a.qrels, encoding="utf-8"):
        q, _, p, r = line.split()
        if int(r) > 0:
            qrels.setdefault(q, {})[p] = int(r)
    ours = irmetrics.evaluate(run, qrels, mrr_k=10, recall_ks=(100, 1000), ndcg_k=10)
    cc = irmetrics.cross_check_pytrec(run, qrels)          # authoritative (trec_eval tie-break)
    cc_irm = irmetrics.cross_check(run, qrels)             # informational: ir_measures' own RR uses a different tie rule
    ref = {k: float(v) for k, v in (x.split("=") for x in a.ref)}
    checks = {m: dict(ours=ours[m], published=v, abs_diff=abs(ours[m] - v), ok=abs(ours[m] - v) <= a.tol) for m, v in ref.items()}
    mismatch = [k for k, v in (cc or {}).items() if v["abs_diff"] > 1e-6]
    irm_diff = {k: v["abs_diff"] for k, v in (cc_irm or {}).items()}
    verdict = "PASS" if (checks and all(c["ok"] for c in checks.values()) and cc is not None and not mismatch) else "NOT ACCEPTED"
    out = dict(n_queries=len(qids), n_qrels_queries=len(qrels), metrics=ours, cross_check_pytrec_eval=cc, cross_check_ir_measures_informational=irm_diff, vs_published=checks,
               cross_check_mismatches=mismatch, tolerance=a.tol, verdict=verdict)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
