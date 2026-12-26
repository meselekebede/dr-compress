"""evaluate_run.py -- effectiveness of one finished run against the FULL collection (GPU recommended; Colab).

    python scripts/evaluate_run.py --run <runs_root>/seed42/bert-distilbert/C4_L1 --data-root <data> [--sets dev-small trec-dl-2019 trec-dl-2020]

Writes <run>/eval/<set>_top1000.npz and <set>_metrics.json (MRR@10, nDCG@10, Recall@100, Recall@1000, query count, cross-check against
pytrec_eval). A finished set is skipped and an interrupted retrieval resumes from <set>_state.npz.
Query and qrels files are looked up in --data-root: dev-small from the configuration; TREC DL as queries.<set>.tsv and qrels.<set>.tsv
(or give --set-files NAME=QUERIES,QRELS). Missing optional sets are reported and skipped; dev-small is required.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a run directory (with final/) or a final/ directory")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--config", default=str(REPO / "configs" / "experiment.yaml"))
    ap.add_argument("--sets", nargs="+", default=["dev-small"])
    ap.add_argument("--set-files", action="append", default=[], help="NAME=QUERIES,QRELS (paths) for a set not in the data root")
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--chunk-size", type=int, default=25_000, help="passages scored per step; 25,000 keeps the 6,980 x chunk score matrix near 0.7 GB")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-name", default="eval", help="folder of the run that receives the results (default eval/); use another name, "
                    "for example eval_select, for a protocol that is not the reported one, so that it is never mistaken for eval/")
    ap.add_argument("--limit-passages", type=int, default=None,
                    help="PIPELINE CHECK ONLY: use the first N passages; output goes to eval_partial_<N>/, never to eval/")
    a = ap.parse_args(argv)

    import torch

    from dr_compress import config as cfgmod
    from dr_compress import data, evaluate, pipeline

    cfg = cfgmod.load(a.config)
    run = Path(a.run)
    ck = run / "final" if (run / "final").exists() else run
    root = Path(a.data_root)
    files = {"dev-small": (root / cfg["data"]["dev_queries"], root / cfg["data"]["dev_qrels"])}
    for s in cfg["evaluation"].get("secondary_sets", []):
        files.setdefault(s, (root / f"queries.{s}.tsv", root / f"qrels.{s}.tsv"))
    for spec in a.set_files:
        name, _, rest = spec.partition("=")
        q, _, r = rest.partition(",")
        files[name] = (Path(q), Path(r))
    sets = {}
    for name in a.sets:
        if name not in files:
            print(f"unknown set {name!r}; known: {sorted(files)}")
            return 2
        qp, rp = files[name]
        if not (qp.exists() and rp.exists()):
            if name == "dev-small":
                print(f"missing required files: {qp} / {rp}")
                return 2
            print(f"skipping {name}: {qp.name} or {rp.name} not found in {root}")
            continue
        sets[name] = evaluate.load_set(qp, rp)
    dev = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = pipeline.load_checkpoint(ck).to(dev)
    col = data.Collection(root / cfg["data"]["collection"], offsets_cache=root / "collection.offsets.npy")
    base = ck.parent if ck.name == "final" else ck
    if a.limit_passages:
        col = evaluate.Limited(col, a.limit_passages)
        print(f"PARTIAL collection ({len(col):,} passages): pipeline check only, not a result")
    results = evaluate.evaluate_checkpoint(model, sets, col, base / (f"eval_partial_{a.limit_passages}" if a.limit_passages else a.out_name), k=a.k,
                                           chunk_size=a.chunk_size, batch_size=a.batch_size, fp16=not a.no_fp16 and dev.type == "cuda",
                                           progress=lambda n, s: print(f"  {n:,} passages, {s:.0f} s", end="\r"))
    for name, r in results.items():
        print(f"\n{name}: " + ", ".join(f"{k} {v:.4f}" for k, v in r["metrics"].items()) + f"  ({r['n_queries']} queries, cross-check ok: {r.get('cross_check_ok')})")
    print(json.dumps({n: r["metrics"] for n, r in results.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
