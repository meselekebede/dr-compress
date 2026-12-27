"""Does a checkpoint trained on Kaggle (GPU, fp16, transformers 5.24.0) give the same retrieval scores on THIS machine (CPU, fp32)?

Run on the laptop with the project virtual environment, before any CPU measurement (decision 25 Dec 2026):

    python scripts/verify_checkpoint_cpu.py --run <runs>/seed42/bert/C0 --data-root "H:/My Drive/Thesis/thesis_data/msmarco_passage/raw"

It takes the saved Kaggle retrieval of dev-small (<run>/eval/dev-small_top1000.npz, scores computed on the GPU in fp16), picks a fixed random
sample of queries, re-encodes those queries and their top passages on the CPU in fp32 and compares the two sets of scores and the ranking.
Nothing is trained and nothing is written but one JSON record (<run>/eval/laptop_check.json, or --out).

What it can and cannot show: agreement of the scores to the size of fp16 rounding, and the same order of the top passages, shows that the
checkpoint loads and computes the same function under the laptop's library versions. It does not test retrieval over the whole collection.
The thresholds below are provisional values for reading the numbers, not scientific constants; the numbers themselves are recorded.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ranks(x):
    """Average ranks (1 = smallest), ties handled, no scipy needed."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def compare(kaggle_scores, kaggle_pids, laptop_scores):
    """Per-query comparison of two score matrices over the same passages (rows: queries, columns: the Kaggle top passages)."""
    diff = np.abs(laptop_scores - kaggle_scores)
    top1 = np.mean(np.argmax(laptop_scores, 1) == np.argmax(kaggle_scores, 1))
    top5 = []
    for k, l in zip(kaggle_scores, laptop_scores):
        a, b = set(np.argsort(-k)[:5]), set(np.argsort(-l)[:5])
        top5.append(len(a & b) / 5)
    rho = [spearman(k, l) for k, l in zip(kaggle_scores, laptop_scores)]
    return dict(max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()), top1_agreement=float(top1),
                top5_overlap_mean=float(np.mean(top5)), spearman_mean=float(np.nanmean(rho)), spearman_min=float(np.nanmin(rho)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory (with final/) or a final/ directory")
    ap.add_argument("--data-root", required=True, help="folder with collection.tsv and queries.dev.small.tsv")
    ap.add_argument("--npz", default=None, help="Kaggle retrieval (default <run>/eval/dev-small_top1000.npz)")
    ap.add_argument("--queries-file", default="queries.dev.small.tsv")
    ap.add_argument("--n-queries", type=int, default=50)
    ap.add_argument("--top", type=int, default=20, help="passages per query taken from the Kaggle ranking")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-score-diff", type=float, default=0.01, help="provisional: fp16 on GPU against fp32 on CPU")
    ap.add_argument("--min-top1", type=float, default=0.9, help="provisional")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import torch
    import transformers

    from dr_compress import data, pipeline
    from dr_compress.retrieval import encode_texts

    torch.set_num_threads(a.threads)
    run = Path(a.run)
    ck = run / "final" if (run / "final").exists() else run
    base = ck.parent if ck.name == "final" else ck
    npz = Path(a.npz) if a.npz else base / "eval" / "dev-small_top1000.npz"
    if not npz.exists():
        print(f"no Kaggle retrieval at {npz}: evaluate this run on Kaggle first (MODE = 'eval')")
        return 2
    root = Path(a.data_root)
    z = np.load(npz)
    qids, scores, pids = z["qids"], z["scores"], z["pids"]
    rng = np.random.default_rng(a.seed)
    pick = np.sort(rng.choice(len(qids), size=min(a.n_queries, len(qids)), replace=False))
    queries = data.read_queries(root / a.queries_file)
    col = data.Collection(root / "collection.tsv", offsets_cache=root / "collection.offsets.npy")

    model = pipeline.load_checkpoint(ck).eval()
    model = model.to("cpu").float()
    k_scores, k_pids = scores[pick, :a.top].astype(np.float64), pids[pick, :a.top]
    uniq = np.unique(k_pids)
    index = {int(p): i for i, p in enumerate(uniq)}
    t0 = time.time()
    q_emb = encode_texts(model, [queries[int(qids[i])] for i in pick], "q", a.batch_size, fp16=False)
    d_emb = encode_texts(model, [col.get(int(p)) for p in uniq], "p", a.batch_size, fp16=False)
    seconds = time.time() - t0
    laptop = np.stack([(q_emb[j] @ d_emb[[index[int(p)] for p in k_pids[j]]].T).numpy() for j in range(len(pick))]).astype(np.float64)

    res = compare(k_scores, k_pids, laptop)
    sha = sha256(ck / "model.safetensors") if (ck / "model.safetensors").exists() else None
    summary = base / "run_summary.json"
    recorded = None
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        recorded = next((v for k, v in s.items() if "sha" in k.lower() and isinstance(v, str)), None)
    rec = dict(run=str(base), n_queries=int(len(pick)), top=a.top, n_passages_encoded=int(len(uniq)), seed=a.seed, seconds=round(seconds, 1),
               threads=a.threads, results=res, model_sha256=sha, recorded_sha256=recorded, sha_matches_summary=(sha == recorded if recorded else None),
               passed=bool(res["max_abs_diff"] <= a.max_score_diff and res["top1_agreement"] >= a.min_top1),
               thresholds=dict(max_score_diff=a.max_score_diff, min_top1=a.min_top1, status="provisional"),
               environment=dict(python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
                                torch=torch.__version__, transformers=transformers.__version__))
    out = Path(a.out) if a.out else base / "eval" / "laptop_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))
    print("PASS (provisional thresholds)" if rec["passed"] else "DIFFERS: read the numbers before any CPU measurement")
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
