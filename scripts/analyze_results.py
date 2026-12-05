"""analyze_results.py -- from finished runs to the tables, comparisons and figure of Chapter 4.

    python scripts/analyze_results.py --runs-root <runs_root>/seed42 --data-root <data> --cpu results/cpu_seed42.jsonl.summary.json \
        --out results/seed42

Writes (all derived from files the runs and measurements wrote; nothing is typed in by hand):
  results.csv          one row per model: configuration, teacher, student, level, parameters, size, MRR@10, nDCG@10, Recall@k, optimisation
                       hours, and (if --cpu is given) the CPU measurements
  comparisons.csv      paired comparisons on the per-query MRR@10 of dev-small (randomisation test, bootstrap CI, Holm-adjusted p)
  table_main.tex       the main results table as a LaTeX fragment (booktabs)
  tradeoff.png / .pdf  MRR@10 against query latency, one marker per model (if --cpu is given)
  summary.json         counts and the exact comparison list, for the log

The comparisons are those that answer the research questions: C2 vs C1 (distillation), C3 vs C1 (pruning, 'cost of pruning'),
C4 vs C3 and C5 vs C3 (sequential vs pruning only), C4 vs C2 (sequential vs distillation only), C4 vs C5 (order), and each student
against its teacher (C1 vs C0 of the teacher it is paired with). Seeds: with more than one seed directory, give --runs-root once per seed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "pilot"))


def collect(root: Path) -> list[dict]:
    rows = []
    for sp in sorted(root.rglob("run_summary.json")):
        if "_smoke" in sp.parts:
            continue
        run = sp.parent
        s = json.loads(sp.read_text(encoding="utf-8"))
        m = run / "eval" / "dev-small_metrics.json"
        met = json.loads(m.read_text(encoding="utf-8")) if m.exists() else None
        rows.append(dict(run=run, task=s["task"], teacher=s.get("teacher") or (s.get("model") if s["task"] == "C0" else None),
                         student=s.get("student") or (s.get("model") if s["task"] == "C1" else None), level=s.get("level"),
                         params_total=s["params_total"], params_non_embedding=s["params_non_embedding"],
                         n_layers=s["structure"]["n_layers"], train_h=(s["train_seconds"] + s.get("source_train_seconds", 0)) / 3600.0,
                         metrics=met["metrics"] if met else None))
    return rows


def key(r: dict) -> str:
    return ":".join(str(x) for x in (r["task"], r["teacher"], r["student"], r["level"]) if x)


def comparisons(rows: list[dict]) -> list[tuple[str, dict, dict]]:
    """(label, a, b): the difference a - b is tested."""
    idx = {(r["task"], r["teacher"], r["student"], r["level"]): r for r in rows}
    out = []
    teachers = sorted({r["teacher"] for r in rows if r["task"] == "C2"})
    students = sorted({r["student"] for r in rows if r["student"]})
    levels = sorted({r["level"] for r in rows if r["level"]})
    for s in students:
        c1 = idx.get(("C1", None, s, None))
        for t in teachers:
            c2 = idx.get(("C2", t, s, None))
            c0 = idx.get(("C0", t, None, None))
            if c1 and c2:
                out.append((f"C2 vs C1 | {t}->{s}", c2, c1))
            if c0 and c2:
                out.append((f"C2 vs C0 | {t}->{s}", c2, c0))
            for lv in levels:
                c3, c4, c5 = idx.get(("C3", None, s, lv)), idx.get(("C4", t, s, lv)), idx.get(("C5", t, s, lv))
                if c4 and c3:
                    out.append((f"C4 vs C3 | {t}->{s} {lv}", c4, c3))
                if c5 and c3:
                    out.append((f"C5 vs C3 | {t}->{s} {lv}", c5, c3))
                if c4 and c2:
                    out.append((f"C4 vs C2 | {t}->{s} {lv}", c4, c2))
                if c4 and c5:
                    out.append((f"C4 vs C5 | {t}->{s} {lv}", c4, c5))
        for lv in levels:
            c3 = idx.get(("C3", None, s, lv))
            if c1 and c3:
                out.append((f"C3 vs C1 | {s} {lv}", c3, c1))
    return out


def per_query(run: Path, qrels: dict) -> dict:
    from dr_compress import evaluate, stats
    z = np.load(run / "eval" / "dev-small_top1000.npz")
    qr = {k: v for k, v in qrels.items()}
    r = evaluate.run_from_arrays(z["qids"], z["scores"], z["pids"])
    return stats.per_query_scores(r, qr, "MRR@10", 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--cpu", default=None, help="the .summary.json written by final_cpu_measure.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--permutations", type=int, default=100_000)
    ap.add_argument("--bootstrap", type=int, default=10_000)
    a = ap.parse_args(argv)

    from dr_compress import config as cfgmod
    from dr_compress import evaluate, stats
    cfg = cfgmod.load(REPO / "configs" / "experiment.yaml")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in collect(Path(a.runs_root)) if r["metrics"]]
    if not rows:
        print("no evaluated runs found (run scripts/evaluate_run.py first)")
        return 2
    cpu = json.loads(Path(a.cpu).read_text(encoding="utf-8")) if a.cpu else {}
    for r in rows:
        c = cpu.get(str(r["run"]))
        r["cpu"] = c

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "config", "teacher", "student", "level", "layers", "params_total", "params_non_embedding", "MRR@10", "nDCG@10",
                    "Recall@100", "Recall@1000", "train_hours", "size_mb", "query_ms_min_of_medians", "passages_per_s", "peak_gib"])
        for r in sorted(rows, key=key):
            m, c = r["metrics"], r["cpu"] or {}
            w.writerow([key(r), r["task"], r["teacher"] or "", r["student"] or "", r["level"] or "", r["n_layers"], r["params_total"],
                        r["params_non_embedding"], f"{m['MRR@10']:.4f}", f"{m['nDCG@10']:.4f}", f"{m['Recall@100']:.4f}",
                        f"{m['Recall@1000']:.4f}", f"{r['train_h']:.2f}", f"{c.get('size_mb', ''):.1f}" if c else "",
                        f"{c.get('query_ms_min_of_medians', ''):.2f}" if c else "", f"{c.get('passages_per_s_max', ''):.0f}" if c else "",
                        f"{c.get('peak_gib_max', ''):.2f}" if c else ""])

    qrels = evaluate.load_qrels(Path(a.data_root) / cfg["data"]["dev_qrels"])
    cache: dict = {}
    comps = comparisons(rows)
    res = []
    for label, ra, rb in comps:
        for r in (ra, rb):
            if r["run"] not in cache:
                cache[r["run"]] = per_query(r["run"], qrels)
        res.append((label, stats.compare(cache[ra["run"]], cache[rb["run"]], a.permutations, a.bootstrap)))
    adj = stats.holm([r["p_randomization"] for _, r in res]) if res else []
    with open(out / "comparisons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "n_queries", "mean_a", "mean_b", "diff", "ci95_low", "ci95_high", "p_randomization", "p_holm", "dz"])
        for (label, r), p in zip(res, adj):
            w.writerow([label, r["n_queries"], f"{r['mean_a']:.4f}", f"{r['mean_b']:.4f}", f"{r['diff']:+.4f}", f"{r['ci95'][0]:+.4f}",
                        f"{r['ci95'][1]:+.4f}", f"{r['p_randomization']:.5f}", f"{p:.5f}", f"{r['dz']:+.3f}"])

    with open(out / "table_main.tex", "w", encoding="utf-8") as f:
        f.write("% generated by scripts/analyze_results.py; do not edit by hand\n\\begin{tabular}{llllrrrr}\n\\toprule\n"
                "Config & Teacher & Student & Level & Layers & Params (M) & MRR@10 & nDCG@10 \\\\\n\\midrule\n")
        for r in sorted(rows, key=key):
            m = r["metrics"]
            f.write(f"{r['task']} & {r['teacher'] or '--'} & {r['student'] or '--'} & {r['level'] or '--'} & {r['n_layers']} & "
                    f"{r['params_total'] / 1e6:.1f} & {m['MRR@10']:.3f} & {m['nDCG@10']:.3f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    if cpu:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        marks = {"C0": "s", "C1": "o", "C2": "D", "C3": "^", "C4": "v", "C5": "P"}
        for r in rows:
            c = r["cpu"]
            if not c:
                continue
            ax.scatter(c["query_ms_min_of_medians"], r["metrics"]["MRR@10"], marker=marks[r["task"]], s=42,
                       facecolors="none" if r["task"] in ("C0", "C1") else "C0", edgecolors="C0", linewidths=1.2)
            ax.annotate(r["task"] + (f" {r['level']}" if r["level"] else ""), (c["query_ms_min_of_medians"], r["metrics"]["MRR@10"]),
                        textcoords="offset points", xytext=(4, 3), fontsize=7)
        ax.set_xlabel("Query encoding latency, one thread (ms, minimum over rounds of the median)")
        ax.set_ylabel("MRR@10, MS MARCO dev-small")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "tradeoff.png", dpi=200)
        fig.savefig(out / "tradeoff.pdf")
    (out / "summary.json").write_text(json.dumps(dict(n_models=len(rows), n_comparisons=len(res), comparisons=[c[0] for c in res],
                                                      permutations=a.permutations, bootstrap=a.bootstrap), indent=2), encoding="utf-8")
    print(f"{len(rows)} models, {len(res)} paired comparisons -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
