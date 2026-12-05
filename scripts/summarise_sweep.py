"""summarise_sweep.py -- table of a cpu_sweep.jsonl: per grid point and thread count, the median over rounds of the per-round
median query latency, with the range over rounds (the spread tells how much machine drift there was), passages/s, parameters,
size and peak process memory.   python scripts/summarise_sweep.py logs/cpu_sweep_minilm.jsonl [--csv out.csv]"""
import argparse, csv, json, statistics, sys
from collections import defaultdict


def summarise(path):
    g = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        s = r["structure"]
        g[(r["threads"], s["n_layers"], s["ffn"][0], s["heads"][0])].append(r)
    rows = []
    for (t, L, w, h), rs in sorted(g.items(), key=lambda kv: (kv[0][0], -kv[0][1], -kv[0][2], -kv[0][3])):
        q = [r["query_ms"]["median_ms"] for r in rs]
        pp = [r["passages_per_s"] for r in rs]
        rows.append(dict(threads=t, layers=L, ffn=w, heads=h, rounds=len(rs), query_ms_median=statistics.median(q), query_ms_min=min(q),
                         query_ms_max=max(q), passages_per_s=statistics.median(pp), probe_ms=statistics.median([(r.get('probe_ms_before',0) + r.get('probe_ms_after',0)) / 2 for r in rs]), params_non_embedding_M=rs[0]["params_non_embedding"] / 1e6,
                         fp32_MB=rs[0]["fp32_bytes"] / 2**20, peak_process_MB=max(r["peak_process_bytes"] for r in rs) / 2**20))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = summarise(a.path)
    print(f"{'thr':>3} {'L':>2} {'ffn':>5} {'hd':>3} {'n':>2} {'query ms (min-max over rounds)':>32} {'pass/s':>7} {'nonemb M':>9} {'MB fp32':>8} {'peak MB':>8} {'probe ms':>8}")
    for r in rows:
        print(f"{r['threads']:>3} {r['layers']:>2} {r['ffn']:>5} {r['heads']:>3} {r['rounds']:>2} "
              f"{r['query_ms_median']:>8.1f} ({r['query_ms_min']:.1f}-{r['query_ms_max']:.1f}){'':>12} {r['passages_per_s']:>7.0f} "
              f"{r['params_non_embedding_M']:>9.1f} {r['fp32_MB']:>8.1f} {r['peak_process_MB']:>8.0f} {r['probe_ms']:>8.1f}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
