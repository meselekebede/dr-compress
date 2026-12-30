"""final_cpu_measure.py -- the deployment measurements of the thesis, for every finished model, on the experimental laptop.

    python scripts/final_cpu_measure.py --runs-root <runs_root>/seed42 --data-root <data> --out results/cpu_seed42.jsonl \
        --threads 1 --rounds 5 --burn-in-seconds 120 --pin

What is measured per model (Chapter 3, "Evaluation protocol"; every point in its own process, so peak memory belongs to that model):
  * serialized size on disk (model.safetensors), parameter counts, structure (layers, heads, FFN width);
  * model loading time (load_checkpoint, cold start of the process excluded: import time is not counted);
  * query-encoding latency on REAL dev-small queries (median, p95, min), batch size 1, threads as set, after a warm-up;
  * passage-encoding throughput on REAL passages (batch --passage-batch, length as in the collection, truncated at 128 tokens);
  * search time over a matrix of random vectors of the model's dimension (--search-sizes); search cost depends only on dimension and
    number of vectors, so this is valid for timing, not for effectiveness; end-to-end latency = query encoding + search (reported separately);
  * peak process memory (resident set high-water mark) and whether it stays within the 16 GiB budget;
  * a calibration probe before and after (fixed work), to show whether the machine drifted.

All rounds are interleaved in random order (shuffled models per round); the reported latency of a model is the MINIMUM over rounds of the
per-round median (the least disturbed observation; see the thesis), with the spread kept in the file. One thread is the primary setting
(four-thread timings were unusable on this laptop in the sweep of 2 Dec 2026).

Run it plugged in, in "Best performance" mode, other programs closed. Not run in the sandbox except with --tiny (see tests).
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "pilot"))


def find_runs(root: Path) -> list[Path]:
    """Every directory below root that holds final/prune_spec.json and run_summary.json."""
    return sorted(p.parent for p in root.rglob("run_summary.json") if (p.parent / "final" / "prune_spec.json").exists()
                  and "_smoke" not in p.parts)


def measure_one(a) -> dict:
    import numpy as np
    import torch
    from dr_compress import benchmark as bm
    from dr_compress import data, pipeline

    torch.set_num_threads(a.threads)
    pinned = bm.pin_process([2, 4, 6, 0][:a.threads]) if a.pin else []
    run = Path(a.run)
    final = run / "final"
    size = (final / "model.safetensors").stat().st_size
    t0 = time.perf_counter()
    model = pipeline.load_checkpoint(final)
    load_s = time.perf_counter() - t0
    model.eval()
    tot, emb, non = model.n_params()
    if a.queries_file:
        qs = list(data.read_queries(a.queries_file).values())[: a.n_queries]
    else:
        qs = ["what is the capital of ethiopia", "how long does it take to boil an egg", "symptoms of vitamin d deficiency",
              "average temperature in addis ababa in july"] * 4
    if a.collection:
        col = data.Collection(a.collection, offsets_cache=a.offsets)
        rng = np.random.default_rng(0)
        ps = [col.get(int(i)) for i in rng.integers(0, len(col), a.passage_batch)]
    else:
        ps = ["the quick brown fox jumps over the lazy dog " * 6] * a.passage_batch
    k = {"i": 0}

    def one_query():
        q = qs[k["i"] % len(qs)]
        k["i"] += 1
        model.encode_queries([q])

    probe_before = bm.calibration_probe()
    with torch.inference_mode():
        q = bm.time_calls(one_query, a.warmup, a.repeats)
        p = bm.time_calls(lambda: model.encode_passages(ps), 2, a.passage_repeats)
        dim = int(model.encode_queries(qs[:1]).shape[1])
        peak_encode = bm.peak_process_memory_bytes()  # high-water mark before the random search matrices exist
        search = {}
        for n in a.search_sizes:
            mat = torch.nn.functional.normalize(torch.randn(n, dim), dim=1)
            v = torch.nn.functional.normalize(torch.randn(1, dim), dim=1)
            search[str(n)] = bm.time_calls(lambda: torch.topk(mat @ v.T, 10, dim=0), 3, max(10, a.repeats // 10))
            del mat
    probe_after = bm.calibration_probe()
    peak = bm.peak_process_memory_bytes()
    summ = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    return dict(run=str(run), task=summ.get("task"), model=summ.get("model"), student=summ.get("student"), teacher=summ.get("teacher"),
                level=summ.get("level"), threads=a.threads, size_bytes=size, params_total=tot, params_embedding=emb,
                params_non_embedding=non, structure=summ.get("structure"), dim=dim, load_s=load_s, query_ms=q,
                passages_per_s=len(ps) / (p["median_ms"] / 1000.0), passage_batch_ms=p, search_ms=search,
                peak_process_bytes=peak, peak_encode_bytes=peak_encode, within_16_gib=bm.within_budget(peak), probe_ms_before=probe_before,
                probe_ms_after=probe_after, pinned_cpus=pinned, python=platform.python_version(), torch=torch.__version__,
                real_queries=bool(a.queries_file), real_passages=bool(a.collection),
                search_note="random vectors of the model's dimension: timing only")


def summarise(records: list[dict]) -> dict:
    """Per model: minimum over rounds of the per-round median query latency, plus the spread across rounds."""
    by: dict[str, list[dict]] = {}
    for r in records:
        by.setdefault(r["run"], []).append(r)
    out = {}
    for run, rs in by.items():
        med = [r["query_ms"]["median_ms"] for r in rs]
        r0 = rs[0]
        out[run] = dict(task=r0["task"], level=r0["level"], threads=r0["threads"], n_rounds=len(rs),
                        query_ms_min_of_medians=min(med), query_ms_median_of_medians=sorted(med)[len(med) // 2],
                        query_ms_spread=(max(med) - min(med)) / min(med) if min(med) else None,
                        passages_per_s_max=max(r["passages_per_s"] for r in rs), size_mb=r0["size_bytes"] / 2 ** 20,
                        params_total=r0["params_total"], load_s_min=min(r["load_s"] for r in rs),
                        peak_gib_max=max(r["peak_process_bytes"] for r in rs) / 2 ** 30,
                        peak_encode_gib_max=max(r.get("peak_encode_bytes", 0) for r in rs) / 2 ** 30,
                        search_ms_min={n: min(r["search_ms"][n]["median_ms"] for r in rs) for n in r0["search_ms"]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", help="e.g. <runs_root>/seed42 (every finished run below it is measured)")
    ap.add_argument("--run", action="append", default=[], help="measure only this run directory (may be repeated)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=str(REPO / "results" / "cpu_final.jsonl"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--passage-batch", type=int, default=32)
    ap.add_argument("--passage-repeats", type=int, default=5)
    ap.add_argument("--n-queries", type=int, default=500)
    ap.add_argument("--search-sizes", type=int, nargs="+", default=[100_000, 1_000_000])
    ap.add_argument("--burn-in-seconds", type=float, default=0.0)
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--shuffle-seed", type=int, default=0)
    ap.add_argument("--queries-file", default=None)
    ap.add_argument("--collection", default=None)
    ap.add_argument("--offsets", default=None)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--run-dir", dest="run", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if a.child:
        print(json.dumps(measure_one(a)))
        return 0
    runs = [Path(r) for r in a.run] or (find_runs(Path(a.runs_root)) if a.runs_root else [])
    if not runs:
        ap.error("give --runs-root or --run, with at least one finished run")
    if a.data_root:
        root = Path(a.data_root)
        from dr_compress import config as cfgmod
        cfg = cfgmod.load(REPO / "configs" / "experiment.yaml")
        a.queries_file = a.queries_file or str(root / cfg["data"]["dev_queries"])
        a.collection = a.collection or str(root / cfg["data"]["collection"])
        a.offsets = a.offsets or str(root / "collection.offsets.npy")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.burn_in_seconds > 0:
        import torch

        from dr_compress import benchmark as bm
        torch.set_num_threads(a.threads)
        print(f"burn-in {a.burn_in_seconds:.0f} s ...")
        bm.burn_in(a.burn_in_seconds)
    rng = random.Random(a.shuffle_seed)
    records = []
    with out.open("a", encoding="utf-8") as f:
        for rd in range(a.rounds):
            order = list(runs)
            rng.shuffle(order)                         # interleaved: drift of the machine is not tied to one model
            for run in order:
                cmd = [sys.executable, __file__, "--child", "--run-dir", str(run), "--threads", str(a.threads), "--repeats", str(a.repeats),
                       "--warmup", str(a.warmup), "--passage-batch", str(a.passage_batch), "--passage-repeats", str(a.passage_repeats),
                       "--n-queries", str(a.n_queries), "--search-sizes", *[str(s) for s in a.search_sizes]]
                for flag, val in (("--queries-file", a.queries_file), ("--collection", a.collection), ("--offsets", a.offsets)):
                    if val:
                        cmd += [flag, val]
                if a.pin:
                    cmd.append("--pin")
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"FAILED {run}: {r.stderr[-500:]}", file=sys.stderr)
                    continue
                rec = json.loads(r.stdout.strip().splitlines()[-1])
                rec["round"] = rd
                f.write(json.dumps(rec) + "\n")
                f.flush()
                records.append(rec)
                print(f"round {rd} {run.parent.name}/{run.name}: query median {rec['query_ms']['median_ms']:.2f} ms, "
                      f"{rec['passages_per_s']:.0f} passages/s, peak {rec['peak_process_bytes'] / 2 ** 30:.2f} GiB (encoding only {rec['peak_encode_bytes'] / 2 ** 30:.2f}), "
                      f"probe {rec['probe_ms_before']:.1f}->{rec['probe_ms_after']:.1f} ms")
    summ = summarise(records)
    Path(str(out) + ".summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"{len(records)} measurements for {len(summ)} models -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
