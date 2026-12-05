"""cpu_sweep.py -- CPU cost of a student as a function of depth, feed-forward width and heads (fixes the compression levels).

Purpose (Chapter 3, "Pruning method"): the levels L1, L2 of the main design are chosen from measured CPU time, not from
parameter counts.  Timing does not depend on the weight values, so the models are built from the checkpoint's CONFIG with random
weights (no download of weights, no training needed); the numbers are therefore valid for timing, size and memory only, never for
effectiveness.  Every grid point runs in its own process, so the peak-memory figure belongs to that configuration alone.

Usage (laptop, project venv active, plugged in, Best performance, other programs closed):
    python scripts/cpu_sweep.py --student minilm --threads 1 4 --out logs/cpu_sweep_minilm.jsonl
    python scripts/cpu_sweep.py --student distilbert --threads 1 4 --out logs/cpu_sweep_distilbert.jsonl
Options: --repeats (query latency repeats, default 200), --warmup, --grid-file (JSON list of {"layers":..,"ffn":..,"heads":..}),
         --tiny (offline self-test with a tiny random model).  Status: written 1 Dec 2026; run in the sandbox with --tiny only.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

STUDENTS = {"distilbert": "distilbert-base-uncased", "minilm": "nreimers/MiniLM-L6-H384-uncased"}
QUERIES = ["what is the capital of ethiopia", "how long does it take to boil an egg", "symptoms of vitamin d deficiency",
           "average temperature in addis ababa in july", "who wrote the novel things fall apart", "meaning of the word ubiquitous",
           "cost of a new roof per square foot", "how do vaccines work", "what causes inflation", "define photosynthesis",
           "when was the university founded", "best way to learn a new language", "how many ounces in a cup",
           "what does a project manager do", "is coffee bad for you", "distance from earth to the moon"]


def build(student: str, layers, ffn, heads, tiny: bool):
    import torch
    from transformers import AutoConfig, AutoModel, BertConfig, BertModel
    from dr_compress import prune
    torch.manual_seed(0)
    if tiny:
        enc = BertModel(BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=6, num_attention_heads=4, intermediate_size=64,
                                   max_position_embeddings=256))
    else:
        enc = AutoModel.from_config(AutoConfig.from_pretrained(STUDENTS[student]))
    if getattr(enc, "pooler", None) is not None:
        enc.pooler = None
    n_layers = len(prune.layer_list(enc))
    if layers is not None and layers < n_layers:
        prune.drop_layers(enc, prune.evenly_spaced_layers(n_layers, layers))
    b = prune.blocks(enc)
    if heads is not None and heads < b[0].n_heads:
        prune.prune_heads(enc, [list(range(heads))] * len(b))       # which heads does not matter for timing
    if ffn is not None and ffn < b[0].width:
        prune.prune_ffn(enc, [list(range(ffn))] * len(b))
    return enc.eval()


def measure_one(args) -> dict:
    import torch
    from dr_compress import benchmark as bm, prune
    torch.set_num_threads(args.one_threads)
    pinned = bm.pin_process([2, 4, 6, 0][:args.one_threads]) if args.pin else []   # assumes neighbouring logical CPUs share a core
    enc = build(args.student, args.one_layers, args.one_ffn, args.one_heads, args.tiny)
    st = prune.structure(enc)
    vocab = enc.config.vocab_size
    g = torch.Generator().manual_seed(0)
    qs = [torch.randint(1000 if vocab > 2000 else 5, vocab, (1, n), generator=g) for n in (6, 8, 10, 7, 9, 12, 8, 7)]
    k = {"i": 0}

    def one_query():
        x = qs[k["i"] % len(qs)]
        k["i"] += 1
        enc(input_ids=x, attention_mask=torch.ones_like(x))
    pb = args.passage_batch
    px = torch.randint(5, vocab, (pb, 128), generator=g)
    pm = torch.ones_like(px)
    probe_before = bm.calibration_probe()
    with torch.inference_mode():
        q = bm.time_calls(one_query, args.warmup, args.repeats)
        p = bm.time_calls(lambda: enc(input_ids=px, attention_mask=pm), 2, args.passage_repeats)
    probe_after = bm.calibration_probe()
    total = sum(x.numel() for x in enc.parameters())
    emb = sum(x.numel() for x in enc.embeddings.parameters())
    return dict(student=args.student, tiny=args.tiny, threads=args.one_threads, structure=st, params_total=total, params_embedding=emb,
                params_non_embedding=total - emb, fp32_bytes=bm.state_dict_bytes(enc), query_ms=q,
                passages_per_s=pb / (p["median_ms"] / 1000.0), passage_batch_ms=p, peak_process_bytes=bm.peak_process_memory_bytes(),
                probe_ms_before=probe_before, probe_ms_after=probe_after, pinned_cpus=pinned,
                weights="random initialisation: timing, size and memory only", python=platform.python_version())


def default_grid(student: str, tiny: bool):
    if tiny:
        return [dict(layers=6, ffn=None, heads=None), dict(layers=3, ffn=None, heads=None), dict(layers=6, ffn=32, heads=2)]
    full_ffn = 3072 if student == "distilbert" else 1536
    full_h = 12
    grid = [dict(layers=n, ffn=None, heads=None) for n in (6, 5, 4, 3, 2, 1)]                      # depth sweep
    grid += [dict(layers=6, ffn=int(full_ffn * f), heads=None) for f in (0.75, 0.5, 0.25)]       # width sweep
    grid += [dict(layers=6, ffn=None, heads=int(full_h * f)) for f in (0.75, 0.5, 0.25)]         # head sweep
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", choices=sorted(STUDENTS), default="minilm")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--passage-batch", type=int, default=32)
    ap.add_argument("--passage-repeats", type=int, default=5)
    ap.add_argument("--grid-file", default=None)
    ap.add_argument("--rounds", type=int, default=1, help="repeat the whole grid this many times; the order of the points is shuffled in every round")
    ap.add_argument("--burn-in-seconds", type=float, default=0.0, help="busy-loop before the first point so timing starts at sustained CPU speed")
    ap.add_argument("--pin", action="store_true", help="pin each measuring process to fixed logical CPUs (Windows: 2,4,6,0 for 1-4 threads)")
    ap.add_argument("--shuffle-seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "logs" / "cpu_sweep.jsonl"))
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--one-layers", type=int, default=None)       # internal: child process of one grid point
    ap.add_argument("--one-ffn", type=int, default=None)
    ap.add_argument("--one-heads", type=int, default=None)
    ap.add_argument("--one-threads", type=int, default=None)
    ap.add_argument("--child", action="store_true")
    a = ap.parse_args()
    if a.child:
        print(json.dumps(measure_one(a)))
        return
    grid = json.loads(Path(a.grid_file).read_text()) if a.grid_file else default_grid(a.student, a.tiny)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.burn_in_seconds > 0:
        import torch
        from dr_compress import benchmark as bm
        torch.set_num_threads(max(a.threads))
        print(f"burn-in {a.burn_in_seconds:.0f} s at {max(a.threads)} threads ...")
        bm.burn_in(a.burn_in_seconds)
    import random
    rng = random.Random(a.shuffle_seed)
    plan = []
    for rd in range(a.rounds):
        pts = [(t, gp) for t in a.threads for gp in grid]
        rng.shuffle(pts)                                   # interleaved order, so drift in machine state is not tied to a configuration
        plan += [(rd, t, gp) for t, gp in pts]
    n = 0
    with out.open("a", encoding="utf-8") as f:
        for rd, t, gp in plan:
            cmd = [sys.executable, __file__, "--child", "--student", a.student, "--one-threads", str(t),
                   "--repeats", str(a.repeats), "--warmup", str(a.warmup), "--passage-batch", str(a.passage_batch),
                   "--passage-repeats", str(a.passage_repeats)] + (["--tiny"] if a.tiny else []) + (["--pin"] if a.pin else [])
            for key, flag in (("layers", "--one-layers"), ("ffn", "--one-ffn"), ("heads", "--one-heads")):
                if gp.get(key) is not None:
                    cmd += [flag, str(gp[key])]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"FAILED {gp} threads={t}: {r.stderr[-400:]}", file=sys.stderr)
                continue
            rec = json.loads(r.stdout.strip().splitlines()[-1])
            rec["grid_point"] = gp
            rec["round"] = rd
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            s_ = rec["structure"]
            print(f"round {rd} threads={t} layers={s_['n_layers']} ffn={s_['ffn'][0]} heads={s_['heads'][0]}: query median "
                  f"{rec['query_ms']['median_ms']:.1f} ms, {rec['passages_per_s']:.0f} passages/s, probe {rec['probe_ms_before']:.1f}->{rec['probe_ms_after']:.1f} ms")
    print(f"{n} grid points written to {out}")


if __name__ == "__main__":
    main()
