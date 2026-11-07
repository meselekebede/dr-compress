"""latency_bench.py -- single-query CPU encoder benchmark (one model per process).

What it measures, per model and per thread setting (batch size 1):
  * tokenisation time, forward-pass time, pooling+normalisation time, and their sum ("encoder latency")
  * median / mean / p95 / IQR over all timed queries, plus per-repeat medians and a drift check
    (last repeat vs first repeat: a large positive drift suggests thermal throttling)
It also records parameter counts (total / embedding / non-embedding), serialised size on disk,
model load time (warm cache), and peak process memory.

Definitions (state these in the thesis):
  * embedding parameters = parameters of the model's `embeddings` sub-module (word, position, token-type, LayerNorm)
  * non-embedding parameters = total - embedding parameters
  * peak memory = peak resident/working-set size of THIS process (so run one model per process)
  * disk size = bytes of the saved weight file(s) in fp32 safetensors (zeros from unstructured pruning do NOT shrink it)

Example:
  python latency_bench.py --model distilbert-base-uncased --queries pilot_queries.txt --threads 1 4 8 --tag laptop
Status: written for the pilot; see README_pilot.md for what has and has not been tested.
"""
import argparse, json, os, platform, random, statistics, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path

# ---------- pure-python helpers (unit-tested without torch) ----------

def percentile(xs, p):
    """Linear-interpolated percentile, p in [0, 100]."""
    xs = sorted(xs)
    if not xs:
        raise ValueError("empty")
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(ms):
    return {"n": len(ms), "median_ms": statistics.median(ms), "mean_ms": statistics.fmean(ms),
            "p95_ms": percentile(ms, 95), "iqr_ms": percentile(ms, 75) - percentile(ms, 25),
            "min_ms": min(ms), "max_ms": max(ms)}


def drift_pct(repeat_medians):
    """(last - first) / first * 100. Positive and large => later repeats slower (throttling / background load)."""
    return None if len(repeat_medians) < 2 else (repeat_medians[-1] - repeat_medians[0]) / repeat_medians[0] * 100.0


def load_queries(path, n, seed=0):
    if path and Path(path).exists():
        qs = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
        source = f"file:{path}"
    else:
        rnd = random.Random(seed)
        vocab = ("how what why does the cost of treatment for symptoms average temperature capital city "
                 "meaning definition causes medication dosage requirements salary population history").split()
        qs = [" ".join(rnd.choice(vocab) for _ in range(rnd.randint(5, 10))) for _ in range(max(n, 50))]
        source = "synthetic (word-salad of realistic length; use real queries for the final runs)"
    random.Random(seed).shuffle(qs)
    return qs[:n], source


def peak_memory_bytes():
    """Peak memory of this process. Windows: peak working set. Linux: ru_maxrss (KB). macOS: ru_maxrss (bytes)."""
    import psutil
    if platform.system() == "Windows":
        return int(psutil.Process().memory_info().peak_wset)
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if platform.system() == "Darwin" else rss * 1024)

# ---------- model-dependent part ----------

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    emb_mod = getattr(model, "embeddings", None)
    emb = sum(p.numel() for p in emb_mod.parameters()) if emb_mod is not None else 0
    return {"total": total, "embedding": emb, "non_embedding": total - emb,
            "nonzero": sum(int((p != 0).sum()) for p in model.parameters())}


def disk_size_bytes(model):
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d, safe_serialization=True)
        return sum(f.stat().st_size for f in Path(d).glob("*.safetensors"))


def encode_one(tokenizer, model, text, max_len, pooling):
    import torch
    t0 = time.perf_counter()
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len)
    t1 = time.perf_counter()
    out = model(**enc).last_hidden_state
    t2 = time.perf_counter()
    if pooling == "cls":
        v = out[:, 0]
    else:
        m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
        v = (out * m).sum(1) / m.sum(1).clamp(min=1e-9)
    v = torch.nn.functional.normalize(v, dim=-1)
    t3 = time.perf_counter()
    return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3


def encode_docs_seconds(tokenizer, model, texts, max_len, batch, pooling):
    """Wall-clock seconds to encode `texts` (tokenisation included), length-sorted batches, fp32 on CPU."""
    import torch
    texts = sorted(texts, key=len)
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        h = model(**enc).last_hidden_state
        if pooling == "cls":
            v = h[:, 0]
        else:
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        torch.nn.functional.normalize(v, dim=-1)
    return time.perf_counter() - t0


def bench(model_name, queries, threads, repeats, warmup, max_len, pooling, passages=None, doc_batch=16,
          doc_max_len=128, doc_repeats=2):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_grad_enabled(False)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    if getattr(model, "pooler", None) is not None:   # unused by our encoders: exclude from counts and disk size
        model.pooler = None
    load_s = time.perf_counter() - t0
    result = {"model": model_name, "load_time_s_warm": load_s, "params": count_params(model),
              "disk_size_mb_fp32_safetensors": disk_size_bytes(model) / 2**20,
              "config": {"max_len": max_len, "pooling": pooling, "batch_size": 1,
                         "n_queries": len(queries), "repeats": repeats, "warmup": warmup}, "by_threads": {}}
    for t in threads:
        torch.set_num_threads(t)
        for q in queries[:warmup]:
            encode_one(tokenizer, model, q, max_len, pooling)
        tok, fwd, pool, total, repeat_medians = [], [], [], [], []
        for _ in range(repeats):
            rep = []
            for q in queries:
                a, b, c = encode_one(tokenizer, model, q, max_len, pooling)
                tok.append(a); fwd.append(b); pool.append(c); rep.append(a + b + c)
            total += rep
            repeat_medians.append(statistics.median(rep))
        result["by_threads"][str(t)] = {"encoder_latency": summarize(total), "tokenise": summarize(tok),
            "forward": summarize(fwd), "pool_normalise": summarize(pool),
            "repeat_medians_ms": repeat_medians, "drift_pct_last_vs_first": drift_pct(repeat_medians),
            "repeat_spread_pct": (max(repeat_medians) - min(repeat_medians)) / statistics.median(repeat_medians) * 100.0}
        if passages:
            encode_docs_seconds(tokenizer, model, passages[:doc_batch], doc_max_len, doc_batch, pooling)  # warm-up
            secs = [encode_docs_seconds(tokenizer, model, passages, doc_max_len, doc_batch, pooling) for _ in range(doc_repeats)]
            rates = [len(passages) / x for x in secs]
            result["by_threads"][str(t)]["doc_encoding"] = {
                "passages_per_sec_median": statistics.median(rates), "per_repeat": rates, "n_passages": len(passages),
                "batch": doc_batch, "max_len": doc_max_len,
                "note": "tokenisation included; fp32; length-sorted batches; CPU only"}
    result["peak_memory_mb"] = peak_memory_bytes() / 2**20
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or local path")
    ap.add_argument("--queries", default=None, help="text file, one query per line")
    ap.add_argument("--n-queries", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=32)
    ap.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--passages", default=None, help="text file, one passage per line: enables CPU document-encoding throughput")
    ap.add_argument("--n-passages", type=int, default=200)
    ap.add_argument("--doc-batch", type=int, default=16)
    ap.add_argument("--doc-max-len", type=int, default=128)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default="logs")
    a = ap.parse_args()
    env_summary, warnings_ = None, []
    try:   # collected BEFORE the benchmark so torch's default thread count is recorded, not the last one we set
        sys.path.insert(0, str(Path(__file__).parent))
        import env_log
        env_summary = {k: v for k, v in env_log.collect(a.tag, 0, a.out_dir)[0].items()
                       if k in ("os", "cpu", "memory", "power", "packages", "torch")}
        mem = env_summary.get("memory")
        if isinstance(mem, dict) and mem["available_gb"] < 0.25 * mem["total_gb"]:
            warnings_.append(f"only {mem['available_gb']} of {mem['total_gb']} GB RAM available: close other programs")
        scheme = str((env_summary.get("power") or {}).get("windows_power_scheme", ""))
        if scheme and not any(w in scheme for w in ("High performance", "Best performance", "Ultimate")):
            warnings_.append(f"power scheme is not high-performance ({scheme.split('(')[-1].strip(')')}): latency may be inflated")
        pw = (env_summary.get("power") or {}).get("battery")
        if isinstance(pw, dict) and not pw.get("plugged_in"):
            warnings_.append("laptop is on battery: plug in")
    except Exception as e:  # noqa: BLE001
        env_summary = {"error": str(e)}
    for w in warnings_:
        print("WARNING:", w)
    qs, source = load_queries(a.queries, a.n_queries)
    passages = None
    if a.passages:
        passages = [l.strip() for l in open(a.passages, encoding="utf-8") if l.strip()][:a.n_passages]
    res = bench(a.model, qs, a.threads, a.repeats, a.warmup, a.max_len, a.pooling, passages, a.doc_batch, a.doc_max_len)
    res.update({"query_source": source, "tag": a.tag, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "env_summary": env_summary, "warnings": warnings_})
    os.makedirs(a.out_dir, exist_ok=True)
    safe = a.model.replace("/", "_").replace("\\", "_")
    out = Path(a.out_dir) / f"latency_{a.tag}_{safe}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    for t, r in res["by_threads"].items():
        e = r["encoder_latency"]
        d = r.get("doc_encoding")
        print(f"threads={t}: median {e['median_ms']:.2f} ms | p95 {e['p95_ms']:.2f} ms | drift {r['drift_pct_last_vs_first']:+.1f}% | spread {r['repeat_spread_pct']:.0f}%"
              + (f" | docs {d['passages_per_sec_median']:.1f} passages/s" if d else ""))
    print(f"params={res['params']['total']:,} (non-embedding {res['params']['non_embedding']:,}) | "
          f"disk={res['disk_size_mb_fp32_safetensors']:.1f} MB | peak mem={res['peak_memory_mb']:.0f} MB\nSaved: {out}")
