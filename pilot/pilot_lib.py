"""pilot_lib.py -- helpers for the 14-16 October Colab pilot.

PURPOSE OF THE PILOT (not a result-producing experiment):
  1. check the pipeline end to end (data -> encode -> retrieve -> metrics),
  2. check our metrics against ir_measures,
  3. test the hypothesis that Report 2's near-zero BGE score came from a pooling/instruction mismatch,
  4. measure GPU training-step time and encoding throughput per candidate model, to cost the real experiments.
Pool-based numbers are NOT comparable with published MS MARCO numbers (the pool is far smaller than the 8.84M collection).
"""
import json, random, time
import numpy as np

# ------------------------------------------------------------------ data

def build_pool(n_queries=500, n_distractors=50_000, seed=13, total_passages=8_841_823):
    """Pilot pool from MS MARCO passage dev/small via ir_datasets: n_queries queries, all their judged-relevant
    passages, plus random distractor passages. ASSUMPTION (check on first run): doc ids are the integers
    0..8841822 as strings. UNTESTED offline (needs network). Returns dict with queries, passages, qrels."""
    import ir_datasets
    ds = ir_datasets.load("msmarco-passage/dev/small")
    queries = {q.query_id: q.text for q in ds.queries_iter()}
    qrels = {}
    for r in ds.qrels_iter():
        if r.relevance >= 1:
            qrels.setdefault(r.query_id, {})[r.doc_id] = int(r.relevance)
    rnd = random.Random(seed)
    qids = sorted(q for q in qrels if q in queries)
    rnd.shuffle(qids)
    qids = qids[:n_queries]
    rel_ids = {d for q in qids for d in qrels[q]}
    distractors = set()
    while len(distractors) < n_distractors:
        distractors.add(str(rnd.randrange(total_passages)))
    ids = sorted(rel_ids | distractors)
    store = ds.docs_store()
    docs = store.get_many(ids)
    missing = [i for i in ids if i not in docs]
    assert not missing, f"{len(missing)} doc ids not found, e.g. {missing[:3]} -- id assumption is wrong"
    return {"queries": {q: queries[q] for q in qids},
            "passages": {i: docs[i].text for i in ids},
            "qrels": {q: qrels[q] for q in qids}}

# ------------------------------------------------------------------ encoding

def encode(model, tokenizer, texts, max_len, batch_size=128, pooling="cls", normalize=False, prefix="",
           device="cuda", fp16=True):
    """Encode texts with a HF AutoModel. Length-sorted batching; returns float32 numpy in the ORIGINAL order."""
    import torch
    texts = [prefix + t for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    model.eval()
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                            return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(fp16 and device == "cuda")):
                h = model(**enc).last_hidden_state
            if pooling == "cls":
                v = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            v = v.float()
            if normalize:
                v = torch.nn.functional.normalize(v, dim=-1)
            for j, i in enumerate(idx):
                out[i] = v[j].cpu().numpy()
    return np.stack(out)


def retrieve(q_emb, d_emb, qids, dids, k=100, device="cuda"):
    """Exact dot-product top-k. Returns run {qid: {docid: score}}."""
    import torch
    q = torch.from_numpy(q_emb).to(device)
    d = torch.from_numpy(d_emb).to(device)
    scores, idx = torch.topk(q @ d.T, k=min(k, d.shape[0]), dim=1)
    scores, idx = scores.cpu().numpy(), idx.cpu().numpy()
    return {qid: {dids[j]: float(s) for j, s in zip(idx[i], scores[i])} for i, qid in enumerate(qids)}


def random_baseline(qrels, dids, k=100, seed=0):
    """A run that ranks random passages: the floor against which any real retriever must clearly stand out."""
    rnd = random.Random(seed)
    return {q: {d: rnd.random() for d in rnd.sample(dids, k)} for q in qrels}

# ------------------------------------------------------------------ cost measurements

def bench_train_step(model_name, batch_size=32, q_len=32, p_len=128, steps=30, warmup=10, device="cuda",
                     fp16=True, texts=None, seed=0):
    """Time one bi-encoder training step (in-batch negatives + 1 extra negative per query, shared encoder,
    mean pooling, scaled cosine, cross-entropy). Uses pre-tokenised fixed batches, so data-loading and
    tokenisation time are EXCLUDED. Quality of the trained model is irrelevant here. Returns timing/memory."""
    import gc, torch
    from transformers import AutoModel, AutoTokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()   # leftovers from a previously benchmarked model would inflate the peak
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    if getattr(model, "pooler", None) is not None:   # unused by our encoders
        model.pooler = None
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(fp16 and device == "cuda"))
    base = texts or [f"synthetic training text number {i} about topic {i % 17} " * 12 for i in range(batch_size * 3)]
    qs = [t[:80] for t in base[:batch_size]]
    ps = base[batch_size:2 * batch_size]
    ns = base[2 * batch_size:3 * batch_size]
    enc = lambda xs, L: tok(xs, padding="max_length", truncation=True, max_length=L, return_tensors="pt").to(device)  # noqa: E731
    bq, bp, bn = enc(qs, q_len), enc(ps, p_len), enc(ns, p_len)
    def pool(h, m):
        m = m.unsqueeze(-1).to(h.dtype)
        return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)
    gc.collect()
    baseline_gb = None
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline_gb = torch.cuda.memory_allocated() / 2**30   # model + optimiser-state allocation before the first step
    times = []
    for i in range(warmup + steps):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(fp16 and device == "cuda")):
            q = pool(model(**bq).last_hidden_state, bq["attention_mask"])
            d = pool(model(input_ids=torch.cat([bp["input_ids"], bn["input_ids"]]),
                           attention_mask=torch.cat([bp["attention_mask"], bn["attention_mask"]])).last_hidden_state,
                     torch.cat([bp["attention_mask"], bn["attention_mask"]]))
            logits = 20.0 * (q.float() @ d.float().T)
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(batch_size, device=device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    res = {"model": model_name, "batch_size": batch_size, "q_len": q_len, "p_len": p_len, "fp16": fp16,
           "sec_per_step_median": float(np.median(times)), "sec_per_step_p90": float(np.percentile(times, 90)),
           "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
           "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else None,
           "baseline_gpu_gb": baseline_gb}
    del model, opt, bq, bp, bn, scaler
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def bench_encode_throughput(model_name, texts, max_len=128, batch_size=256, device="cuda", fp16=True, pooling="mean"):
    """Passages/second for corpus encoding, with length-sorted batching on the supplied (real) passages."""
    import gc, torch
    from transformers import AutoModel, AutoTokenizer
    gc.collect()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    if getattr(model, "pooler", None) is not None:
        model.pooler = None
    model = model.to(device).eval()
    encode(model, tok, texts[:batch_size], max_len, batch_size, pooling, True, "", device, fp16)  # warm-up
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    encode(model, tok, texts, max_len, batch_size, pooling, True, "", device, fp16)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res = {"model": model_name, "n_texts": len(texts), "max_len": max_len, "fp16": fp16,
           "passages_per_sec": len(texts) / dt}
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def extrapolate_hours(sec_per_step=None, n_steps=None, passages_per_sec=None, n_passages=8_841_823):
    """Back-of-envelope cost: training hours for n_steps, or hours to encode n_passages. Excludes evaluation,
    checkpointing, session restarts and data loading, so treat as a LOWER bound."""
    out = {}
    if sec_per_step is not None and n_steps is not None:
        out["train_hours"] = sec_per_step * n_steps / 3600
    if passages_per_sec:
        out["encode_corpus_hours"] = n_passages / passages_per_sec / 3600
    return out


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
