"""Exact retrieval over the full collection by streaming: passages are encoded chunk by chunk and scored against all query
embeddings; a running top-k is merged per chunk, so no index and no stored passage embeddings are needed."""
from __future__ import annotations

import time

import numpy as np
import torch


@torch.inference_mode()
def encode_texts(model, texts, which: str, batch_size: int, fp16: bool = False):
    """Embeddings (float32, on the model's device) for texts, in original order. Length-sorted batches cut padding."""
    enc = model.encode_queries if which == "q" else model.encode_passages
    dev = next(model.parameters()).device
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = None
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(fp16 and dev.type == "cuda")):
            v = enc([texts[i] for i in idx])
        if out is None:
            out = torch.empty((len(texts), v.shape[1]), dtype=torch.float32, device=v.device)
        out[torch.as_tensor(idx, device=v.device)] = v.float()
    return out


@torch.inference_mode()
def streaming_topk(model, q_emb, chunks, k: int = 1000, batch_size: int = 256, fp16: bool = False, progress=None,
                   init=None, on_chunk=None):
    """chunks: iterable of (first_pid, [texts]) with consecutive ids. Returns (scores, pids), each (n_queries, k), best first.
    init: optional (scores, pids) tensors of an earlier partial run (resume). on_chunk(next_pid, scores, pids) is called after
    every chunk. Keep chunk_size * n_queries * 4 bytes of score memory in mind (6,980 queries x 50,000 passages = 1.4 GB)."""
    nq = q_emb.shape[0]
    if init is None:
        best_s = torch.full((nq, 0), -1e30, device=q_emb.device)
        best_i = torch.zeros((nq, 0), dtype=torch.long, device=q_emb.device)
    else:
        best_s, best_i = init[0].to(q_emb.device), init[1].to(q_emb.device)
    n_done, t0 = 0, time.time()
    for first, texts in chunks:
        d = encode_texts(model, texts, "p", batch_size, fp16)
        s = q_emb @ d.T
        ids = torch.arange(first, first + len(texts), device=s.device).expand(nq, -1)
        s_all, i_all = torch.cat([best_s, s], 1), torch.cat([best_i, ids], 1)
        top_s, pos = torch.topk(s_all, min(k, s_all.shape[1]), dim=1)
        best_s, best_i = top_s, torch.gather(i_all, 1, pos)
        n_done += len(texts)
        if on_chunk:
            on_chunk(first + len(texts), best_s, best_i)
        if progress:
            progress(n_done, time.time() - t0)
    return best_s.cpu().numpy(), best_i.cpu().numpy()


def streaming_eval(model, q_texts, collection, k: int = 1000, chunk_size: int = 50_000, batch_size: int = 256,
                   fp16: bool = False, state_path=None, save_every: int = 10, progress=None, stop_after_chunks=None):
    """Full-collection retrieval with optional resume. Every `save_every` chunks the running top-k and the next passage id are
    written to state_path (atomically), so an interrupted Colab session continues where it stopped. stop_after_chunks is for tests."""
    import os
    from pathlib import Path
    q_emb = encode_texts(model, q_texts, "q", batch_size)
    start, init = 0, None
    if state_path and Path(state_path).exists():
        st = np.load(state_path)
        start, init = int(st["next_pid"]), (torch.from_numpy(st["scores"]), torch.from_numpy(st["pids"]))
    count = {"n": 0}

    def on_chunk(next_pid, bs, bi):
        count["n"] += 1
        if state_path and count["n"] % save_every == 0:
            tmp = str(state_path) + ".tmp.npz"
            np.savez(tmp, next_pid=next_pid, scores=bs.cpu().numpy(), pids=bi.cpu().numpy())
            os.replace(tmp, state_path)
        if stop_after_chunks and count["n"] >= stop_after_chunks:
            raise KeyboardInterrupt("test interruption")

    return streaming_topk(model, q_emb, collection.iter_chunks(chunk_size, start=start), k, batch_size, fp16, progress,
                          init=init, on_chunk=on_chunk)


def to_run(qids, scores, pids):
    """{qid: {docid(str): score}} for irmetrics / ir_measures."""
    return {str(q): {str(int(p)): float(s) for p, s in zip(pids[i], scores[i])} for i, q in enumerate(qids)}
