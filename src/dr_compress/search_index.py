"""Small local search over a document collection: the deployment scenario of the thesis, used by the demo UI.

A collection is a plain text file (one document per line) or a JSON-lines file with a "text" field (and optional "title"). Documents
are encoded once with a chosen checkpoint, the embeddings are cached beside the collection, and a query is answered by encoding it and
taking the exact top-k inner products. Encoding is on the CPU with the thread count the caller sets; timings are returned per query so the
effect of compression can be seen directly.
"""
from __future__ import annotations

import re
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .pipeline import load_checkpoint


def read_documents(path) -> list[dict]:
    path = Path(path)
    docs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            if path.suffix == ".jsonl":
                o = json.loads(line)
                docs.append(dict(id=i, title=o.get("title", ""), text=o["text"]))
            else:
                docs.append(dict(id=i, title="", text=line))
    if not docs:
        raise ValueError(f"no documents in {path}")
    return docs


def _fingerprint(docs: list[dict], model_dir: Path) -> str:
    """Identifies a (collection, model) pair: the cached embeddings are reused only if both are unchanged."""
    h = hashlib.sha256()
    for d in docs:
        h.update(d["text"].encode("utf-8"))
    sm = model_dir / "run_summary.json"
    h.update(sm.read_bytes() if sm.exists() else str(model_dir).encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass
class SearchModel:
    name: str
    model: object
    docs: list
    emb: np.ndarray                       # (n_docs, dim) float32, L2-normalised by the model
    info: dict

    def search(self, query: str, k: int = 5) -> dict:
        t0 = time.perf_counter()
        with torch.inference_mode():
            q = self.model.encode_queries([query]).float().cpu().numpy()[0]
        t1 = time.perf_counter()
        scores = self.emb @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        t2 = time.perf_counter()
        hits = [dict(rank=r + 1, score=float(scores[i]), title=self.docs[i]["title"], text=self.docs[i]["text"], id=self.docs[i]["id"])
                for r, i in enumerate(top)]
        return dict(model=self.name, hits=hits, encode_ms=(t1 - t0) * 1000.0, search_ms=(t2 - t1) * 1000.0,
                    total_ms=(t2 - t0) * 1000.0)


def load_search_model(name: str, model_dir, docs: list[dict], cache_dir=None, batch_size: int = 32, threads: int | None = None,
                      progress=None) -> SearchModel:
    """Loads a checkpoint (pruned or not) and builds or reuses the document embeddings."""
    from .benchmark import state_dict_bytes
    if threads:
        torch.set_num_threads(threads)
    model_dir = Path(model_dir)
    ck = model_dir / "final" if (model_dir / "final").exists() else model_dir          # a run directory or its final/ directory
    model = load_checkpoint(ck)
    model.eval()
    cache = Path(cache_dir) if cache_dir else None
    emb, encode_s = None, 0.0
    fp = _fingerprint(docs, model_dir)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name)  # model names such as "bert>distilbert" are not valid Windows file names
    cpath = cache / f"emb_{safe}_{fp}.npy" if cache else None
    if cpath is not None and cpath.exists():
        emb = np.load(cpath)
    else:
        t0 = time.perf_counter()
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]["text"]))
        parts = {}
        with torch.inference_mode():
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                v = model.encode_passages([docs[i]["text"] for i in idx]).float().cpu().numpy()
                for j, i in enumerate(idx):
                    parts[i] = v[j]
                if progress:
                    progress(min(s + batch_size, len(order)), len(order))
        emb = np.stack([parts[i] for i in range(len(docs))]).astype("float32")
        encode_s = time.perf_counter() - t0
        if cpath is not None:
            cache.mkdir(parents=True, exist_ok=True)
            np.save(cpath, emb)
    tot, e, non = model.n_params()
    from .prune import structure
    info = dict(params_total=tot, params_non_embedding=non, size_mb=state_dict_bytes(model) / 2 ** 20,
                n_layers=structure(model.encoder)["n_layers"], dim=int(emb.shape[1]), n_docs=len(docs),
                index_mb=emb.nbytes / 2 ** 20, index_build_s=encode_s)
    summary = (ck.parent if ck.name == "final" else ck) / "run_summary.json"
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        info["config"] = s.get("task")
        info["level"] = s.get("level")
    return SearchModel(name, model, docs, emb, info)
