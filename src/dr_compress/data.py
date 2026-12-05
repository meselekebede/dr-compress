"""Data access: collection by byte offsets, queries, and the fixed training triples.

The collection (collection.tsv, 8,841,823 lines "pid<TAB>text") is read by memory-mapped byte offsets, so training needs no
more RAM than the pages it touches. The triples file (qid, positive pid, negative pid) is already in its final, seeded order
(scripts/make_train_triples.py); batch i of size B is rows [i*B, (i+1)*B), identical for every configuration.
"""
from __future__ import annotations

import mmap
from pathlib import Path

import numpy as np


def build_offsets(path: Path, chunk: int = 1 << 28) -> np.ndarray:
    """Start offset of every line of a text file (int64), found chunk by chunk."""
    starts = [np.array([0], dtype=np.int64)]
    pos = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            nl = np.flatnonzero(np.frombuffer(buf, dtype=np.uint8) == 10).astype(np.int64) + pos + 1
            starts.append(nl)
            pos += len(buf)
    off = np.concatenate(starts)
    return off[:-1] if off[-1] == pos else off          # no line starts at the very end of the file


class Collection:
    """passage id -> text, with id == line number checked on every read (the export is expected to be ordered 0..N-1)."""

    def __init__(self, path: str | Path, offsets_cache: str | Path | None = None):
        self.path = Path(path)
        cache = Path(offsets_cache) if offsets_cache else None
        if cache and cache.exists():
            self.offsets = np.load(cache)
        else:
            self.offsets = build_offsets(self.path)
            if cache:
                np.save(cache, self.offsets)
        self._fh = self._mm = None

    def __len__(self):
        return len(self.offsets)

    def _open(self):
        if self._mm is None:
            self._fh = open(self.path, "rb")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    def __getstate__(self):                      # allows DataLoader workers: each re-opens its own map
        d = self.__dict__.copy()
        d["_fh"] = d["_mm"] = None
        return d

    def get(self, pid: int) -> str:
        self._open()
        a = int(self.offsets[pid])
        b = int(self.offsets[pid + 1]) if pid + 1 < len(self.offsets) else len(self._mm)
        line = self._mm[a:b].decode("utf-8").rstrip("\r\n")
        i, _, text = line.partition("\t")
        if int(i) != pid:
            raise ValueError(f"line {pid} of {self.path} holds id {i}: the id == line-number assumption is wrong")
        return text

    def iter_chunks(self, chunk_size: int, start: int = 0, stop: int | None = None):
        """Sequential read: yields (first_pid, [texts]) for consecutive passages. Fast; used for corpus encoding."""
        stop = len(self) if stop is None else min(stop, len(self))
        with open(self.path, "rb") as f:
            f.seek(int(self.offsets[start]))
            pid, texts, first = start, [], start
            for raw in f:
                if pid >= stop:
                    break
                i, _, text = raw.decode("utf-8").rstrip("\r\n").partition("\t")
                if int(i) != pid:
                    raise ValueError(f"line {pid} holds id {i}")
                texts.append(text)
                pid += 1
                if len(texts) == chunk_size:
                    yield first, texts
                    texts, first = [], pid
            if texts:
                yield first, texts


def read_queries(path: str | Path) -> dict[int, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            q, _, t = line.rstrip("\r\n").partition("\t")
            out[int(q)] = t
    return out


def read_triples(path: str | Path) -> np.ndarray:
    """(n, 3) int64 array of qid, positive pid, negative pid."""
    return np.loadtxt(path, dtype=np.int64, delimiter="\t", ndmin=2)


class TripleBatches:
    """Fixed-order batches of texts: batch(i) = rows [i*B, (i+1)*B). Wraps around after one pass."""

    def __init__(self, triples: np.ndarray, queries: dict, collection: Collection, batch_size: int):
        self.t, self.q, self.c, self.B = triples, queries, collection, batch_size

    def __len__(self):
        return len(self.t) // self.B

    def rows(self, i: int) -> np.ndarray:
        i = i % len(self)
        return self.t[i * self.B:(i + 1) * self.B]

    def batch(self, i: int):
        r = self.rows(i)
        return ([self.q[int(x)] for x in r[:, 0]], [self.c.get(int(x)) for x in r[:, 1]], [self.c.get(int(x)) for x in r[:, 2]])
