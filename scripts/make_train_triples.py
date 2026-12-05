"""Sample the fixed MS MARCO training triples (qid, positive pid, hard-negative pid) used by every configuration.

Design (thesis Chapter 3, "Training data"):
  * positives: the records of the official training qrels (qrels.train.tsv);
  * one hard negative per example, drawn at random from the maintainers' top-1000 candidate list of that query,
    excluding every labelled positive of the query;
  * N examples, drawn as repeated shuffled passes over the training records so that each record is used about equally;
  * a held-out set of training queries (validation), excluded from training, for the learning-curve test that fixes N.
    The development-small queries are never used for choosing N.

The top-1000 file is about 11.5 GB compressed, so it is STREAMED once and never stored. Only ids are written;
texts are looked up in collection.tsv / queries.train.tsv at training time. Determinism: see the hash rule below.
The real top-1000 file is NOT grouped by query (observed on the first Colab run: qid 825543 reappears), so the sampler does
not rely on order: for each query it keeps the d candidates with the smallest hash of (seed, qid, pid), which is a uniform
sample without replacement that is independent of the order of the lines and needs memory only for d candidates per query.
Every downloaded stream is checked against the MD5 published in the ir_datasets 0.6.3 download registry.

Run (Colab):  python scripts/make_train_triples.py --out-dir /content/drive/MyDrive/Thesis/thesis_data/train_triples
Dry run:      python scripts/make_train_triples.py --dry-run
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import platform
import sys
import tarfile
import time
from array import array
from pathlib import Path
from random import Random

import numpy as np

BASE = "https://msmarco.z22.web.core.windows.net/msmarcoranking/"
# Sizes and MD5 values come from the ir_datasets 0.6.3 registry (etc/downloads.json), not from the maintainers' page.
RESOURCES = {
    "top1000": dict(url=BASE + "top1000.train.tar.gz", size=11519984492, md5="d99fdbd5b2ea84af8aa23194a3263052"),
    "qrels": dict(url=BASE + "qrels.train.tsv", size=10589532, md5="733fb9fe12d93e497f7289409316eccf"),
    "queries": dict(url=BASE + "queries.tar.gz", size=18882551, md5="c177b2795d5f2dcc524cf00fcd973be1"),
}


class HashingReader(io.RawIOBase):
    """Wraps a binary stream, counting bytes and computing the MD5 of everything read."""

    def __init__(self, raw):
        self.raw, self.md5, self.nbytes = raw, hashlib.md5(), 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.raw.read(len(b))
        n = len(data)
        b[:n] = data
        self.md5.update(data)
        self.nbytes += n
        return n


def open_source(src: str):
    """Return a binary file object for a local path or an http(s) URL (streamed, not stored)."""
    if src.startswith(("http://", "https://")):
        import requests
        r = requests.get(src, stream=True, timeout=60)
        r.raise_for_status()
        r.raw.decode_content = False
        return r.raw
    return open(src, "rb")


def hashed(src: str) -> HashingReader:
    return HashingReader(open_source(src))


def finish(reader: HashingReader, name: str, report: dict, check: bool, expected: dict | None) -> None:
    """Read the stream to its end (so the whole file is hashed), then compare with the registry value."""
    while reader.read(1 << 20):
        pass
    rec = dict(bytes=reader.nbytes, md5=reader.md5.hexdigest())
    if expected is not None:
        rec.update(expected_bytes=expected["size"], expected_md5=expected["md5"])
        rec["md5_ok"] = rec["md5"] == expected["md5"]
        if check and not rec["md5_ok"]:
            raise SystemExit(f"MD5 mismatch for {name}: got {rec['md5']}, registry has {expected['md5']}")
    report[name] = rec


def read_qrels(fileobj) -> list[tuple[int, int]]:
    """Records (qid, pid) with relevance > 0, sorted so the order does not depend on the file."""
    recs = []
    for line in io.TextIOWrapper(io.BufferedReader(fileobj), encoding="utf-8"):
        parts = line.split()
        if len(parts) == 4 and int(parts[3]) > 0:
            recs.append((int(parts[0]), int(parts[2])))
    recs.sort()
    return recs


def plan_draws(records: list, n: int, seed: int) -> list[int]:
    """Indices into `records`: repeated shuffled passes until n are drawn (each record used floor/ceil(n/len) times)."""
    rng = np.random.default_rng(seed)
    out: list[int] = []
    while len(out) < n:
        out.extend(rng.permutation(len(records)).tolist())
    return out[:n]


MASK = (1 << 64) - 1


def mix(x: int) -> int:
    """splitmix64 finaliser: a fast, well-mixed 64-bit hash of an integer."""
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & MASK
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def sample_negatives(fileobj, want: dict, positives: dict, seed: int, progress=None, every: int = 5_000_000) -> dict:
    """One pass over top1000.train.txt lines (qid, pid, query, passage; tab-separated), in ANY order.
    For each wanted query keep the d = len(want[qid]) non-positive candidates with the smallest hash of (seed, qid, pid).
    Returns {qid: [pids ordered by hash]} plus line statistics under the key None."""
    from bisect import insort
    salt = (seed * 0x9E3779B97F4A7C15) & MASK
    state = {q: [len(e), [], MASK + 1] for q, e in want.items()}   # d, sorted [(hash, pid)], threshold
    lines = switches = 0
    cur = None
    for line in fileobj:
        a = line.find(b"\t")
        b = line.find(b"\t", a + 1)
        qid = int(line[:a])
        lines += 1
        if progress is not None and lines % every == 0:
            progress(lines)
        if qid != cur:
            switches += 1
            cur = qid
        st = state.get(qid)
        if st is None:
            continue
        pid = int(line[a + 1:b])
        h = mix(((qid << 32) | pid) ^ salt)
        kept = st[1]
        if h < st[2] or len(kept) < st[0]:
            if pid in positives[qid] or any(k[1] == pid for k in kept):
                continue
            insort(kept, (h, pid))
            if len(kept) > st[0]:
                kept.pop()
            if len(kept) == st[0]:
                st[2] = kept[-1][0]
    out = {q: [p for _, p in st[1]] for q, st in state.items()}
    out[None] = dict(lines=lines, qid_blocks=switches)
    return out


def open_tar_member(reader: HashingReader, member: str):
    tf = tarfile.open(fileobj=reader, mode="r|gz")
    for m in tf:
        if m.name.split("/")[-1] == member:
            return tf.extractfile(m)
    raise SystemExit(f"{member} not found in archive")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="train_triples")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-triples", type=int, default=3_200_000, help="provisional N x batch size (Chapter 3)")
    ap.add_argument("--n-valid-queries", type=int, default=500, help="held-out training queries (provisional)")
    ap.add_argument("--top1000", default=RESOURCES["top1000"]["url"])
    ap.add_argument("--qrels", default=RESOURCES["qrels"]["url"])
    ap.add_argument("--queries-tar", default=RESOURCES["queries"]["url"])
    ap.add_argument("--no-md5-check", action="store_true", help="only for local test fixtures")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the registry sizes; download nothing")
    a = ap.parse_args(argv)
    check = not a.no_md5_check

    if a.dry_run:
        print(json.dumps(dict(args=vars(a), registry=RESOURCES, note="top-1000 is streamed once and not stored"), indent=2))
        return 0

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report: dict = {}

    # 1. qrels -> records, validation split
    print("reading qrels...", flush=True)
    r = hashed(a.qrels)
    records = read_qrels(r)
    finish(r, "qrels", report, check, RESOURCES["qrels"])
    qids = sorted({q for q, _ in records})
    rng = Random(a.seed)
    valid_q = set(rng.sample(qids, min(a.n_valid_queries, len(qids))))
    train_recs = [x for x in records if x[0] not in valid_q]
    valid_recs = [x for x in records if x[0] in valid_q]
    positives: dict[int, set[int]] = {}
    for q, p in records:
        positives.setdefault(q, set()).add(p)

    # 2. draw plan: entries per query = list of (positive pid, split)
    draws = plan_draws(train_recs, a.n_triples, a.seed)
    want: dict[int, list[tuple[int, str]]] = {}
    for i in draws:
        q, p = train_recs[i]
        want.setdefault(q, []).append((p, "train"))
    for q, p in valid_recs:
        want.setdefault(q, []).append((p, "valid"))

    # 3. stream the top-1000 file once
    tr = {"train": (array("I"), array("I"), array("I")), "valid": (array("I"), array("I"), array("I"))}
    r = hashed(a.top1000)
    member = open_tar_member(r, "top1000.train.txt") if a.top1000.endswith((".tar.gz", ".tgz")) else gzip.open(r)
    total = RESOURCES["top1000"]["size"]
    t_stream = time.time()

    def progress(lines):
        done, el = r.nbytes, time.time() - t_stream
        frac = done / total if total else 0
        eta = el / frac - el if frac > 0.001 else float("nan")
        print(f"  {lines / 1e6:7.0f} M lines | {done / 1e9:5.2f} of {total / 1e9:.2f} GB downloaded ({100 * frac:4.1f}%) | "
              f"{el / 60:5.1f} min elapsed | ETA about {eta / 60:5.1f} min", flush=True)

    print(f"qrels: {len(records)} records, {len(qids)} queries; {len(valid_q)} held out; {len(draws)} draws planned. "
          f"Streaming the top-1000 file (nothing is printed by Colab until the first 5 M lines, about a minute)...", flush=True)
    chosen = sample_negatives(member, want, positives, a.seed, progress=progress)
    stats = chosen.pop(None)
    missing_q = {q for q, c in chosen.items() if not c}            # query absent from the file or only positives
    for qid, cands in chosen.items():
        entries = want[qid]
        if not cands:
            continue
        negs = list(cands)
        if len(negs) < len(entries):                               # fewer candidates than draws: reuse, seeded
            negs += Random(f"{a.seed}:{qid}").choices(cands, k=len(entries) - len(negs))
        for (p, split), n in zip(entries, negs):
            qa, pa, na = tr[split]
            qa.append(qid); pa.append(p); na.append(n)
    finish(r, "top1000", report, check, RESOURCES["top1000"])

    # 4. final order (seeded), write
    files = {}
    for split in ("train", "valid"):
        qa, pa, na = (np.frombuffer(x, dtype=np.uint32) for x in tr[split])
        order = np.random.default_rng(a.seed + (1 if split == "valid" else 0)).permutation(len(qa))
        path = out / f"{split}_triples_seed{a.seed}.tsv"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for i in order:
                f.write(f"{qa[i]}\t{pa[i]}\t{na[i]}\n")
        files[path.name] = dict(rows=int(len(qa)), sha256=sha256_file(path))
    vpath = out / f"valid_qids_seed{a.seed}.txt"
    vpath.write_text("\n".join(map(str, sorted(valid_q))) + "\n", encoding="utf-8")
    files[vpath.name] = dict(rows=len(valid_q), sha256=sha256_file(vpath))

    # 5. training query texts (needed at training time; small)
    if a.queries_tar:
        r = hashed(a.queries_tar)
        src = open_tar_member(r, "queries.train.tsv")
        qpath = out / "queries.train.tsv"
        with open(qpath, "wb") as f:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                f.write(chunk)
        finish(r, "queries_tar", report, check, RESOURCES["queries"])
        files[qpath.name] = dict(sha256=sha256_file(qpath))

    manifest = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seed=a.seed, n_requested=a.n_triples, n_valid_queries=a.n_valid_queries,
        n_train_written=files[f"train_triples_seed{a.seed}.tsv"]["rows"],
        n_valid_written=files[f"valid_triples_seed{a.seed}.tsv"]["rows"],
        qrels_records=len(records), qrels_queries=len(qids), top1000_lines=stats["lines"], top1000_qid_blocks=stats["qid_blocks"], distinct_qids_in_qrels=len(qids),
        queries_without_candidates=len(missing_q),
        downloads=report, files=files, registry_source="ir_datasets 0.6.3 etc/downloads.json",
        python=sys.version.split()[0], numpy=np.__version__, platform=platform.platform(),
        seconds=round(time.time() - t0, 1),
    )
    (out / "MANIFEST_train_triples.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shortfall = a.n_triples - manifest["n_train_written"]
    print(json.dumps({k: manifest[k] for k in ("n_requested", "n_train_written", "n_valid_written",
                                              "queries_without_candidates", "top1000_lines", "top1000_qid_blocks", "seconds")}, indent=2))
    if shortfall:
        print(f"WARNING: {shortfall} requested triples could not be produced (see manifest); decide before training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
