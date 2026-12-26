"""Builds the SELECTION set: MS MARCO passage dev queries that are NOT in dev-small, so that decisions made while the recipe is open
(number of steps of a teacher, batch size, ...) never use the queries on which the final results are reported (decisions.md, 26 Dec 2026).

Input : the official full dev queries (queries.dev.tsv) and qrels (qrels.dev.tsv), and the dev-small queries (to exclude).
Output (in --out-dir, which can be used as a data root for scripts/evaluate_run.py --data-root):
  queries.dev-select.tsv        N sampled queries ('qid<TAB>text'), none of them in dev-small, each with at least one relevant passage
  qrels.dev-select.tsv          their judgements in TREC format, with the passage ids RENUMBERED to the sub-collection
  collection.tsv                the SUB-COLLECTION: every relevant passage of the selection queries plus random passages, up to
                                --collection-size, renumbered 0..M-1 (the code requires id == line number)
  selection_manifest.json       counts, seed, and the SHA-256 of the files, so that the set can be rebuilt and checked
A sub-collection raises MRR@10 (fewer distractors) and is used ONLY to compare recipes with each other under one protocol; results on the
full collection (dev-small, TREC DL) are what the thesis reports.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                yield line.split("\t", 1)


def build(dev_queries, dev_qrels, small_queries, collection, out_dir, n_queries=5000, collection_size=1_000_000, seed=42):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    small = {q for q, _ in read_tsv(small_queries)}
    queries = {q: t for q, t in read_tsv(dev_queries)}
    rel: dict[str, list[str]] = {}
    with open(dev_qrels, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4 and int(p[3]) > 0:
                rel.setdefault(p[0], []).append(p[2])
    pool = sorted(q for q in queries if q in rel and q not in small)
    if len(pool) < n_queries:
        raise ValueError(f"only {len(pool)} eligible queries for a set of {n_queries}")
    rng = random.Random(seed)
    chosen = sorted(rng.sample(pool, n_queries), key=int)
    must = sorted({int(p) for q in chosen for p in rel[q]})
    n_total = sum(1 for _ in open(collection, "rb"))
    if collection_size < len(must) or collection_size > n_total:
        raise ValueError("collection_size must lie between the number of relevant passages and the collection size")
    must_set = set(must)
    others = [i for i in range(n_total) if i not in must_set]
    keep = sorted(must_set | set(rng.sample(others, collection_size - len(must))))
    new_id = {old: i for i, old in enumerate(keep)}
    keep_set = set(keep)
    with open(collection, encoding="utf-8") as f, open(out / "collection.tsv", "w", encoding="utf-8", newline="\n") as g:
        for line in f:
            i, _, text = line.rstrip("\r\n").partition("\t")
            if int(i) in keep_set:
                g.write(f"{new_id[int(i)]}\t{text}\n")
    with open(out / "queries.dev-select.tsv", "w", encoding="utf-8", newline="\n") as g:
        for q in chosen:
            g.write(f"{q}\t{queries[q]}\n")
    with open(out / "qrels.dev-select.tsv", "w", encoding="utf-8", newline="\n") as g:
        for q in chosen:
            for p in rel[q]:
                g.write(f"{q} 0 {new_id[int(p)]} 1\n")
    man = dict(seed=seed, n_queries=n_queries, eligible_queries=len(pool), excluded_dev_small=len(small), relevant_passages=len(must),
               collection_size=len(keep), source_collection_size=n_total,
               sha256={n: sha256(out / n) for n in ("queries.dev-select.tsv", "qrels.dev-select.tsv", "collection.tsv")})
    (out / "selection_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-queries", required=True)
    ap.add_argument("--dev-qrels", required=True)
    ap.add_argument("--small-queries", required=True, help="queries.dev.small.tsv, to exclude")
    ap.add_argument("--collection", required=True, help="collection.tsv of the full collection (id == line number)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-queries", type=int, default=5000)
    ap.add_argument("--collection-size", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print(json.dumps(build(a.dev_queries, a.dev_qrels, a.small_queries, a.collection, a.out_dir, a.n_queries, a.collection_size, a.seed), indent=2))
