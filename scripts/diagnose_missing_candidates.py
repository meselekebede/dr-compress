"""Explain why some training queries received no hard negative in make_train_triples.py.

A query can have no usable candidate for two different reasons, which this script separates:
  (a) ABSENT: the query has no line at all in top1000.train.txt;
  (b) ONLY_POSITIVES: it has lines, but every listed passage is one of its labelled positives.
It also describes the top-1000 file itself (lines per query), because that is what the thesis must say about the source.
The set of missing queries is rebuilt as: queries of the qrels minus the queries that appear in the generated triple files.

Run (Colab, CPU): python scripts/diagnose_missing_candidates.py --triples-dir <Drive>/thesis_data/train_triples
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_train_triples as mtt  # noqa: E402


def qids_in(path: Path) -> set[int]:
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            out.add(int(line.split("\t", 1)[0]))
    return out


def scan(fileobj, positives: dict, missing: set, progress=None, every=5_000_000):
    """One pass. lines[q] for every query seen; nonpos[q] only for the missing queries."""
    lines, nonpos = Counter(), Counter()
    n = 0
    for line in fileobj:
        a = line.find(b"\t")
        b = line.find(b"\t", a + 1)
        q = int(line[:a])
        lines[q] += 1
        n += 1
        if q in missing and int(line[a + 1:b]) not in positives.get(q, ()):
            nonpos[q] += 1
        if progress and n % every == 0:
            progress(n)
    return lines, nonpos, n


def classify(missing: set, lines: Counter, nonpos: Counter) -> dict:
    absent = sorted(q for q in missing if lines[q] == 0)
    only_pos = sorted(q for q in missing if lines[q] > 0 and nonpos[q] == 0)
    other = sorted(q for q in missing if lines[q] > 0 and nonpos[q] > 0)   # should be empty
    return dict(n_missing=len(missing), absent=len(absent), only_positives=len(only_pos), other=len(other),
                examples_absent=absent[:10], examples_only_positives=only_pos[:10], examples_other=other[:10])


def describe_file(lines: Counter, qrels_qids: set) -> dict:
    per = [lines[q] for q in qrels_qids]
    in_file = [x for x in per if x > 0]
    return dict(queries_in_qrels=len(qrels_qids), queries_with_lines=len(in_file),
                queries_in_file_not_in_qrels=len(set(lines) - qrels_qids),
                lines_per_query_min=min(in_file) if in_file else 0, lines_per_query_median=statistics.median(in_file) if in_file else 0,
                lines_per_query_max=max(in_file) if in_file else 0, queries_with_fewer_than_1000=sum(1 for x in in_file if x < 1000),
                queries_with_more_than_1000=sum(1 for x in in_file if x > 1000))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--triples-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top1000", default=mtt.RESOURCES["top1000"]["url"])
    ap.add_argument("--qrels", default=mtt.RESOURCES["qrels"]["url"])
    ap.add_argument("--no-md5-check", action="store_true")
    a = ap.parse_args(argv)
    d = Path(a.triples_dir)
    t0 = time.time()
    report: dict = {}

    r = mtt.hashed(a.qrels)
    records = mtt.read_qrels(r)
    mtt.finish(r, "qrels", report, not a.no_md5_check, mtt.RESOURCES["qrels"])
    positives: dict[int, set] = {}
    for q, p in records:
        positives.setdefault(q, set()).add(p)
    have = qids_in(d / f"train_triples_seed{a.seed}.tsv") | qids_in(d / f"valid_triples_seed{a.seed}.tsv")
    missing = set(positives) - have
    print(f"qrels queries {len(positives)}; with triples {len(have)}; missing {len(missing)}", flush=True)

    r = mtt.hashed(a.top1000)
    member = mtt.open_tar_member(r, "top1000.train.txt") if a.top1000.endswith((".tar.gz", ".tgz")) else gzip.open(r)
    total, t1 = mtt.RESOURCES["top1000"]["size"], time.time()

    def progress(n):
        frac = r.nbytes / total
        print(f"  {n / 1e6:7.0f} M lines | {100 * frac:4.1f}% | {(time.time() - t1) / 60:5.1f} min", flush=True)

    lines, nonpos, n = scan(member, positives, missing, progress)
    mtt.finish(r, "top1000", report, not a.no_md5_check, mtt.RESOURCES["top1000"])
    out = dict(seed=a.seed, lines=n, classification=classify(missing, lines, nonpos),
               file=describe_file(lines, set(positives)), downloads=report, seconds=round(time.time() - t0, 1))
    (d / "DIAGNOSIS_missing_candidates.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("classification", "file")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
