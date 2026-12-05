"""Tests the streaming sampler on a small synthetic fixture (no network, no MS MARCO files)."""
import gzip
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_train_triples.py"
spec = importlib.util.spec_from_file_location("make_train_triples", SCRIPT)
mtt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mtt)


def _tar_gz(path: Path, name: str, data: bytes):
    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))


def make_fixture(tmp: Path, nq=60, ncand=30, grouped=True, shuffle_seed=None):
    qrels, lines, queries = [], [], []
    for q in range(1, nq + 1):
        pos = [1000 * q, 1000 * q + 1] if q % 5 == 0 else [1000 * q]
        for p in pos:
            qrels.append(f"{q}\t0\t{p}\t1\n")
        queries.append(f"{q}\tquery text {q}\n")
        cands = list(pos) + [10_000_000 + q * 100 + i for i in range(ncand)]  # positives are in the top-1000, as in MS MARCO
        for rank, p in enumerate(cands):
            lines.append(f"{q}\t{p}\tquery text {q}\tpassage {p}\n")
    if not grouped:
        import random
        random.Random(shuffle_seed or 0).shuffle(lines)               # the real file is not grouped by query
        lines.append(lines[0])                                        # and may repeat a line
    (tmp / "qrels.tsv").write_text("".join(qrels))
    _tar_gz(tmp / "top1000.tar.gz", "top1000.train.txt", "".join(lines).encode())
    _tar_gz(tmp / "queries.tar.gz", "queries.train.tsv", "".join(queries).encode())
    return qrels


def run(tmp, out, **kw):
    argv = ["--out-dir", str(out), "--no-md5-check", "--qrels", str(tmp / "qrels.tsv"),
            "--top1000", str(tmp / "top1000.tar.gz"), "--queries-tar", str(tmp / "queries.tar.gz"),
            "--n-triples", str(kw.get("n", 200)), "--n-valid-queries", str(kw.get("nv", 6)), "--seed", str(kw.get("seed", 7))]
    return mtt.main(argv)


def rows(p):
    return [tuple(map(int, l.split("\t"))) for l in Path(p).read_text().splitlines()]


def test_triples_valid_deterministic_and_disjoint(tmp_path):
    qrels = make_fixture(tmp_path)
    pos = {}
    for l in qrels:
        q, _, p, _ = l.split()
        pos.setdefault(int(q), set()).add(int(p))
    run(tmp_path, tmp_path / "a")
    run(tmp_path, tmp_path / "b")
    ta, tb = (tmp_path / d / "train_triples_seed7.tsv" for d in "ab")
    assert ta.read_bytes() == tb.read_bytes()                       # deterministic
    tr, va = rows(ta), rows(tmp_path / "a" / "valid_triples_seed7.tsv")
    assert len(tr) == 200
    for q, p, n in tr + va:
        assert p in pos[q] and n not in pos[q]                      # negative never a labelled positive
        assert n >= 10_000_000                                      # drawn from the candidate list
    vq = {q for q, _, _ in va}
    assert vq == {int(x) for x in (tmp_path / "a" / "valid_qids_seed7.txt").read_text().split()}
    assert not vq & {q for q, _, _ in tr}                           # validation queries held out of training
    m = json.loads((tmp_path / "a" / "MANIFEST_train_triples.json").read_text())
    assert m["n_train_written"] == 200 and m["queries_without_candidates"] == 0


def test_each_record_used_about_equally(tmp_path):
    make_fixture(tmp_path)
    run(tmp_path, tmp_path / "o", n=1000)
    from collections import Counter
    c = Counter((q, p) for q, p, _ in rows(tmp_path / "o" / "train_triples_seed7.tsv"))
    assert max(c.values()) - min(c.values()) <= 1


def test_seed_changes_result(tmp_path):
    make_fixture(tmp_path)
    run(tmp_path, tmp_path / "s1", seed=1)
    run(tmp_path, tmp_path / "s2", seed=2)
    assert (tmp_path / "s1" / "train_triples_seed1.tsv").read_bytes() != (tmp_path / "s2" / "train_triples_seed2.tsv").read_bytes()


def test_order_of_the_file_does_not_matter(tmp_path):
    (tmp_path / "g").mkdir()
    (tmp_path / "u").mkdir()
    make_fixture(tmp_path / "g")
    make_fixture(tmp_path / "u", grouped=False, shuffle_seed=3)
    run(tmp_path / "g", tmp_path / "og")
    run(tmp_path / "u", tmp_path / "ou")
    for name in ("train_triples_seed7.tsv", "valid_triples_seed7.tsv"):
        assert (tmp_path / "og" / name).read_bytes() == (tmp_path / "ou" / name).read_bytes()
    m = json.loads((tmp_path / "ou" / "MANIFEST_train_triples.json").read_text())
    assert m["top1000_qid_blocks"] > 60                              # confirms the shuffled file was really ungrouped


def test_more_draws_than_candidates_reuses_candidates(tmp_path):
    qrels = make_fixture(tmp_path, nq=10, ncand=3)
    run(tmp_path, tmp_path / "o", n=200, nv=1)
    pos = {}
    for l in qrels:
        q, _, p, _ = l.split()
        pos.setdefault(int(q), set()).add(int(p))
    tr = rows(tmp_path / "o" / "train_triples_seed7.tsv")
    assert len(tr) == 200 and all(n not in pos[q] and n >= 10_000_000 for q, _, n in tr)


def test_md5_mismatch_is_fatal(tmp_path):
    make_fixture(tmp_path)
    argv = ["--out-dir", str(tmp_path / "o"), "--qrels", str(tmp_path / "qrels.tsv"),
            "--top1000", str(tmp_path / "top1000.tar.gz"), "--queries-tar", str(tmp_path / "queries.tar.gz")]
    with pytest.raises(SystemExit):
        mtt.main(argv)   # registry MD5 is for the real file, so the fixture must fail the check
