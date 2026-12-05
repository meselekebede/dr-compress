import importlib.util, io, json, sys, tarfile
from pathlib import Path

S = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(S))
spec = importlib.util.spec_from_file_location("diagnose_missing_candidates", S / "diagnose_missing_candidates.py")
dm = importlib.util.module_from_spec(spec); spec.loader.exec_module(dm)
import make_train_triples as mtt


def _tar(path, name, data):
    with tarfile.open(path, "w:gz") as tf:
        i = tarfile.TarInfo(name); i.size = len(data); tf.addfile(i, io.BytesIO(data))


def test_absent_and_only_positives_are_separated(tmp_path):
    qrels = "".join(f"{q}\t0\t{q * 10}\t1\n" for q in range(1, 21))
    lines = []
    for q in range(1, 21):
        if q == 3:
            continue                                              # query 3 absent from the file
        cands = [q * 10] if q == 5 else [q * 10] + [5_000_000 + q * 10 + i for i in range(5)]   # query 5: only its positive
        lines += [f"{q}\t{p}\tq\tp\n" for p in cands]
    (tmp_path / "qrels.tsv").write_text(qrels)
    _tar(tmp_path / "t.tar.gz", "top1000.train.txt", "".join(lines).encode())
    _tar(tmp_path / "q.tar.gz", "queries.train.tsv", b"1\tx\n")
    out = tmp_path / "o"
    mtt.main(["--out-dir", str(out), "--no-md5-check", "--qrels", str(tmp_path / "qrels.tsv"), "--top1000", str(tmp_path / "t.tar.gz"),
              "--queries-tar", str(tmp_path / "q.tar.gz"), "--n-triples", "100", "--n-valid-queries", "2", "--seed", "7"])
    dm.main(["--triples-dir", str(out), "--seed", "7", "--no-md5-check", "--qrels", str(tmp_path / "qrels.tsv"),
             "--top1000", str(tmp_path / "t.tar.gz")])
    d = json.loads((out / "DIAGNOSIS_missing_candidates.json").read_text())
    c = d["classification"]
    assert c["n_missing"] == 2 and c["absent"] == 1 and c["only_positives"] == 1 and c["other"] == 0
    assert c["examples_absent"] == [3] and c["examples_only_positives"] == [5]
    assert d["file"]["queries_with_lines"] == 19
