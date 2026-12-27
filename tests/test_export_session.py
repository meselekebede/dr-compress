import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


exp, ver = load("export_session"), load("verify_archive")


def make_run(root, name, payload):
    d = root / "final" / "seed42" / name / "C1"
    (d / "final").mkdir(parents=True)
    (d / "final" / "model.safetensors").write_bytes(payload)
    (d / "run_summary.json").write_text(json.dumps(dict(sha256_model=hashlib.sha256(payload).hexdigest())))
    (d / "phase1").mkdir()
    (d / "phase1" / "resume.pt").write_bytes(b"x" * 10)
    return d


def test_only_new_files_are_exported_and_the_zip_verifies(tmp_path):
    prev, cur = tmp_path / "prev", tmp_path / "cur"
    make_run(prev, "bert", b"old weights")
    make_run(cur, "bert", b"old weights")
    make_run(cur, "minilm", b"new weights")
    ev = cur / "final" / "seed42" / "bert" / "C1" / "eval"
    ev.mkdir()
    (ev / "dev-small_metrics.json").write_text("{}")
    zp, new = exp.export(cur, prev, tmp_path / "out", stamp="T")
    assert zp.name == "session_T.zip" and not list((tmp_path / "out").glob("*.part"))
    assert "final/seed42/bert/C1/eval/dev-small_metrics.json" in new and "final/seed42/minilm/C1/final/model.safetensors" in new
    assert not any("bert/C1/final" in r for r in new)                      # unchanged old files stay out
    assert not any(r.endswith("resume.pt") for r in new)
    z = zipfile.ZipFile(zp)
    man = json.loads(z.read("SESSION_MANIFEST.json"))
    assert man["n_files"] == len(new) and list(man["models"].values()) == [hashlib.sha256(b"new weights").hexdigest()]
    z.extractall(tmp_path / "archive")                                      # merge target
    make_run_old = tmp_path / "archive" / "final" / "seed42" / "minilm" / "C1"
    assert (make_run_old / "run_summary.json").exists()


def test_verify_archive_detects_a_corrupted_model(tmp_path):
    d = make_run(tmp_path, "bert", b"weights")
    assert ver.main(["--root", str(tmp_path)]) == 0
    (d / "final" / "model.safetensors").write_bytes(b"weightz")
    assert ver.main(["--root", str(tmp_path)]) == 1
