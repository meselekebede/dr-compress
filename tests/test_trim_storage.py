import json, subprocess, sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "trim_run_storage.py"


def make_run(root: Path, finished=True):
    run = root / "seed42" / "distilbert" / "C1"
    (run / "phase1" / "model_step5").mkdir(parents=True); (run / "phase1" / "model_step10").mkdir(parents=True); (run / "final").mkdir()
    for p, n in [(run / "phase1" / "resume.pt", 300), (run / "phase1" / "model_step5" / "model.safetensors", 100),
                 (run / "phase1" / "model_step10" / "model.safetensors", 100), (run / "final" / "model.safetensors", 100)]:
        p.write_bytes(b"x" * n)
    if finished:
        (run / "phase1" / "train_summary.json").write_text(json.dumps(dict(end_step=10)))
        (run / "run_summary.json").write_text("{}")
    return run


def run(root, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--runs-root", str(root), *extra], capture_output=True, text=True, check=True).stdout


def test_dry_run_deletes_nothing(tmp_path):
    r = make_run(tmp_path)
    out = run(tmp_path)
    assert "would delete" in out and (r / "phase1" / "resume.pt").exists()


def test_apply_keeps_half_checkpoint_and_final(tmp_path):
    r = make_run(tmp_path)
    run(tmp_path, "--apply")
    assert not (r / "phase1" / "resume.pt").exists() and not (r / "phase1" / "model_step10").exists()
    assert (r / "phase1" / "model_step5" / "model.safetensors").exists() and (r / "final" / "model.safetensors").exists()


def test_unfinished_phase_is_untouched(tmp_path):
    r = make_run(tmp_path, finished=False)
    run(tmp_path, "--apply")
    assert (r / "phase1" / "resume.pt").exists() and (r / "phase1" / "model_step10").exists()


def test_duplicate_removed_only_if_same_size(tmp_path):
    r = make_run(tmp_path)
    (r / "final" / "model.safetensors").write_bytes(b"y" * 50)
    run(tmp_path, "--apply")
    assert (r / "phase1" / "model_step10").exists() and not (r / "phase1" / "resume.pt").exists()
