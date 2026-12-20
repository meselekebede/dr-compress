"""Frees Drive space taken by FINISHED training phases. Dry run by default; nothing is deleted without --apply.

For every phase folder (phase1, phase2) under <runs_root> that has a train_summary.json (the phase finished), it removes
  * resume.pt and resume.pt.tmp (the optimiser state, about three times the model size; only needed to resume an unfinished phase), and
  * model_step<end_step>, but only when the run's final/model.safetensors exists and has exactly the same size (it is a duplicate).
It never touches final/, pruned_init/, run_summary.json, logs, or the model_step<N/2> checkpoints that C3, C4 and C5 start from.
Usage: python scripts/trim_run_storage.py --runs-root /content/drive/MyDrive/Thesis/thesis_runs [--apply]
"""
import argparse, json, shutil
from pathlib import Path


def size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def plan(root: Path):
    """Yields (path, bytes, reason) for every file or folder that is safe to delete."""
    for summary in sorted(root.rglob("train_summary.json")):
        phase = summary.parent
        if phase.name not in ("phase1", "phase2"):
            continue
        run = phase.parent
        for name in ("resume.pt", "resume.pt.tmp"):
            f = phase / name
            if f.exists():
                yield f, size(f), "optimiser state of a finished phase"
        try:
            end = int(json.loads(summary.read_text(encoding="utf-8"))["end_step"])
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
        dup, final = phase / f"model_step{end}" / "model.safetensors", run / "final" / "model.safetensors"
        if dup.exists() and final.exists() and dup.stat().st_size == final.stat().st_size and (run / "run_summary.json").exists():
            yield dup.parent, size(dup.parent), "duplicate of final/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--apply", action="store_true", help="really delete; without it only a list is printed")
    a = ap.parse_args()
    items = list(plan(Path(a.runs_root)))
    total = 0
    for p, n, why in items:
        total += n
        print(f"{'DELETE' if a.apply else 'would delete'}  {n/2**20:8.0f} MB  {p}  ({why})")
        if a.apply:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    print(f"{'freed' if a.apply else 'would free'} {total/2**30:.2f} GB in {len(items)} items" + ("" if a.apply else "  (dry run: add --apply)"))


if __name__ == "__main__":
    main()
