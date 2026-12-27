"""Packs ONLY what a Kaggle session added into one small zip, so that one file has to be downloaded after each session.

Run as the last cell of scripts/../notebooks/kaggle_run.ipynb (after the trimming cell):

    !python /kaggle/working/repo/scripts/export_session.py

Everything under /kaggle/working/thesis_runs that was not in the hand-over input (or that has a different size) goes into
/kaggle/working/session_export/session_<UTC stamp>.zip. The zip keeps the paths relative to thesis_runs (final/seed42/...), so unzipping it into
one archive folder always merges correctly. The zip is written OUTSIDE thesis_runs, so the next session's hand-over does not carry it.
The log ends with the SHA-256 of the zip: compare it with Get-FileHash on the laptop to be sure the download is complete.
"""
import argparse
import glob
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

SKIP_NAMES = {"resume.pt", "_handover_marker.json"}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def files_of(root):
    root = Path(root)
    return {str(p.relative_to(root)).replace(os.sep, "/"): p.stat().st_size
            for p in root.rglob("*") if p.is_file() and p.name not in SKIP_NAMES and "__pycache__" not in p.parts}


def find_previous(input_root="/kaggle/input"):
    hits = [p for p in glob.glob(f"{input_root}/**/thesis_runs", recursive=True) if os.path.isdir(p)]
    return hits[0] if hits else None


def export(runs_root, previous, out_dir, stamp=None):
    runs_root = Path(runs_root)
    now, old = files_of(runs_root), (files_of(previous) if previous else {})
    new = sorted(r for r, s in now.items() if old.get(r) != s)
    stamp = stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp, final = out / f"session_{stamp}.zip.part", out / f"session_{stamp}.zip"
    models = {}
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:          # weights do not compress; storing is faster
        for r in new:
            z.write(runs_root / r, r)
            if r.endswith("final/model.safetensors"):
                models[r] = sha256(runs_root / r)
        z.writestr("SESSION_MANIFEST.json", json.dumps(dict(created_utc=stamp, previous=str(previous), n_files=len(new), models=models,
                                                           files={r: now[r] for r in new}), indent=1))
    os.replace(tmp, final)
    return final, new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default="/kaggle/working/thesis_runs")
    ap.add_argument("--previous", default="auto", help="'auto' (the hand-over input), 'none', or a path")
    ap.add_argument("--out-dir", default="/kaggle/working/session_export")
    a = ap.parse_args(argv)
    prev = find_previous() if a.previous == "auto" else (None if a.previous == "none" else a.previous)
    print("previous (hand-over input):", prev)
    zp, new = export(a.runs_root, prev, a.out_dir)
    for r in new[:40]:
        print("  +", r)
    if len(new) > 40:
        print(f"  ... and {len(new) - 40} more")
    print(f"{len(new)} new files -> {zp} ({zp.stat().st_size / 1e6:.0f} MB)")
    print("SHA256 of the zip:", sha256(zp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
