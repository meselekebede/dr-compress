"""Checks an archive folder of runs: for every run_summary.json, the SHA-256 of final/model.safetensors must equal sha256_model.

    python scripts/verify_archive.py --root C:\\Users\\Mesele\\thesis\\thesis_runs_archive\\runs
Exit code 1 if any model is missing or differs. Also lists the runs that have Kaggle evaluation files (eval/dev-small_metrics.json).
"""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify(root):
    rows = []
    for s in sorted(Path(root).rglob("run_summary.json")):
        run = s.parent
        j = json.loads(s.read_text(encoding="utf-8"))
        m = run / "final" / "model.safetensors"
        want = j.get("sha256_model")
        got = sha256(m) if m.exists() else None
        rows.append(dict(run=str(run.relative_to(root)), ok=bool(got and got == want), model_found=m.exists(),
                         evaluated=(run / "eval" / "dev-small_metrics.json").exists()))
    seen = {}
    for r in rows:                                    # two different runs must never share the same retrieval file
        f = Path(root) / r["run"] / "eval" / "dev-small_top1000.npz"
        if f.exists():
            h = sha256(f)
            if h in seen:
                r["ok"] = False
                print(f"DUPLICATE eval file: {r['run']} == {seen[h]}")
            seen.setdefault(h, r["run"])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    rows = verify(a.root)
    for r in rows:
        print(("OK   " if r["ok"] else "BAD  ") + r["run"] + ("   [evaluated]" if r["evaluated"] else "   [not evaluated]"))
    print(f"{sum(r['ok'] for r in rows)} of {len(rows)} models match their recorded SHA-256")
    return 0 if rows and all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
