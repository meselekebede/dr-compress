"""Resolve workspace and Drive folders from configs/paths.yaml so code never hard-codes drive letters.

The Google Drive for Desktop letter can change (it was G: until 24 Nov 2026 and is H: now), so the Drive
root is read from the environment variable DR_DRIVE_ROOT first, then from configs/paths.yaml.
"""
import os
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parents[2]

def load_paths(cfg: Path = REPO / "configs" / "paths.yaml") -> dict:
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    base = (REPO / raw["workspace_root"]).resolve()
    paths = {k: (base / v).resolve() for k, v in raw["dirs"].items()}
    drive = Path(os.environ.get("DR_DRIVE_ROOT", raw.get("drive_root", "")))
    if str(drive):
        paths["drive_data"] = drive / "thesis_data" / "msmarco_passage"
        paths["drive_runs"] = drive / "thesis_runs"
    return paths
