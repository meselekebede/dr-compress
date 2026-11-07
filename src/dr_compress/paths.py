"""Resolve workspace folders from configs/paths.yaml so code never hard-codes C:\\ paths."""
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parents[2]

def load_paths(cfg: Path = REPO / "configs" / "paths.yaml") -> dict:
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    base = (REPO / raw["workspace_root"]).resolve()
    return {k: (base / v).resolve() for k, v in raw["dirs"].items()}
