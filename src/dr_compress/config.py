"""Loader and validator of configs/experiment.yaml.

Checks the things that would silently corrupt the design if wrong (budget matching, level lists, configuration table, pairings)
and lists the PROVISIONAL items so that none is forgotten before the final runs.  A run refuses to start with ``final=True`` while a
provisional marker is still in the file.
"""
from __future__ import annotations

import itertools
import re
from pathlib import Path

import yaml

CONFIG_KEYS = {"C0", "C1", "C2", "C3", "C4", "C5"}


class ConfigError(ValueError):
    pass


def load(path) -> dict:
    p = Path(path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["_provisional"] = provisional_lines(p)
    validate(cfg)
    return cfg


def provisional_lines(path) -> list[str]:
    """Every line of the YAML text that carries the word PROVISIONAL (so the list cannot drift from the file)."""
    out = []
    for no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if "PROVISIONAL" in line:
            text = re.sub(r"\s+", " ", line.strip())
            out.append(f"line {no}: {text}")
    return out


def validate(cfg: dict) -> None:
    def need(cond, msg):
        if not cond:
            raise ConfigError(msg)

    d, m, pr, ev, dep = cfg["design"], cfg["models"], cfg["pruning"], cfg["evaluation"], cfg["deployment"]
    need(len(m["teachers"]) >= 2 and len(m["students"]) >= 2, "the advisor requires at least two teachers and two students")
    names = [x["name"] for x in m["teachers"] + m["students"]]
    need(len(set(names)) == len(names), "model names must be unique")
    need(d["train_steps"] > 0 and d["train_steps"] % 2 == 0, "train_steps must be a positive even number (N/2 phases)")
    blk, cap = int(d.get("teacher_block", d["train_steps"])), int(d.get("teacher_steps_cap", d["train_steps"]))
    need(blk > 0 and cap >= d["train_steps"], "teacher_block must be positive and teacher_steps_cap at least train_steps")
    for tn, v in d.get("teacher_steps", {}).items():
        need(tn in [x["name"] for x in m["teachers"]], f"teacher_steps names an unknown teacher: {tn}")
        need(d["train_steps"] <= v <= cap and (v - d["train_steps"]) % blk == 0, f"teacher_steps[{tn}]={v} must be N + k*block, at most the cap")
    need(abs(pr["recovery_steps_fraction"] - 0.5) < 1e-9, "the design matches budgets with N/2 + N/2; a different fraction changes the design")
    need(set(cfg["configurations"]) == CONFIG_KEYS, f"configurations must be exactly {sorted(CONFIG_KEYS)}")
    for k in ("C3", "C4", "C5"):
        need(cfg["configurations"][k]["prune"] and "phase2" in cfg["configurations"][k], f"{k} must prune and have a second phase")
    for k in ("C0", "C1", "C2"):
        need(not cfg["configurations"][k]["prune"], f"{k} must not prune")
    need(cfg["configurations"]["C4"]["phase1"] == "distillation" and cfg["configurations"]["C5"]["phase2"] == "distillation",
         "C4 distils first and C5 distils after pruning")
    levels = pr["levels"]
    need(len(levels) >= 1 and len({x["name"] for x in levels}) == len(levels), "pruning levels need unique names")
    for lv in levels:
        k = lv["keep_layers"]
        need(k == sorted(set(k)) and 0 <= k[0] and k[-1] < 6 and len(k) < 6, f"level {lv['name']}: layers must be a strictly smaller increasing subset of 0..5")
    need(len({len(x["keep_layers"]) for x in levels}) == len(levels), "levels must differ in depth")
    need(dep["memory_budget_gib"] == 16, "the deployment budget of the thesis is 16 GiB")
    need(dep["installed_ram_gib_laptop"] >= dep["memory_budget_gib"], "installed RAM below the budget")
    need(ev["tie_rule"] == "trec_eval" and ev["cross_check"] == "pytrec_eval", "evaluation conventions were fixed on 25 Nov 2026")
    need(0 < dep["min_fraction_of_teacher_mrr10"] <= 1, "fraction must be in (0, 1]")
    need(d["batch_size"] > 0 and d["max_query_len"] > 0 and d["max_passage_len"] > 0, "lengths and batch size must be positive")


def pairings(cfg: dict) -> list[tuple[str, str]]:
    ts = [x["name"] for x in cfg["models"]["teachers"]]
    ss = [x["name"] for x in cfg["models"]["students"]]
    if cfg["models"]["pairings"] == "all":
        return list(itertools.product(ts, ss))
    return [tuple(p) for p in cfg["models"]["pairings"]]


def n_models(cfg: dict) -> int:
    """Models trained by the main design for one seed: (T + S + P + S*L + 2*P*L), Chapter 3."""
    T, S, L = len(cfg["models"]["teachers"]), len(cfg["models"]["students"]), len(cfg["pruning"]["levels"])
    P = len(pairings(cfg))
    return T + S + P + S * L + 2 * P * L


def require_final(cfg: dict) -> None:
    if cfg["_provisional"]:
        raise ConfigError("provisional items remain:\n  " + "\n  ".join(cfg["_provisional"]))
