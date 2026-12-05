"""run_experiment.py -- train the models of the main design (Chapter 3), on a GPU (Colab) or, for a smoke test, anywhere.

    python scripts/run_experiment.py --plan                                  # list the 28 tasks and what they depend on
    python scripts/run_experiment.py --task C1:distilbert ...                # one model
    python scripts/run_experiment.py --task C4:bert:distilbert:L1 ...
    python scripts/run_experiment.py --all --final ...                       # every task, refusing while PROVISIONAL values remain
    python scripts/run_experiment.py --smoke --task C3:distilbert:L1 ...     # 20 steps, separate folder, to test the pipeline end to end
    python scripts/run_experiment.py --margins bert ...                      # only the teacher margins for one teacher

Data layout (see docs/data.md): --data-root holds collection.tsv and the dev files; --triples-dir holds train_triples_seed42.tsv,
valid_triples_seed42.tsv and queries.train.tsv (made by scripts/make_train_triples.py). Runs are written under --runs-root/seed<S>/.
Tasks already finished are skipped, and an interrupted phase resumes, so the command can simply be run again after a disconnect.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "experiment.yaml"))
    ap.add_argument("--data-root", help="folder with collection.tsv (and the dev queries and qrels)")
    ap.add_argument("--triples-dir", help="folder with the seeded training triples and queries.train.tsv")
    ap.add_argument("--runs-root", help="where runs are written (e.g. <Drive>/thesis_runs/final)")
    ap.add_argument("--seed", type=int, default=None, help="default: the first seed of the configuration")
    ap.add_argument("--task", action="append", default=[], help="task id as printed by --plan; may be repeated")
    ap.add_argument("--all", action="store_true", help="run every task of the design, in dependency order")
    ap.add_argument("--plan", action="store_true", help="print the tasks and exit")
    ap.add_argument("--margins", metavar="TEACHER", help="compute the stored teacher margins of one teacher and exit")
    ap.add_argument("--final", action="store_true", help="refuse to run while PROVISIONAL markers remain in the configuration")
    ap.add_argument("--smoke", action="store_true", help="tiny N in a separate folder; tests the pipeline, never gives results")
    ap.add_argument("--smoke-steps", type=int, default=20)
    ap.add_argument("--max-valid-batches", type=int, default=40)
    a = ap.parse_args(argv)

    from dr_compress import config as cfgmod
    from dr_compress import data, pipeline

    cfg = cfgmod.load(a.config)
    if a.plan:
        tasks = pipeline.plan(cfg)
        n, h = pipeline.steps(cfg)
        print(f"{len(tasks)} tasks (config.n_models = {cfgmod.n_models(cfg)}), N = {n:,} steps, pruning after N/2 = {h:,}")
        for t in tasks:
            print("  " + t["id"])
        return 0
    if a.final:
        cfgmod.require_final(cfg)
    elif cfg["_provisional"]:
        print(f"WARNING: {len(cfg['_provisional'])} provisional item(s) in the configuration; results are exploratory, not final:")
        for line in cfg["_provisional"]:
            print("   " + line)
    for need in ("data_root", "triples_dir", "runs_root"):
        if getattr(a, need) is None:
            ap.error(f"--{need.replace('_', '-')} is required")
    overrides = {}
    runs_root = Path(a.runs_root)
    if a.smoke:
        if a.final:
            ap.error("--smoke and --final exclude each other")
        cfg = pipeline.smoke_config(cfg, a.smoke_steps)
        overrides = dict(resume_every=max(2, a.smoke_steps // 2), log_every=max(1, a.smoke_steps // 4))
        runs_root = runs_root / "_smoke"
    seed = a.seed if a.seed is not None else cfg["design"]["seeds"][0]
    if seed not in cfg["design"]["seeds"] and not a.smoke:
        print(f"WARNING: seed {seed} is not in design.seeds {cfg['design']['seeds']}")

    data_root, tdir = Path(a.data_root), Path(a.triples_dir)
    col = data.Collection(data_root / cfg["data"]["collection"], offsets_cache=data_root / "collection.offsets.npy")
    queries = data.read_queries(tdir / "queries.train.tsv")
    B = cfg["design"]["batch_size"]
    batches = data.TripleBatches(data.read_triples(tdir / cfg["data"]["triples"]), queries, col, B)
    vpath = tdir / cfg["data"]["valid_triples"]
    valid = None
    if vpath.exists():
        vt = data.read_triples(vpath)
        valid = data.TripleBatches(vt[: a.max_valid_batches * B], queries, col, B)
    ctx = pipeline.Context(cfg=cfg, runs_root=runs_root, batches=batches, valid_batches=valid, seed=seed, train_overrides=overrides)
    runs_root.mkdir(parents=True, exist_ok=True)
    manifest = dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), git_commit=git_commit(), config_path=str(a.config), seed=seed,
                    smoke=a.smoke, final=a.final, provisional=cfg["_provisional"], device=str(ctx.device))
    (runs_root / f"run_manifest_seed{seed}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if a.margins:
        print(pipeline.ensure_margins(ctx, a.margins))
        return 0
    if a.all:
        todo = pipeline.plan(cfg)
    else:
        todo = [pipeline.parse_task(t, cfg) for t in a.task]
    if not todo:
        ap.error("give --task, --all, --plan or --margins")
    for i, t in enumerate(todo, 1):
        t0 = time.time()
        print(f"[{i}/{len(todo)}] {t['id']}")
        out = pipeline.run_task(ctx, t)
        print(f"    -> {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
