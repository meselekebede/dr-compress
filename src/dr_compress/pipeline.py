"""Orchestration of the six configurations C0-C5 of the main design (Chapter 3, "Experimental design").

One *task* builds one model of the 28 (for the default two teachers, two students and two levels):

    C0  teacher baseline        contrastive, N steps                                        (per teacher)
    C1  student baseline        contrastive, N steps                                        (per student)
    C2  distillation only       Margin-MSE from the C0 teacher, N steps                     (per pairing)
    C3  pruning only            C1 at step N/2 -> prune -> contrastive N/2 steps            (per student and level)
    C4  distil, then prune      C2 at step N/2 -> prune -> contrastive N/2 steps            (per pairing and level)
    C5  prune, then distil      C1 at step N/2 -> prune -> Margin-MSE N/2 steps             (per pairing and level)

Every model sees N optimisation steps in total and every configuration reads the same triples in the same order (the batch index
is the step number), so configurations differ only in the objective and in where pruning happens (budget matching).

Properties needed on Colab:
  * every task is idempotent: a finished task (``run_summary.json`` present) is skipped, an interrupted training phase resumes from its
    rolling checkpoint (``resume.pt``), and teacher margins are computed in resumable chunks;
  * the layout on disk is ``<runs_root>/seed<S>/<model or teacher-student>/<config>[_<level>]/{phase1,phase2,final,run_summary.json}``;
  * ``final/`` always holds the finished model in a format that ``load_checkpoint`` reads, pruned or not.

The training loop, the pruning operations and the objectives are in ``train``, ``prune`` and ``losses``; this module only decides the
order and the arguments, and reads them from ``configs/experiment.yaml``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import config as cfgmod
from . import losses, prune
from .modeling import DualEncoder, load_dual_encoder
from .train import TrainConfig, train

TASK_NAMES = ("C0", "C1", "C2", "C3", "C4", "C5")


# ----------------------------------------------------------------------------- context and naming
@dataclass
class Context:
    cfg: dict                              # the validated experiment.yaml (see config.load)
    runs_root: Path                        # e.g. <Drive>/thesis_runs/final
    batches: object                        # data.TripleBatches over the training triples
    valid_batches: object | None = None    # held-out triples for the learning-curve proxy
    seed: int = 42
    device: object = None
    log: object = print
    factory: object = None                 # name -> fresh DualEncoder; default: pretrained checkpoint of experiment.yaml
    train_overrides: dict = field(default_factory=dict)   # e.g. {"resume_every": 10, "log_every": 5} for smoke runs

    def __post_init__(self):
        self.runs_root = Path(self.runs_root)
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def hf_id(cfg: dict, name: str) -> str:
    for m in cfg["models"]["teachers"] + cfg["models"]["students"]:
        if m["name"] == name:
            return m["id"]
    raise KeyError(f"unknown model name {name!r}")


def new_model(cfg: dict, name: str) -> DualEncoder:
    d = cfg["design"]
    return DualEncoder.from_pretrained(hf_id(cfg, name), pooling=d["pooling"], normalize=d["normalize"], scale=d["scale"],
                                       max_q_len=d["max_query_len"], max_p_len=d["max_passage_len"])


def make_model(ctx: Context, name: str) -> DualEncoder:
    return ctx.factory(name) if ctx.factory else new_model(ctx.cfg, name)


def steps(cfg: dict) -> tuple[int, int]:
    n = int(cfg["design"]["train_steps"])
    if n <= 0 or n % 2:
        raise ValueError("train_steps must be a positive even number")
    return n, n // 2


def teacher_steps(cfg: dict, name: str) -> int:
    """N_T of a teacher: the step count of the C0 model that serves as the teacher. Equal to N unless raised by the stopping rule
    (decisions.md, 26 Dec 2026); students always train for N."""
    d = cfg["design"]
    return int(d.get("teacher_steps", {}).get(name, d["train_steps"]))


def teacher_block(cfg: dict) -> int:
    d = cfg["design"]
    return int(d.get("teacher_block", d["train_steps"]))


def level_spec(cfg: dict, name: str) -> dict:
    for lv in cfg["pruning"]["levels"]:
        if lv["name"] == name:
            return lv
    raise KeyError(f"unknown level {name!r}")


def teacher_dir(ctx: Context, teacher: str, n_t: int) -> Path:
    """The C0 run of a teacher trained for n_t steps: ``C0`` for N steps (the first block), ``C0_<n_t>`` for an extended teacher."""
    n = int(ctx.cfg["design"]["train_steps"])
    return ctx.runs_root / f"seed{ctx.seed}" / teacher / ("C0" if n_t == n else f"C0_{n_t}")


def run_dir(ctx: Context, task: str, teacher: str | None = None, student: str | None = None, level: str | None = None) -> Path:
    base = ctx.runs_root / f"seed{ctx.seed}"
    if task == "C0":
        return teacher_dir(ctx, teacher, teacher_steps(ctx.cfg, teacher))
    if task == "C1":
        return base / student / "C1"
    if task == "C2":
        return base / f"{teacher}-{student}" / "C2"
    if task == "C3":
        return base / student / f"C3_{level}"
    if task in ("C4", "C5"):
        return base / f"{teacher}-{student}" / f"{task}_{level}"
    raise ValueError(task)


def is_done(out: Path) -> bool:
    return (out / "run_summary.json").exists() and (out / "final" / "prune_spec.json").exists()


def load_checkpoint(directory, **override) -> DualEncoder:
    """Reads a ``final/`` directory (pruned or not) and also the plain checkpoints that ``train`` writes."""
    d = Path(directory)
    return prune.load_pruned(d, **override) if (d / "prune_spec.json").exists() else load_dual_encoder(d, **override)


# ----------------------------------------------------------------------------- building blocks
def train_cfg(ctx: Context, out_dir: Path, objective: str, start: int, end: int, save_steps=(), margins: Path | None = None) -> TrainConfig:
    d, t = ctx.cfg["design"], ctx.cfg["training"]
    return TrainConfig(out_dir=str(out_dir), objective=objective, start_step=start, end_step=end, batch_size=d["batch_size"],
                       lr=float(t["lr"]), warmup_steps=int(t["warmup_steps"]), weight_decay=float(t["weight_decay"]),
                       grad_clip=float(t["grad_clip"]), seed=ctx.seed, fp16=bool(t["fp16"]), save_steps=tuple(save_steps),
                       valid_every=int(t.get("valid_every", 0)),
                       teacher_margins=str(margins) if margins else None, **ctx.train_overrides)


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _phase_summaries(out: Path) -> list[dict]:
    res = []
    for ph in sorted(out.glob("phase*")):
        p = ph / "train_summary.json"
        if p.exists():
            res.append(json.loads(p.read_text(encoding="utf-8")))
    return res


def finish_run(ctx: Context, out: Path, model: DualEncoder, meta: dict) -> dict:
    """Writes final/ (with prune_spec.json) and run_summary.json: parameters, optimisation cost, SHA-256 of the weights."""
    spec = {k: meta[k] for k in ("level", "keep_layers") if k in meta}
    prune.save_pruned(model.cpu(), out / "final", spec)
    tot, emb, non = model.n_params()
    ph = _phase_summaries(out)
    summary = dict(meta, params_total=tot, params_embedding=emb, params_non_embedding=non, structure=prune.structure(model.encoder),
                   train_seconds=sum(p["seconds"] for p in ph) + float(meta.get("seconds_before", 0.0)), peak_gpu_gb=max([p["peak_gpu_gb"] or 0 for p in ph] or [0]),
                   gpu=next((p["gpu"] for p in ph if p.get("gpu")), None), seed=ctx.seed,
                   n_steps=int(meta.get("n_steps", steps(ctx.cfg)[0])), sha256_model=_sha256(out / "final" / "model.safetensors"),
                   finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ctx.log(f"finished {out}: {tot:,} parameters, {summary['train_seconds'] / 3600:.2f} h")
    return summary


@torch.inference_mode()
def ensure_margins(ctx: Context, teacher: str, chunk_batches: int = 500) -> Path:
    """Teacher score margins s(q,p+) - s(q,p-) for the training triples, computed once per teacher, in resumable chunks.
    The array is aligned with the triple rows (row i is batch i // B, example i % B), as ``train`` expects."""
    n, _ = steps(ctx.cfg)
    nb = min(n, len(ctx.batches))
    n_t = teacher_steps(ctx.cfg, teacher)
    path = ctx.runs_root / f"seed{ctx.seed}" / teacher / (f"margins_{n}.npy" if n_t == n else f"margins_{n}_T{n_t}.npy")
    if path.exists():
        return path
    t_dir = run_dir(ctx, "C0", teacher=teacher)
    if not is_done(t_dir):
        raise RuntimeError(f"teacher {teacher} (C0) is not trained yet: {t_dir}")
    model = load_checkpoint(t_dir / "final").to(ctx.device).eval()
    part = path.with_suffix(".partial.npz")
    out, done = [], 0
    if part.exists():
        z = np.load(part)
        out, done = [z["m"]], int(z["done"])
    use_amp = bool(ctx.cfg["training"]["fp16"]) and ctx.device.type == "cuda"
    t0 = time.time()
    for i in range(done, nb):
        qs, ps, ns = ctx.batches.batch(i)
        with torch.autocast(device_type=ctx.device.type, dtype=torch.float16, enabled=use_amp):
            q, p, ng = model.encode_queries(qs), model.encode_passages(ps), model.encode_passages(ns)
        out.append(losses.margins(q.float(), p.float(), ng.float(), model.scale).cpu().numpy().astype("float32"))
        if (i + 1) % chunk_batches == 0 or i + 1 == nb:
            arr = np.concatenate(out)
            out = [arr]
            tmp = str(part) + ".tmp.npz"
            np.savez(tmp, m=arr, done=i + 1)
            Path(tmp).replace(part)
            ctx.log(f"teacher margins {teacher}: {i + 1}/{nb} batches, {time.time() - t0:.0f} s")
    arr = np.concatenate(out)
    np.save(path.with_suffix(".tmp.npy"), arr)
    path.with_suffix(".tmp.npy").replace(path)
    part.unlink(missing_ok=True)
    return path


def apply_level(model: DualEncoder, level: dict, ctx: Context) -> dict:
    """Prunes ``model`` in place as the level says. Primary method: keep the listed layers. Optional width pruning, only if the level
    sets ``keep_heads`` and/or ``keep_ffn`` (units kept per layer): first-order sensitivity on a calibration sample, global or
    per-layer ranking as configured (pruning.selection)."""
    spec = dict(level=level["name"], keep_layers=list(level["keep_layers"]))
    kh, kf = level.get("keep_heads"), level.get("keep_ffn")
    if kh or kf:
        pr = ctx.cfg["pruning"]
        nb = max(1, int(pr["calibration_triples"]) // int(ctx.cfg["design"]["batch_size"]))
        model.to(ctx.device)
        hs, fs = prune.importance_scores(model, ctx.batches, nb, ctx.device)
        pick = (lambda sc, k: prune.top_k_per_layer(sc, k)) if pr["selection"] == "per_layer" else \
               (lambda sc, k: prune.select_global(sc, k * len(sc)))
        if kh:
            prune.prune_heads(model.encoder, pick(hs, int(kh)))
            spec["keep_heads"] = int(kh)
        if kf:
            prune.prune_ffn(model.encoder, pick(fs, int(kf)))
            spec["keep_ffn"] = int(kf)
        model.cpu()
    prune.drop_layers(model.encoder, list(level["keep_layers"]))
    return spec


# ----------------------------------------------------------------------------- the tasks
def run_baseline(ctx: Context, task: str, name: str, teacher: str | None = None) -> Path:
    """C0 (teacher) and C1 (student): contrastive training for N steps. C1 also keeps the step-N/2 model for C3 and C5."""
    if task == "C0" and teacher_steps(ctx.cfg, name) != steps(ctx.cfg)[0]:
        return run_teacher_extension(ctx, name, teacher_steps(ctx.cfg, name))
    return _train_baseline(ctx, task, name)


def _train_baseline(ctx: Context, task: str, name: str) -> Path:
    n, h = steps(ctx.cfg)
    out = teacher_dir(ctx, name, n) if task == "C0" else run_dir(ctx, task, student=name)
    if is_done(out):
        return out
    model = make_model(ctx, name)
    train(model, train_cfg(ctx, out / "phase1", "contrastive", 0, n, save_steps=() if task == "C0" else (h,)), ctx.batches,
          ctx.valid_batches, ctx.device, ctx.log)
    finish_run(ctx, out, model, dict(task=task, model=name))
    return out


def run_teacher_extension(ctx: Context, name: str, end: int) -> Path:
    """Extends a teacher by one block of ``design.teacher_block`` steps: the C0 model of ``end - block`` steps is loaded from its
    ``final/`` and trained for steps [end - block, end) of the same fixed-order triple stream, contrastive, with a new optimiser and a
    new warm-up (the same restart as after pruning; the optimiser state of a finished phase is not kept). The shorter C0 run is kept
    as it is, with its evaluation, so that the stopping rule can compare the two (decisions.md, 26 Dec 2026)."""
    d = ctx.cfg["design"]
    n, block, cap = int(d["train_steps"]), teacher_block(ctx.cfg), int(d.get("teacher_steps_cap", end))
    if end <= n or (end - n) % block or end > cap:
        raise ValueError(f"teacher steps {end} must be N + k*block with N={n}, block={block}, at most the cap {cap}")
    out = teacher_dir(ctx, name, end)
    if is_done(out):
        return out
    start = end - block
    src = teacher_dir(ctx, name, start)
    if start == n:
        _train_baseline(ctx, "C0", name)          # skipped by its own is_done check when the N-step teacher exists
    else:
        run_teacher_extension(ctx, name, start)
    model = load_checkpoint(src / "final")
    train(model, train_cfg(ctx, out / "phase2", "contrastive", start, end), ctx.batches, ctx.valid_batches, ctx.device, ctx.log)
    src_sum = json.loads((src / "run_summary.json").read_text(encoding="utf-8"))
    finish_run(ctx, out, model, dict(task="C0", model=name, n_steps=end, extends=str(src), steps_before=start,
                                     seconds_before=src_sum["train_seconds"]))
    return out


def run_distillation(ctx: Context, teacher: str, student: str) -> Path:
    """C2: student trained for N steps against the stored margins of the trained C0 teacher; keeps step N/2 for C4."""
    n, h = steps(ctx.cfg)
    out = run_dir(ctx, "C2", teacher=teacher, student=student)
    if is_done(out):
        return out
    run_baseline(ctx, "C0", teacher)
    margins = ensure_margins(ctx, teacher)
    model = make_model(ctx, student)
    train(model, train_cfg(ctx, out / "phase1", "margin_mse", 0, n, save_steps=(h,), margins=margins), ctx.batches,
          ctx.valid_batches, ctx.device, ctx.log)
    finish_run(ctx, out, model, dict(task="C2", teacher=teacher, student=student))
    return out


def run_pruned(ctx: Context, task: str, student: str, level: str, teacher: str | None = None) -> Path:
    """C3, C4, C5: take the step-N/2 model of the first phase, prune it, and train N/2 more steps."""
    n, h = steps(ctx.cfg)
    lv = level_spec(ctx.cfg, level)
    out = run_dir(ctx, task, teacher=teacher, student=student, level=level)
    if is_done(out):
        return out
    if task == "C3":
        src = run_baseline(ctx, "C1", student)
        objective, margins = "contrastive", None
    elif task == "C4":
        src = run_distillation(ctx, teacher, student)
        objective, margins = "contrastive", None
    elif task == "C5":
        src = run_baseline(ctx, "C1", student)
        run_baseline(ctx, "C0", teacher)
        objective, margins = "margin_mse", ensure_margins(ctx, teacher)
    else:
        raise ValueError(task)
    ckpt = src / "phase1" / f"model_step{h}"
    if not ckpt.exists():
        raise RuntimeError(f"missing step-N/2 checkpoint {ckpt}")
    model = load_dual_encoder(ckpt)
    before = model.n_params()
    spec = apply_level(model, lv, ctx)
    prune.save_pruned(model, out / "pruned_init", spec)          # provenance: the model right after pruning, before recovery
    train(model, train_cfg(ctx, out / "phase2", objective, h, n, margins=margins), ctx.batches, ctx.valid_batches, ctx.device, ctx.log)
    src_sum = json.loads((src / "run_summary.json").read_text(encoding="utf-8"))
    meta = dict(task=task, student=student, teacher=teacher, params_before_pruning=before[0],
                source_run=str(src), source_train_seconds=src_sum["train_seconds"], **spec)
    finish_run(ctx, out, model, meta)
    return out


# ----------------------------------------------------------------------------- planning and running
def plan(cfg: dict) -> list[dict]:
    """The ordered list of tasks of the main design; len(plan(cfg)) == config.n_models(cfg)."""
    ts = [m["name"] for m in cfg["models"]["teachers"]]
    ss = [m["name"] for m in cfg["models"]["students"]]
    pairs = cfgmod.pairings(cfg)
    lvls = [lv["name"] for lv in cfg["pruning"]["levels"]]
    tasks = [dict(task="C0", teacher=t) for t in ts] + [dict(task="C1", student=s) for s in ss]
    tasks += [dict(task="C2", teacher=t, student=s) for t, s in pairs]
    tasks += [dict(task="C3", student=s, level=lv) for s in ss for lv in lvls]
    for task in ("C4", "C5"):
        tasks += [dict(task=task, teacher=t, student=s, level=lv) for t, s in pairs for lv in lvls]
    for t in tasks:
        t["id"] = ":".join(str(t[k]) for k in ("task", "teacher", "student", "level") if k in t)
    return tasks


def run_task(ctx: Context, t: dict) -> Path:
    task = t["task"]
    if task == "C0x":
        return run_teacher_extension(ctx, t["teacher"], t["end"])
    if task == "C0":
        return run_baseline(ctx, "C0", t["teacher"])
    if task == "C1":
        return run_baseline(ctx, "C1", t["student"])
    if task == "C2":
        return run_distillation(ctx, t["teacher"], t["student"])
    return run_pruned(ctx, task, t["student"], t["level"], t.get("teacher"))


def parse_task(text: str, cfg: dict) -> dict:
    """'C4:bert:distilbert:L1' (the id printed by plan) -> task dict; checked against the plan."""
    if text.startswith("C0x:"):          # 'C0x:bert:100000': extend a teacher to that many steps (not part of the 28-model plan)
        _, teacher, end = text.split(":")
        if teacher not in [m["name"] for m in cfg["models"]["teachers"]]:
            raise KeyError(f"{teacher!r} is not a teacher of this design")
        return dict(task="C0x", teacher=teacher, end=int(end), id=text)
    for t in plan(cfg):
        if t["id"] == text:
            return t
    raise KeyError(f"{text!r} is not a task of this design; see --plan")


def smoke_config(cfg: dict, n_steps: int = 20) -> dict:
    """A copy of the configuration that runs the whole pipeline in a minute: tiny N, short warm-up. For tests of the pipeline only;
    never use it for results (the loader marks such a copy with design.name ending in '-smoke')."""
    c = copy.deepcopy(cfg)
    c["design"]["train_steps"] = n_steps
    c["design"]["teacher_steps"] = {}
    c["design"]["teacher_block"] = n_steps
    c["design"]["teacher_steps_cap"] = 3 * n_steps
    c["design"]["name"] = str(c["design"]["name"]) + "-smoke"
    c["training"]["warmup_steps"] = 2
    return c
