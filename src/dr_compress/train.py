"""Training loop for one phase of a configuration (Chapter 3, Table of configurations).

One call trains steps [start_step, end_step) of a fixed-order triple stream (batch i = rows [i*B, (i+1)*B) of the seeded triples),
with the contrastive or the Margin-MSE objective. Properties required by the design:
  * every configuration sees the same triples in the same order (the batch index IS the step number);
  * linear warm-up, then a CONSTANT learning rate, per phase (a new optimiser is created for each call, as after pruning);
  * model checkpoints at the steps in `save_steps` (e.g. N/2 for the shared first halves of C3-C5);
  * a rolling resume checkpoint (weights, optimiser, scaler, RNG states), so a disconnected Colab session continues exactly;
  * a JSONL log and a summary with wall-clock time, peak GPU memory and parameter counts (optimisation cost is reported, Section 3.3).
PROVISIONAL defaults (lr, warm-up, clipping) are placeholders until the development-subset runs fix them once for all configurations.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import losses
from .modeling import DualEncoder, save_dual_encoder


@dataclass
class TrainConfig:
    out_dir: str
    objective: str = "contrastive"          # "contrastive" or "margin_mse"
    start_step: int = 0
    end_step: int = 100_000
    batch_size: int = 32
    lr: float = 2e-5                         # provisional
    warmup_steps: int = 1000                 # provisional, counted from start_step of the phase
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    fp16: bool = True                        # CUDA autocast + GradScaler; ignored on CPU
    save_steps: tuple = ()                   # steps after which a model checkpoint is kept (e.g. N/2)
    resume_every: int = 1000
    log_every: int = 100
    valid_every: int = 0                     # 0 = only at the end and at save_steps
    teacher_margins: str | None = None       # .npy aligned with triple rows (margin_mse)
    extra: dict = field(default_factory=dict)


class Prefetcher:
    """Builds tokenised batches on a background thread (tokenisation and reading texts would otherwise stall the GPU)."""

    def __init__(self, make, start, end, depth=3):
        self.q, self.make, self.start, self.end = queue.Queue(depth), make, start, end
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            for i in range(self.start, self.end):
                self.q.put((i, self.make(i)))
            self.q.put(None)
        except Exception as e:  # noqa: BLE001
            self.q.put(e)

    def __iter__(self):
        while True:
            x = self.q.get()
            if x is None:
                return
            if isinstance(x, Exception):
                raise x
            yield x


def tokenise_batch(model: DualEncoder, batches, i, with_margin=None):
    qs, ps, ns = batches.batch(i)
    out = dict(q=model.tokenize(qs, model.max_q_len, "cpu"), p=model.tokenize(ps, model.max_p_len, "cpu"),
               n=model.tokenize(ns, model.max_p_len, "cpu"))
    if with_margin is not None:
        B = batches.B
        out["m"] = torch.from_numpy(with_margin[(i % len(batches)) * B:(i % len(batches) + 1) * B])
    return out


def _embed(model, enc, device):
    return model.embed(enc["input_ids"].to(device), enc["attention_mask"].to(device))


@torch.no_grad()
def evaluate_pairs(model, valid_batches, device, fp16=False, max_batches=None):
    """Cheap validation on held-out training triples: contrastive loss, pairwise accuracy s(q,p+) > s(q,p-), mean margin.
    A proxy for the learning curve; it is NOT a retrieval metric."""
    model.eval()
    n = len(valid_batches) if max_batches is None else min(max_batches, len(valid_batches))
    tot = dict(loss=0.0, acc=0.0, margin=0.0)
    for i in range(n):
        b = tokenise_batch(model, valid_batches, i)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(fp16 and device.type == "cuda")):
            q, p, ng = (_embed(model, b[k], device) for k in "qpn")
        m = losses.margins(q.float(), p.float(), ng.float(), model.scale)
        tot["loss"] += float(losses.contrastive_loss(q.float(), p.float(), ng.float(), model.scale))
        tot["acc"] += float((m > 0).float().mean())
        tot["margin"] += float(m.mean())
    model.train()
    return {k: v / n for k, v in tot.items()}


def _lr_scale(step, cfg):
    return min(1.0, (step - cfg.start_step + 1) / max(1, cfg.warmup_steps))


def train(model: DualEncoder, cfg: TrainConfig, batches, valid_batches=None, device=None, log=print):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    use_amp = cfg.fp16 and device.type == "cuda"
    model.to(device).train()
    torch.manual_seed(cfg.seed + cfg.start_step)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=cfg.weight_decay), dict(params=no_decay, weight_decay=0.0)], lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    margins = np.load(cfg.teacher_margins) if cfg.objective == "margin_mse" else None
    if cfg.objective == "margin_mse" and margins is None:
        raise ValueError("margin_mse needs teacher_margins")
    step = cfg.start_step
    resume = out / "resume.pt"
    if resume.exists():
        st = torch.load(resume, map_location="cpu", weights_only=False)
        assert st["cfg"]["start_step"] == cfg.start_step and st["cfg"]["objective"] == cfg.objective, "resume file belongs to another phase"
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        torch.set_rng_state(st["rng_cpu"])
        if st.get("rng_cuda") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(st["rng_cuda"])
        step = st["step"]
        log(f"resumed at step {step}")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start, t_log, loss_acc, n_acc = time.time(), time.time(), 0.0, 0
    prev_elapsed = json.loads((out / "elapsed.json").read_text())["seconds"] if (out / "elapsed.json").exists() else 0.0
    logf = open(out / "log.jsonl", "a", encoding="utf-8")

    def save_resume(s):
        tmp = out / "resume.pt.tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=s, cfg=asdict(cfg),
                        rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None), tmp)
        tmp.replace(resume)
        (out / "elapsed.json").write_text(json.dumps(dict(seconds=prev_elapsed + time.time() - t_start)), encoding="utf-8")

    pf = Prefetcher(lambda i: tokenise_batch(model, batches, i, margins), step, cfg.end_step)
    for i, b in pf:
        for g in opt.param_groups:
            g["lr"] = cfg.lr * _lr_scale(i, cfg)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            q, p, n = (_embed(model, b[k], device) for k in "qpn")
        q, p, n = q.float(), p.float(), n.float()
        loss = (losses.contrastive_loss(q, p, n, model.scale) if cfg.objective == "contrastive"
                else losses.margin_mse_loss(q, p, n, b["m"].to(device), model.scale))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt); scaler.update()
        step = i + 1
        loss_acc += float(loss.detach()); n_acc += 1
        if step % cfg.log_every == 0 or step == cfg.end_step:
            rec = dict(step=step, loss=loss_acc / n_acc, lr=opt.param_groups[0]["lr"], sec_per_step=(time.time() - t_log) / n_acc)
            logf.write(json.dumps(rec) + "\n"); logf.flush(); log(rec)
            t_log, loss_acc, n_acc = time.time(), 0.0, 0
        want_valid = valid_batches is not None and (step in cfg.save_steps or step == cfg.end_step
                                                    or (cfg.valid_every and step % cfg.valid_every == 0))
        if want_valid:
            v = evaluate_pairs(model, valid_batches, device, use_amp)
            logf.write(json.dumps(dict(step=step, valid=v)) + "\n"); logf.flush(); log(dict(step=step, valid=v))
        if step in cfg.save_steps:
            save_dual_encoder(model, out / f"model_step{step}")
        if step % cfg.resume_every == 0 and step < cfg.end_step:
            save_resume(step)
    save_dual_encoder(model, out / f"model_step{cfg.end_step}")
    save_resume(cfg.end_step)
    tot, emb, non = model.n_params()
    summary = dict(start_step=cfg.start_step, end_step=cfg.end_step, objective=cfg.objective, seconds=prev_elapsed + time.time() - t_start,
                   device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   peak_gpu_gb=(torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else None,
                   params_total=tot, params_embedding=emb, params_non_embedding=non, torch=torch.__version__)
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logf.close()
    return summary
