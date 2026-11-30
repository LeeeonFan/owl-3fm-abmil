"""Training loop for patient-level MIL models.

One optimizer step uses ``patients_per_step`` patients: each patient is a
variable-size bag, forwarded on its own; their outputs are stacked and the
task loss (e.g. Cox) is computed over the group. After every epoch the model
is evaluated on the training patients (evaluation tiles, eval mode) and on the
validation patients, so train and val curves use the same protocol.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from pathfusion.data.cache import FeatureCache
from pathfusion.data.dataset import PatientBags, to_device
from pathfusion.data.manifest import Cohort
from pathfusion.models import build_model
from pathfusion.runtime import resource_usage, select_device
from pathfusion.seeding import derive_seed, rng, seed_everything
from pathfusion.tasks.base import Task
from pathfusion.tracking import Tracker

_AMP = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}


@dataclass
class TrainResult:
    best_epoch: int
    best_metrics: Dict[str, float]          # val metrics at best epoch (prefixed)
    checkpoint: Path
    predictions: Dict[str, np.ndarray]      # split name -> outputs (n, output_dim)
    patient_ids: Dict[str, List[str]]
    threshold: float                        # median training risk at best epoch
    history: List[Dict[str, float]]
    task_state: Dict[str, Any] = field(default_factory=dict)   # label-dependent task state (e.g. time bins)


@torch.inference_mode()
def predict(model: torch.nn.Module, bags: PatientBags, device: torch.device, amp: Optional[torch.dtype]) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(len(bags)):
        with torch.autocast(device_type=device.type, dtype=amp or torch.float32, enabled=amp is not None and device.type == "cuda"):
            outs.append(model(to_device(bags[i], device)).outputs.float().cpu())
    return torch.stack(outs).numpy()


def _set_loss(task: Task, outputs: np.ndarray, targets: Mapping[str, np.ndarray]) -> float:
    with torch.no_grad():
        y = {k: torch.as_tensor(v) for k, v in targets.items()}
        return float(task.loss(torch.as_tensor(outputs, dtype=torch.float64), y))


def _scale_diagnostics(task: Task, outputs: np.ndarray, targets: Mapping[str, np.ndarray]) -> Dict[str, float]:
    """Separate the ranking from the scale of the predicted risks.

    risk_std: spread of the (centred) risks. loss_best_scale: task loss after
    multiplying the centred risks by the best positive constant c (grid search),
    i.e. the loss attainable with this ranking at the right scale. If the raw
    loss rises while loss_best_scale does not, the rise comes from scale growth
    (over-confidence), not from a worse ranking.
    """
    r = np.asarray(outputs, dtype=np.float64)[:, :1]
    r = r - r.mean()
    grid = np.logspace(-3, 1.5, 46)
    losses = [_set_loss(task, c * r, targets) for c in grid]
    k = int(np.argmin(losses))
    return {"risk_std": float(r.std()), "loss_best_scale": float(losses[k]), "best_scale": float(grid[k])}


def _cosine_lr(step: int, total: int, warmup: int) -> float:
    """Linear warmup then cosine decay, per optimizer step (multiplier of the base lr)."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def train_model(
    cfg: Mapping[str, Any],
    task: Task,
    cohort: Cohort,
    cache: FeatureCache,
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    out_dir: Path,
    tracker: Tracker,
    extra_eval: Optional[Mapping[str, Sequence[str]]] = None,
    device: Optional[torch.device] = None,
    step_callback: Optional[Callable[[torch.nn.Module, int], None]] = None,
) -> TrainResult:
    """Train with early stopping on a validation criterion.

    ``train.stop_on``: "loss" (default) selects the epoch and stops on the
    validation task loss, which is smooth; "metric" uses the task's primary
    metric (e.g. C-index), which is noisy on small validation sets. Reported
    best/val_* metrics are those at the selected epoch.

    ``extra_eval``: additional patient groups (e.g. {"test": ids}) evaluated
    once with the best checkpoint, never during training.
    ``step_callback(model, step)``: diagnostics hook, called once before the first
    update (step 0) and after every optimizer step (step 1, 2, ...). It may switch
    the model to eval mode; training mode is restored afterwards.
    """
    tcfg, dcfg, mcfg = dict(cfg["train"]), dict(cfg["data"]), dict(cfg["model"])
    seed = int(cfg["seed"])
    device = device or select_device()
    seed_everything(derive_seed(seed, "init"), deterministic=bool(tcfg.get("deterministic", True)))
    amp = _AMP[tcfg.get("amp", "bf16")] if device.type == "cuda" else None

    fms = list(mcfg["fms"])
    fm_dims = {fm: int(cache.arrays[fm].shape[1]) for fm in fms}
    model = build_model(mcfg, fm_dims, task.output_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tracker.update_config({"n_params": n_params, "n_train": len(train_ids), "n_val": len(val_ids),
                           "cache_id": cache.provenance()["cache_id"]})

    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    pps = int(tcfg["patients_per_step"])
    epochs = int(tcfg["epochs"])
    steps_per_epoch = math.ceil(len(train_ids) / pps)
    # warmup is given in epochs but applied per optimizer step, so its length in
    # updates is the same whatever the batch size
    warmup_steps = int(round(float(tcfg.get("warmup_epochs", 0)) * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: _cosine_lr(st, epochs * steps_per_epoch, warmup_steps))

    train_bags = PatientBags(cache, cohort, train_ids, fms, "train", seed, dcfg.get("train_tiles"))
    train_eval = PatientBags(cache, cohort, train_ids, fms, "eval", seed)
    val_eval = PatientBags(cache, cohort, val_ids, fms, "eval", seed)
    y_train = task.targets([cohort.patients[p] for p in train_ids])
    y_val = task.targets([cohort.patients[p] for p in val_ids])
    task_state = task.fit(y_train)          # e.g. time bins from the training split only
    # loss of a feature-free model: the reference the loss curves are read against
    null_train, null_val = task.null_loss(y_train, y_train), task.null_loss(y_val, y_train)
    if task_state:
        tracker.update_config({"task_state": task_state})

    primary = task.primary_metric
    stop_on = str(tcfg.get("stop_on", "loss"))
    if stop_on not in ("loss", "metric"):
        raise ValueError("train.stop_on must be 'loss' or 'metric'")
    sel_key, sign = ("loss", -1.0) if stop_on == "loss" else (primary, 1.0 if task.higher_is_better else -1.0)
    best_score, best_epoch, bad_epochs = -math.inf, -1, 0
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"
    history: List[Dict[str, float]] = []
    aux_weight = float(tcfg.get("aux_loss_weight", 1.0))          # component losses (e.g. MoE balance)
    branch_weight = float(tcfg.get("branch_loss_weight", 0.0))    # per-FM supervision (late fusion)
    contrastive_weight = float(tcfg.get("contrastive_weight", 0.0))
    # risk-scale penalty: lambda * mean(r^2) on the head outputs. Cox loss can be lowered on the
    # training set by inflating the risk scale (over-confidence); this anchors the scale without
    # changing the ranking. Not in the default config on purpose (keeps existing config hashes).
    risk_l2 = float(tcfg.get("risk_l2", 0.0))

    global_step = 0
    if step_callback is not None:
        step_callback(model, global_step)

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        train_bags.set_epoch(epoch)
        order = rng(seed, "patient_order", epoch).permutation(len(train_ids))
        parts: Dict[str, List[float]] = {"total": [], "task": [], "aux": [], "branch": [], "contrastive": []}
        for start in range(0, len(order), pps):
            chunk = order[start:start + pps]
            outputs, aux, fm_emb, branches = [], [], [], []
            for i in chunk:
                with torch.autocast(device_type=device.type, dtype=amp or torch.float32, enabled=amp is not None):
                    out = model(to_device(train_bags[int(i)], device))
                outputs.append(out.outputs.float())
                if out.aux_loss is not None:
                    aux.append(out.aux_loss.float())
                fm_emb.append(out.fm_embeddings)
                branches.append(out.branch_outputs)
            targets = {k: torch.as_tensor(v[chunk], device=device) for k, v in y_train.items()}
            stacked = torch.stack(outputs)
            task_loss = task.loss(stacked, targets)
            loss = task_loss
            parts["task"].append(float(task_loss.detach()))
            if risk_l2 > 0:
                penalty = (stacked ** 2).mean()
                loss = loss + risk_l2 * penalty
                parts.setdefault("risk_l2", []).append(float(penalty.detach()))
            if aux and aux_weight > 0:
                aux_loss = torch.stack(aux).mean()
                loss = loss + aux_weight * aux_loss
                parts["aux"].append(float(aux_loss.detach()))
            if branch_weight > 0 and branches[0]:
                branch_loss = torch.stack([task.loss(torch.stack([b[fm].float() for b in branches]), targets)
                                           for fm in branches[0]]).mean()
                loss = loss + branch_weight * branch_loss
                parts["branch"].append(float(branch_loss.detach()))
            if model.contrastive is not None and contrastive_weight > 0:
                con_loss = model.contrastive({fm: torch.stack([e[fm] for e in fm_emb]) for fm in fm_emb[0]})
                loss = loss + contrastive_weight * con_loss
                parts["contrastive"].append(float(con_loss.detach()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            opt.step()
            sched.step()
            parts["total"].append(float(loss.detach()))
            global_step += 1
            if step_callback is not None:
                step_callback(model, global_step)
                model.train()
        lr = opt.param_groups[0]["lr"]
        step_losses = parts["total"]

        r_train = predict(model, train_eval, device, amp)
        r_val = predict(model, val_eval, device, amp)
        threshold = float(np.median(task.risk(r_train)))
        m_train = task.evaluate(r_train, y_train, reference=y_train, threshold=threshold)
        m_val = task.evaluate(r_val, y_val, reference=y_train, threshold=threshold)
        m_train["loss"] = _set_loss(task, r_train, y_train)
        m_val["loss"] = _set_loss(task, r_val, y_val)
        for m, null in ((m_train, null_train), (m_val, null_val)):
            if null is not None:
                m["loss_null"], m["loss_gain"] = null, m["loss"] - null   # gain < 0: better than no features
        if tcfg.get("diagnostics") and task.label_type == "survival" and task.output_dim == 1:
            m_train.update(_scale_diagnostics(task, r_train, y_train))
            m_val.update(_scale_diagnostics(task, r_val, y_val))
        epoch_s = time.time() - t0
        row = {"epoch": epoch, "train/step_loss": float(np.mean(step_losses)),
               **{f"train/step_loss_{k}": float(np.mean(v)) for k, v in parts.items() if v and k != "total"},
               **{f"train/{k}": v for k, v in m_train.items()}, **{f"val/{k}": v for k, v in m_val.items()}}
        history.append(row)
        tracker.log(row, step=epoch)

        score = sign * m_val[sel_key]
        improved = bool(np.isfinite(score) and score > best_score + 1e-6)
        if improved:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "threshold": threshold,
                        "val_metrics": m_val, "config": dict(cfg), "fm_dims": fm_dims,
                        "task_state": task_state}, ckpt_path)
        else:
            bad_epochs += 1
        print(f"epoch {epoch:3d} lr {lr:.2e} train loss {m_train['loss']:.4f} {primary} {m_train[primary]:.4f} | "
              f"val loss {m_val['loss']:.4f} {primary} {m_val[primary]:.4f} | {epoch_s:.0f}s", flush=True)
        if epoch + 1 >= int(tcfg.get("min_epochs", 0)) and bad_epochs >= int(tcfg["patience"]):
            print(f"early stop at epoch {epoch}; best epoch {best_epoch}", flush=True)
            break

    if best_epoch < 0:
        raise RuntimeError("validation metric never became finite; no checkpoint saved")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    groups = {"train": list(train_ids), "val": list(val_ids), **{k: list(v) for k, v in (extra_eval or {}).items()}}
    preds = {}
    for name, ids in groups.items():
        bags = PatientBags(cache, cohort, ids, fms, "eval", seed)
        preds[name] = predict(model, bags, device, amp)
    best_val = {f"best/val_{k}": v for k, v in state["val_metrics"].items()}
    tracker.set_summary({**best_val, "best/epoch": best_epoch})
    print(json.dumps(resource_usage()), flush=True)  # local log only
    return TrainResult(best_epoch=best_epoch, best_metrics=best_val, checkpoint=ckpt_path, predictions=preds,
                       patient_ids=groups, threshold=float(state["threshold"]), history=history,
                       task_state=task_state)
