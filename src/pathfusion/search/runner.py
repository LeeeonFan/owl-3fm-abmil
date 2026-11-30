"""One search step: collect finished trials, propose, submit, schedule the next step.

Steps run as short CPU jobs; nothing long-running lives on a login node. The
submitter is injected so the same logic is testable without SLURM.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd

from pathfusion.config import config_hash, load_config, to_dict
from pathfusion.naming import run_dir
from pathfusion.registry import get_registry
from pathfusion.search.health import trial_health
from pathfusion.search.history import History, TrialRecord
from pathfusion.search.policy import PolicySpec
from pathfusion.search.space import SearchSpace, TrialSpec


class Submitter:
    """Interface to the scheduler."""

    def submit_trial(self, overrides: Sequence[str], name: str, mem_gb: Optional[int] = None,
                     after: Sequence[str] = ()) -> str: ...
    def state(self, job_id: str) -> str: ...          # PENDING | RUNNING | COMPLETED | FAILED | UNKNOWN
    def submit_step(self, after: Sequence[str]) -> Optional[str]: ...


class SlurmSubmitter(Submitter):
    def __init__(self, repo: Path, step_args: Sequence[str]) -> None:
        self.repo, self.step_args = Path(repo), list(step_args)

    def _sbatch(self, args: Sequence[str]) -> str:
        env = {k: v for k, v in __import__("os").environ.items()
               if k not in ("SBATCH_ACCOUNT", "SALLOC_ACCOUNT", "SLURM_ACCOUNT")}
        out = subprocess.run(["sbatch", "--parsable", *args], cwd=self.repo, env=env,
                             check=True, capture_output=True, text=True)
        return out.stdout.strip().split(";")[0]

    def exclude(self) -> List[str]:
        f = self.repo / "slurm" / "bad_nodes.txt"
        nodes = [ln.split("#")[0].strip() for ln in f.read_text().splitlines()] if f.is_file() else []
        nodes = [n for n in nodes if n]
        return [f"--exclude={','.join(nodes)}"] if nodes else []

    def submit_trial(self, overrides: Sequence[str], name: str, mem_gb: Optional[int] = None,
                     after: Sequence[str] = ()) -> str:
        mem = [f"--mem={mem_gb}G"] if mem_gb else []
        dep = [f"--dependency=afterany:{':'.join(after)}"] if after else []
        return self._sbatch([f"--job-name=pfm-trial-{name}", *self.exclude(), *mem, *dep,
                             "slurm/train_cv_parallel.sbatch", *overrides])

    def state(self, job_id: str) -> str:
        out = subprocess.run(["sacct", "-j", job_id, "-n", "-X", "-o", "State"], capture_output=True, text=True)
        s = (out.stdout.split() or ["UNKNOWN"])[0]
        if s in ("PENDING", "RUNNING", "COMPLETED"):
            return s
        if s in ("REQUEUED", "CONFIGURING", "COMPLETING", "SUSPENDED"):
            return "RUNNING"
        return "FAILED" if s != "UNKNOWN" else "UNKNOWN"

    def submit_step(self, after: Sequence[str]) -> Optional[str]:
        dep = [f"--dependency=afterany:{':'.join(after)}"] if after else []
        return self._sbatch([*dep, "slurm/search_step.sbatch", *self.step_args])


@dataclass
class SearchContext:
    search_dir: Path
    experiment: str
    base_overrides: List[str]
    space: SearchSpace
    policy: PolicySpec
    proposer_name: str
    name_tag: str = ""          # appended to run names that do not contain it (e.g. "nll" for the loss)

    @property
    def history_path(self) -> Path:
        return self.search_dir / "history.jsonl"

    def run_name(self, spec: TrialSpec, stage: str) -> str:
        """Readable wandb name of a trial, e.g. 'fb-S3-virchow2+uni2h-mean-late_mean-lr3e-05'
        (folds append '-fold<k>'; the trial's folds share it as their wandb group)."""
        slug = spec.slug(self.space.defaults.get("train.lr"))
        if self.name_tag and self.name_tag not in slug:
            slug = f"{slug}-{self.name_tag}"
        return f"{self.search_dir.name}-{stage}-{slug}"

    def trial_overrides(self, spec: TrialSpec, stage: Optional[str] = None) -> List[str]:
        """Config overrides of a trial; ``stage`` adds the readable wandb run name
        (tracking.* is not part of the config hash)."""
        search_id = self.search_dir.name
        out = [*self.base_overrides, *spec.overrides(), f"tracking.tags=[search:{search_id}]"]
        if stage:
            out.append(f"tracking.run_name:={json.dumps(self.run_name(spec, stage))}")
        return out

    def trial_cfg(self, spec: TrialSpec) -> Dict:
        return to_dict(load_config(self.experiment, overrides=self.trial_overrides(spec)))


def trial_memory_gb(cfg: Dict, overhead_gb: float = 4.0, utilisation: float = 0.8) -> int:
    """Memory request (GiB, SLURM's "G") for a parallel-CV trial: the memory-mapped cache of
    the trial's FMs (shared by the fold processes, read completely every epoch) plus
    overhead, at ~80% utilisation. Measured peaks (sacct MaxRSS, 5 folds, smoke2 jobs
    6031984/7/92): virchow2 cache 38.6 GiB -> 41.5 GiB, uni2h / hoptimus1 23.2 GiB -> 28.4 GiB."""
    from pathfusion.data.cache import cache_root
    from pathfusion.registry import get_registry

    try:
        n_rows = json.loads((cache_root(cfg) / "index.json").read_text())["n_rows"]
    except (OSError, KeyError, ValueError):
        return 0  # unknown: keep the script default
    dims = sum(get_registry("encoder").get(fm).embed_dim for fm in cfg["model"]["fms"])
    return int(math.ceil((n_rows * dims * 2 / 2**30 + overhead_gb) / utilisation))


def read_cv_result(rdir: Path, metric: str, n_folds: int) -> Optional[List[float]]:
    """Per-fold values of ``metric`` (e.g. best/val_c_index) if every fold finished."""
    vals = []
    for k in range(n_folds):
        f = rdir / f"fold{k}" / "result.json"
        if not f.is_file():
            return None
        v = json.loads(f.read_text()).get(metric)
        vals.append(float("nan") if v is None else float(v))
    return vals


def summarize(values: List[float]) -> tuple:
    finite = [v for v in values if math.isfinite(v)]
    if len(finite) != len(values) or not finite:
        return float("nan"), float("nan")
    mean = sum(finite) / len(finite)
    if len(finite) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in finite) / (len(finite) - 1)
    return mean, math.sqrt(var / len(finite))


def step(ctx: SearchContext, submitter: Submitter, max_rounds: int = 50) -> str:
    """Advance the search by one step. Returns 'waiting', 'submitted' or 'done'."""
    history = History(ctx.history_path)
    proposer = get_registry("proposer").get(ctx.proposer_name)()
    for _ in range(max_rounds):
        # 1. collect finished trials
        for rec in history.pending():
            cfg = ctx.trial_cfg(rec.trial_spec)
            n_folds = int(cfg["task"]["cv"]["n_folds"])
            rec.run_dir = str(run_dir(cfg, "cv"))   # recomputed: never trust a stored path
            vals = read_cv_result(Path(rec.run_dir), ctx.policy.metric, n_folds)
            state = submitter.state(rec.job_id) if rec.job_id else "UNKNOWN"
            if vals is not None:
                rec.fold_metrics = vals
                rec.mean, rec.se = summarize(vals)
                rec.status = "done" if math.isfinite(rec.mean) else "failed"
                rec.health, rec.health_detail = trial_health(Path(rec.run_dir), n_folds, ctx.policy.metric)
                rec.finished = time.time()
                history.put(rec)
            elif state in ("FAILED", "COMPLETED", "UNKNOWN"):
                rec.status, rec.finished = "failed", time.time()
                rec.rationale += f" [job {rec.job_id} ended {state} without all fold results]"
                history.put(rec)
        if history.pending():
            write_tables(ctx, history)
            return "waiting"

        # 2. propose
        out = proposer.propose(history, ctx.space, ctx.policy)
        for stage, text, chosen in out.decisions:
            history.decide(stage, text, chosen)
        if out.done:
            status = "blocked" if out.blocked else ("paused" if out.paused else "done")
            write_tables(ctx, history, best=out.best, status=status)
            return status

        # 3. reuse finished identical configs, submit the rest
        submitted: List[str] = []
        for p in out.proposals:
            cfg = ctx.trial_cfg(p.spec)
            rdir = run_dir(cfg, "cv")
            chash = config_hash(cfg)
            n_folds = int(cfg["task"]["cv"]["n_folds"])
            previous = history.by_spec(p.spec)
            if previous is not None and previous.status == "failed":
                rec = previous  # retry: same trial, one more attempt
                rec.attempts += 1
                rec.status, rec.finished, rec.run_dir = "submitted", None, str(rdir)
                rec.rationale += f" | {p.rationale}"
                tid = rec.trial_id
            else:
                tid = f"t{history.n_trials():03d}-{chash[:6]}"
                rec = TrialRecord(trial_id=tid, stage=p.stage, spec=p.spec.as_dict(), config_hash=chash,
                                  run_dir=str(rdir), rationale=p.rationale, proposer=proposer.name)
            vals = read_cv_result(rdir, ctx.policy.metric, n_folds)
            if vals is not None:
                rec.fold_metrics = vals
                rec.mean, rec.se = summarize(vals)
                rec.health, rec.health_detail = trial_health(rdir, n_folds, ctx.policy.metric)
                rec.status, rec.finished = "reused", time.time()
                rec.rationale += " [reused existing CV results with identical config]"
            else:
                # at most max_concurrent_trials at once: trial i waits for trial i - limit
                # (SLURM dependency chains), so all jobs are submitted now
                limit = ctx.policy.max_concurrent_trials
                after = [submitted[-limit]] if limit > 0 and len(submitted) >= limit else []
                rec.job_id = submitter.submit_trial(ctx.trial_overrides(p.spec, rec.stage), tid,
                                                    trial_memory_gb(cfg), after=after)
                submitted.append(rec.job_id)
            history.put(rec)
        if submitted:
            submitter.submit_step(after=submitted)
            write_tables(ctx, history)
            return "submitted"
        if not out.proposals:
            write_tables(ctx, history)
            return "waiting"
        # everything was reused: loop and propose again immediately
    raise RuntimeError("search step did not converge (too many reuse rounds)")


def aggregator_label(agg: Dict) -> str:
    """Readable aggregator name; regularized variants are spelled out."""
    name = agg["name"]
    if float(agg.get("entropy_weight", 0) or 0) > 0:
        name += f"+aem({agg['entropy_weight']:g})"
    return name


def trials_frame(history: History, default_lr=None, search_id: Optional[str] = None) -> pd.DataFrame:
    """One row per experiment, with every dimension spelled out."""
    chosen_in: Dict[str, List[str]] = {}
    for d in history.decisions:
        if d.chosen:
            chosen_in.setdefault(TrialSpec.from_dict(d.chosen).key(), []).append(d.stage)
    rows = []
    for r in sorted(history.trials.values(), key=lambda r: r.created):
        spec = r.trial_spec
        agg, fusion, head = dict(spec.aggregator), dict(spec.fusion), dict(spec.head)
        rows.append({
            "trial_id": r.trial_id, "stage": r.stage, "status": r.status,
            "fms": "+".join(spec.fms), "n_fms": len(spec.fms), "aggregator": aggregator_label(agg),
            "aggregator_params": json.dumps({k: v for k, v in agg.items() if k != "name"}),
            "fusion": fusion["name"] if len(spec.fms) > 1 else "-", "contrastive": spec.contrastive,
            "head": head["name"], "loss": dict(spec.loss).get("type", "base"),
            "lr": dict(spec.hparams).get("train.lr", default_lr),
            "hparams": (json.dumps({k: v for k, v in dict(spec.hparams).items() if k != "train.lr"})
                        if any(k != "train.lr" for k in dict(spec.hparams)) else "default"),
            "c_index_mean": r.mean, "c_index_se": r.se,
            "c_index_folds": ", ".join(f"{v:.4f}" for v in r.fold_metrics),
            "selected_in": ",".join(sorted(set(chosen_in.get(spec.key(), [])))),
            "health": ",".join(r.health) if r.health else ("ok" if r.ok else ""),
            "health_detail": r.health_detail,
            # W&B group holding the fold curves: the readable run name for trials run by this search,
            # the run directory name for reused results (runs from before readable names)
            "rationale": r.rationale,
            "wandb_cv_group": (f"{search_id}-{r.stage}-{spec.slug(default_lr)}"
                               if search_id and r.job_id and r.status != "reused"
                               else (Path(r.run_dir).resolve().name if r.run_dir else "")),
            "config_hash": r.config_hash, "job_id": r.job_id or "",
        })
    return pd.DataFrame(rows)


def stages_frame(history: History) -> pd.DataFrame:
    """One row per stage: what was compared, what was chosen and why (last decision of the stage)."""
    trials = list(history.trials.values())
    rows = []
    for stage in sorted({d.stage for d in history.decisions}, key=lambda x: (x[:2], x)):
        decs = [d for d in history.decisions if d.stage == stage]
        last = decs[-1]
        in_stage = [t for t in trials if t.stage == stage]
        rows.append({"stage": stage, "n_trials": len(in_stage),
                     "n_ok": sum(t.ok for t in in_stage),
                     "chosen": TrialSpec.from_dict(last.chosen).short() if last.chosen else "",
                     "decision": last.text, "n_decisions": len(decs)})
    return pd.DataFrame(rows)


def write_tables(ctx: SearchContext, history: History, best: Optional[TrialSpec] = None,
                 status: str = "running") -> None:
    trials = trials_frame(history, ctx.space.defaults.get("train.lr"), ctx.search_dir.name)
    stages = stages_frame(history)
    trials.to_csv(ctx.search_dir / "trials.csv", index=False)
    stages.to_csv(ctx.search_dir / "stages.csv", index=False)
    with open(ctx.search_dir / "decisions.md", "w") as fh:
        fh.write(f"# Search {ctx.search_dir.name}\n\nproposer: {ctx.proposer_name}, policy: "
                 f"{ctx.policy.name} (sha256 {ctx.policy.sha256()[:12]})\n\n")
        for d in history.decisions:
            fh.write(f"- **{d.stage}** {d.text}\n")
    if best is not None:
        (ctx.search_dir / "best.json").write_text(json.dumps(
            {"spec": best.as_dict(), "overrides": ctx.trial_overrides(best)}, indent=2))
    (ctx.search_dir / "status.txt").write_text(status + "\n")
    log_summary(ctx, history, trials, stages, best, status)


def log_summary(ctx: SearchContext, history: History, trials: pd.DataFrame, stages: pd.DataFrame,
                best: Optional[TrialSpec], status: str = "running") -> None:
    """Update the search's single wandb summary run (same run id at every step)."""
    from pathfusion.tracking import tracker_from_config

    sid = ctx.search_dir.name
    cfg = to_dict(load_config(ctx.experiment, overrides=ctx.base_overrides))
    cfg = {**cfg, "search": {"id": sid, "proposer": ctx.proposer_name, "policy": ctx.policy.to_dict(),
                             "policy_sha256": ctx.policy.sha256(), "space": ctx.space.to_dict()}}
    ok = [r for r in history.trials.values() if r.ok]
    sign = 1.0 if ctx.policy.higher_is_better else -1.0
    top = max(ok, key=lambda r: sign * r.mean) if ok else None
    summary = {"n_trials": len(history.trials), "n_ok": len(ok),
               "n_failed": sum(r.status == "failed" for r in history.trials.values()),
               "n_reused": sum(r.status == "reused" for r in history.trials.values()),
               "status": status, "stages_enabled": ",".join(ctx.policy.stages)}
    if top is not None:
        summary.update({"top/config": top.trial_spec.short(), "top/c_index_mean": top.mean, "top/c_index_se": top.se})
    if best is not None:
        rec = history.by_spec(best)
        summary.update({"selected/config": best.short(),
                        "selected/c_index_mean": rec.mean if rec else None,
                        "selected/c_index_se": rec.se if rec else None})
    with tracker_from_config(cfg, job_type="search_summary", group=f"search-{sid}", tags=[f"search:{sid}"],
                             name=f"search-{sid}", run_id=f"search-{sid}") as tracker:
        tracker.set_summary(summary)
        tracker.log_table("search/trials", trials.astype(str) if len(trials) else trials)
        tracker.log_table("search/stages", stages.astype(str) if len(stages) else stages)
        tracker.log_table("search/decisions", [[d.stage, d.text] for d in history.decisions],
                          columns=["stage", "decision"])
