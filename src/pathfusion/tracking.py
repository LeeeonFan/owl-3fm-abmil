"""Experiment tracking (Weights & Biases) behind one small interface.

Modes:
  online   - stream to wandb.ai (cluster default)
  offline  - write locally, upload later with ``wandb sync``
  disabled - every call is a no-op (submission container)

If ``online`` cannot start, the tracker falls back to ``offline``. With
``required=True`` (cluster runs) it raises if no mode could start, so a
training or inference run is never silently unrecorded. With
``required=False`` (container) it degrades to ``disabled`` and never raises.
Errors inside logging calls are reported once as warnings and never crash
the caller.
"""

from __future__ import annotations

import os
import platform
import socket
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from pathfusion.config import config_hash, git_info, to_dict

VALID_MODES = ("online", "offline", "disabled")
_MODE_ALIASES = {"run": "online", "dryrun": "offline"}


class TrackingError(RuntimeError):
    """Raised when tracking is required but could not be started."""


def resolve_mode(mode: Optional[str] = None) -> str:
    """Explicit argument > PFM_TRACKING_MODE > WANDB_MODE > online."""
    for candidate in (mode, os.environ.get("PFM_TRACKING_MODE"), os.environ.get("WANDB_MODE")):
        if candidate:
            value = _MODE_ALIASES.get(candidate.lower(), candidate.lower())
            if value not in VALID_MODES:
                raise ValueError(f"invalid tracking mode '{candidate}'; use one of {VALID_MODES}")
            return value
    return "online"


def run_metadata(cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Provenance attached to every run."""
    meta: Dict[str, Any] = {
        "git": git_info(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    if cfg is not None:
        meta["config_hash"] = config_hash(cfg)
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            meta["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return meta


class Tracker:
    """Thin, failure-tolerant wrapper around a wandb run."""

    def __init__(
        self,
        *,
        job_type: str,
        config: Optional[Mapping[str, Any]] = None,
        group: Optional[str] = None,
        tags: Sequence[str] = (),
        name: Optional[str] = None,
        notes: Optional[str] = None,
        project: Optional[str] = None,
        entity: Optional[str] = None,
        mode: Optional[str] = None,
        required: bool = True,
        run_dir: Optional[str | os.PathLike] = None,
        init_timeout: float = 120.0,
        run_id: Optional[str] = None,
    ) -> None:
        self.requested_mode = resolve_mode(mode)
        self.mode = self.requested_mode
        self.required = required
        self._run = None
        self._wandb = None
        self._warned: set[str] = set()

        cfg_dict = to_dict(config) if config is not None else {}
        self.metadata = run_metadata(cfg_dict if config is not None else None)
        if self.mode == "disabled":
            return

        try:
            import wandb
        except ImportError:
            self._give_up("wandb is not installed")
            return
        self._wandb = wandb

        attempts = [self.mode] + (["offline"] if self.mode == "online" else [])
        last_error: Optional[BaseException] = None
        for attempt in attempts:
            try:
                self._run = wandb.init(
                    project=project or os.environ.get("WANDB_PROJECT"),
                    entity=entity or os.environ.get("WANDB_ENTITY"),
                    job_type=job_type,
                    group=group,
                    tags=list(tags),
                    name=name,
                    notes=notes,
                    config={**cfg_dict, "meta": self.metadata},
                    dir=str(run_dir) if run_dir is not None else os.environ.get("WANDB_DIR"),
                    mode=attempt,
                    # Only logged metrics are kept: no system stats, console logs,
                    # code snapshots, requirements or machine info.
                    settings=wandb.Settings(
                        init_timeout=init_timeout, x_disable_stats=True, x_disable_meta=True,
                        x_disable_machine_info=True, console="off", save_code=False,
                        x_save_requirements=False, disable_job_creation=True),
                    **({"id": run_id, "resume": "allow"} if run_id else {}),
                )
                if attempt != self.requested_mode:
                    warnings.warn(f"tracking: '{self.requested_mode}' failed, running '{attempt}'")
                self.mode = attempt
                return
            except Exception as exc:  # wandb raises a variety of error types
                last_error = exc
        self._give_up(f"could not start wandb ({type(last_error).__name__}: {last_error})")

    # ------------------------------------------------------------------ state
    def _give_up(self, reason: str) -> None:
        if self.required:
            raise TrackingError(
                f"tracking is required but unavailable: {reason}. "
                "Set mode=offline and sync later, or required=false outside the cluster."
            )
        warnings.warn(f"tracking disabled: {reason}")
        self.mode = "disabled"
        self._run = None

    @property
    def active(self) -> bool:
        return self._run is not None

    @property
    def run_id(self) -> Optional[str]:
        return self._run.id if self._run is not None else None

    @property
    def url(self) -> Optional[str]:
        if self._run is None or self.mode != "online":
            return None
        return self._run.url

    @property
    def local_dir(self) -> Optional[Path]:
        return Path(self._run.dir) if self._run is not None else None

    def _safe(self, what: str, fn, *args, **kwargs):
        if self._run is None:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if what not in self._warned:
                self._warned.add(what)
                warnings.warn(f"tracking: {what} failed ({type(exc).__name__}: {exc})")
            return None

    # ---------------------------------------------------------------- logging
    def log(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        self._safe("log", self._run.log if self._run else None, dict(metrics), step=step)

    def set_summary(self, values: Mapping[str, Any]) -> None:
        def _update():
            for key, value in values.items():
                self._run.summary[key] = value

        self._safe("summary", _update)

    def update_config(self, values: Mapping[str, Any]) -> None:
        self._safe("config", lambda: self._run.config.update(dict(values), allow_val_change=True))

    def log_table(
        self,
        key: str,
        rows: Any,
        columns: Optional[Sequence[str]] = None,
    ) -> None:
        """Log a table from a pandas DataFrame or a list of row sequences."""

        def _table():
            if hasattr(rows, "to_dict") and hasattr(rows, "columns"):
                table = self._wandb.Table(dataframe=rows)
            else:
                table = self._wandb.Table(columns=list(columns or []), data=[list(r) for r in rows])
            self._run.log({key: table})

        self._safe(f"table:{key}", _table)

    def log_image(self, key: str, image: Any, caption: Optional[str] = None) -> None:
        self._safe(f"image:{key}", lambda: self._run.log({key: self._wandb.Image(image, caption=caption)}))

    def log_artifact(
        self,
        name: str,
        type: str,
        paths: Iterable[str | os.PathLike],
        metadata: Optional[Mapping[str, Any]] = None,
        aliases: Sequence[str] = (),
    ) -> Optional[str]:
        """Upload files/directories as a versioned artifact. Returns its name."""

        def _artifact():
            artifact = self._wandb.Artifact(name=name, type=type, metadata=dict(metadata or {}))
            for path in paths:
                path = Path(path)
                if path.is_dir():
                    artifact.add_dir(str(path), name=path.name)
                else:
                    artifact.add_file(str(path), name=path.name)
            self._run.log_artifact(artifact, aliases=list(aliases) or None)
            return artifact.name

        return self._safe(f"artifact:{name}", _artifact)

    def finish(self, exit_code: int = 0) -> None:
        if self._run is None:
            return
        run, self._run = self._run, None
        try:
            run.finish(exit_code=exit_code)
        except Exception as exc:
            warnings.warn(f"tracking: finish failed ({type(exc).__name__}: {exc})")

    def __enter__(self) -> "Tracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish(exit_code=1 if exc_type is not None else 0)


def default_run_name(cfg: Mapping[str, Any], job_type: str, detail: Optional[str] = None) -> str:
    """Readable run name: '<stage>-<task>[-<detail>]-<config hash>'."""
    task = (cfg.get("task") or {}).get("name", "notask")
    parts = [job_type, task] + ([detail] if detail else []) + [config_hash(cfg, length=6)]
    return "-".join(parts)


def tracker_from_config(
    cfg: Mapping[str, Any],
    *,
    job_type: str,
    group: Optional[str] = None,
    tags: Sequence[str] = (),
    name: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Tracker:
    """Build a Tracker from the ``tracking`` section of a composed config.

    ``run_id`` reuses (resumes) one wandb run across processes, e.g. a search
    summary updated by every search step."""
    cfg_dict = to_dict(cfg)
    tcfg: Dict[str, Any] = dict(cfg_dict.get("tracking") or {})
    base_tags: List[str] = list(tcfg.get("tags") or [])
    task = cfg_dict.get("task") or {}
    if task.get("name"):
        base_tags.append(f"task:{task['name']}")
    base_tags.append(f"stage:{job_type}")
    return Tracker(
        job_type=job_type,
        config=cfg_dict,
        group=group,
        tags=sorted(set(base_tags + list(tags))),
        name=name or default_run_name(cfg_dict, job_type),
        project=tcfg.get("project"),
        entity=tcfg.get("entity"),
        mode=tcfg.get("mode"),
        required=bool(tcfg.get("required", True)),
        run_id=run_id,
    )
