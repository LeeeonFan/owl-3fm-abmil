"""Config composition, hashing and provenance.

An experiment YAML names one config per group in a ``defaults`` mapping, e.g.::

    defaults:
      paths: fir
      task: owl_bcr
      tracking: fir
      model/aggregator: gated_abmil

Each entry loads ``configs/<group>/<name>.yaml`` and places it at the matching
(possibly nested) key. The experiment body is merged on top, then command-line
style dotlist overrides (``train.lr=1e-4``). The result is fully resolved so
that what gets logged is exactly what ran.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "configs"

# Keys that describe where/how a run executes rather than what it computes.
# They are excluded from the config hash so the same experiment hashes the
# same on the cluster and inside the submission container.
DEFAULT_HASH_EXCLUDE = ("paths", "run", "tracking", "meta")
# Nested keys that change how a run executes, never its result.
EXECUTION_ONLY_KEYS = ("data.preload", "train.diagnostics",
                       # which encoders an extraction job computes, and how fast, never changes a training run
                       "extraction.encoders", "extraction.num_workers", "extraction.batch_size")


def _set_nested(target: Dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split("/")
    node = target
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_config(
    experiment: str | os.PathLike,
    overrides: Optional[Sequence[str]] = None,
    config_root: Optional[str | os.PathLike] = None,
) -> DictConfig:
    """Compose and resolve an experiment config.

    ``experiment`` is a path to a YAML file or a name under
    ``configs/experiment/``.
    """
    root = Path(config_root) if config_root is not None else CONFIG_ROOT
    exp_path = Path(experiment)
    if not exp_path.suffix:
        exp_path = root / "experiment" / f"{experiment}.yaml"
    if not exp_path.is_file():
        raise FileNotFoundError(f"experiment config not found: {exp_path}")

    exp = OmegaConf.load(exp_path)
    defaults = exp.pop("defaults", None) or {}
    if not isinstance(defaults, Mapping):
        raise TypeError("'defaults' must be a mapping of group -> config name")

    layered: Dict[str, Any] = {}
    for group, name in defaults.items():
        if name is None:
            continue
        group_file = root / group / f"{name}.yaml"
        if not group_file.is_file():
            raise FileNotFoundError(f"config '{group}/{name}' not found: {group_file}")
        _set_nested(layered, group, OmegaConf.to_container(OmegaConf.load(group_file)))

    cfg = OmegaConf.merge(OmegaConf.create(layered), exp)
    cfg = apply_overrides(cfg, overrides or [])
    OmegaConf.resolve(cfg)
    return cfg  # type: ignore[return-value]


def apply_overrides(cfg: DictConfig, overrides: Sequence[str]) -> DictConfig:
    """Apply command-line style overrides.

    ``key=value``   merge (dicts are merged key by key)
    ``key:=value``  replace the node at ``key`` entirely (value parsed as YAML),
                    e.g. ``model.aggregator:={name: mean}`` drops gated_abmil's
                    parameters instead of merging into them.
    """
    import yaml

    merges, replaces = [], []
    for item in overrides:
        key, sep, value = item.partition("=")
        if sep and key.endswith(":"):
            replaces.append((key[:-1].strip(), _sci_floats(yaml.safe_load(value))))
        else:
            merges.append(item)
    if merges:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(merges))
    for key, value in replaces:
        OmegaConf.update(cfg, key, value, merge=False, force_add=True)
    return cfg


# Scientific notation without a dot (e.g. "1e-05", what json.dumps writes for
# 1e-5). PyYAML follows YAML 1.1 and loads it as a string; OmegaConf (used for
# "key=value" merges) loads it as a float. Converting it keeps both override
# forms, and therefore config hashes, identical.
_SCI_FLOAT = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)[eE][-+]?\d+")


def _sci_floats(value: Any) -> Any:
    if isinstance(value, str) and _SCI_FLOAT.fullmatch(value):
        return float(value)
    if isinstance(value, dict):
        return {k: _sci_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sci_floats(v) for v in value]
    return value


def to_dict(cfg: DictConfig | Mapping[str, Any]) -> Dict[str, Any]:
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    return dict(cfg)


def _location_free(value: Any, roots: Sequence[Tuple[str, str]]) -> Any:
    """Replace storage-root prefixes in strings by '<paths.key>' placeholders."""
    if isinstance(value, dict):
        return {k: _location_free(v, roots) for k, v in value.items()}
    if isinstance(value, list):
        return [_location_free(v, roots) for v in value]
    if isinstance(value, str):
        for key, root in roots:
            if value == root or value.startswith(root.rstrip("/") + "/"):
                return f"<paths.{key}>" + value[len(root.rstrip("/")):]
    return value


def config_hash(
    cfg: DictConfig | Mapping[str, Any],
    exclude: Iterable[str] = DEFAULT_HASH_EXCLUDE,
    length: int = 12,
) -> str:
    """Stable short hash of the computation-defining part of a config.

    Sections in ``exclude`` are dropped, and any string that starts with one of
    the ``paths`` roots is rewritten relative to that root, so the same
    experiment hashes identically on the cluster and inside the container.
    """
    full = to_dict(cfg)
    paths = full.get("paths") or {}
    roots = sorted(
        ((k, v) for k, v in paths.items() if isinstance(v, str) and v.startswith("/")),
        key=lambda kv: len(kv[1]),
        reverse=True,  # longest (most specific) root first
    )
    data = {k: v for k, v in full.items() if k not in set(exclude)}
    data = json.loads(json.dumps(data, default=str))  # deep copy before removing keys
    for dotted in EXECUTION_ONLY_KEYS:
        parts = dotted.split(".")
        cur = data
        for part in parts[:-1]:
            cur = cur.get(part) if isinstance(cur, dict) else None
        if isinstance(cur, dict):
            cur.pop(parts[-1], None)
    data = _location_free(data, roots)
    blob = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:length]


def file_sha256(path: str | os.PathLike, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info(repo_root: str | os.PathLike = REPO_ROOT) -> Dict[str, Any]:
    """Commit and dirty flag of the code that is running.

    Falls back to ``PFM_GIT_COMMIT`` (set at container build time) when the
    code does not live in a git checkout.
    """
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return {"commit": commit, "dirty": bool(status)}
    except (OSError, subprocess.SubprocessError):
        return {"commit": os.environ.get("PFM_GIT_COMMIT"), "dirty": None}
