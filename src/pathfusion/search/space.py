"""Search space and trial specifications."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

# fusions whose prediction is produced inside the fusion (need the identity head)
LATE_FUSIONS = ("late_mean", "late_learned")
# fusions without per-FM slide embeddings (contrastive alignment not applicable)
NO_FM_EMBEDDINGS = ("early_concat",)
# must equal the head of the base model config so identical trials hash identically
DEFAULT_HEAD = {"name": "cox", "dropout": 0.0}
# abbreviations of hyperparameter names in run names
SHORT_KEYS = {"weight_decay": "wd"}
# loss (task.type) -> the head whose output matches it (cox: 1 risk, nll_surv: one logit per time bin)
LOSS_HEADS = {"survival": "cox", "survival_nll": "nll_surv"}
# loss tag in run names of trials whose head does not show the loss (late fusions: identity head)
LOSS_TAGS = {"survival_nll": "nll"}


@dataclass(frozen=True)
class TrialSpec:
    """One model configuration to evaluate (all other settings come from the base experiment).

    ``loss`` (optional): the task settings of the loss, e.g. {"type": "survival_nll", "n_bins": 4,
    "alpha": 0.0}; they become ``task.*`` overrides and choose the matching head (LOSS_HEADS).
    Empty: the loss of the base experiment (and its overrides) is used, as before.
    """

    fms: Tuple[str, ...]
    aggregator: Tuple[Tuple[str, Any], ...]
    fusion: Tuple[Tuple[str, Any], ...] = (("name", "concat"),)
    head: Tuple[Tuple[str, Any], ...] = (("dropout", 0.0), ("name", "cox"))
    contrastive: bool = False
    hparams: Tuple[Tuple[str, Any], ...] = ()
    loss: Tuple[Tuple[str, Any], ...] = ()

    @staticmethod
    def make(fms, aggregator: Mapping, fusion: Optional[Mapping] = None, head: Optional[Mapping] = None,
             contrastive: bool = False, hparams: Optional[Mapping] = None,
             loss: Optional[Mapping] = None) -> "TrialSpec":
        fusion = dict(fusion or {"name": "concat"})
        head = dict(head or DEFAULT_HEAD)
        loss = dict(loss or {})
        fms = tuple(fms)
        if loss:
            if loss.get("type") not in LOSS_HEADS:
                raise ValueError(f"unknown loss type {loss.get('type')!r}; known: {sorted(LOSS_HEADS)}")
            if head.get("name") == "identity":
                head = dict(DEFAULT_HEAD)
            head["name"] = LOSS_HEADS[loss["type"]]
        if len(fms) == 1:
            fusion, contrastive = {"name": "concat"}, False
        if fusion["name"] in LATE_FUSIONS:
            head = {"name": "identity"}
        elif head.get("name") == "identity":
            head = dict(DEFAULT_HEAD)
        if fusion["name"] in NO_FM_EMBEDDINGS:
            contrastive = False
        return TrialSpec(fms=fms, aggregator=_freeze(aggregator), fusion=_freeze(fusion), head=_freeze(head),
                         contrastive=bool(contrastive), hparams=_freeze(hparams or {}), loss=_freeze(loss))

    def as_dict(self) -> Dict[str, Any]:
        d = {"fms": list(self.fms), "aggregator": dict(self.aggregator), "fusion": dict(self.fusion),
             "head": dict(self.head), "contrastive": self.contrastive, "hparams": dict(self.hparams)}
        if self.loss:   # only when set: keys of trials without a loss stay as before
            d["loss"] = dict(self.loss)
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "TrialSpec":
        return TrialSpec.make(d["fms"], d["aggregator"], d.get("fusion"), d.get("head"),
                              d.get("contrastive", False), d.get("hparams"), d.get("loss"))

    def key(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True)

    def overrides(self) -> List[str]:
        """Config overrides turning the base experiment into this trial."""
        out = [
            f"model.fms:={json.dumps(list(self.fms))}",
            f"model.aggregator:={json.dumps(dict(self.aggregator))}",
            f"model.fusion:={json.dumps(dict(self.fusion))}",
            f"model.head:={json.dumps(dict(self.head))}",
            f"model.contrastive.enabled={str(self.contrastive).lower()}",
        ]
        out += [f"task.{k}:={json.dumps(v)}" for k, v in self.loss]
        out += [f"{k}:={json.dumps(v)}" for k, v in self.hparams]
        return out

    def short(self) -> str:
        agg = dict(self.aggregator)
        bits = ["+".join(self.fms), agg["name"] + (f"+aem({agg['entropy_weight']:g})"
                                                   if float(agg.get("entropy_weight", 0) or 0) > 0 else "")]
        if len(self.fms) > 1:
            bits.append(dict(self.fusion)["name"] + ("+con" if self.contrastive else ""))
        bits.append(dict(self.head)["name"])
        if self.loss:
            bits.append(f"loss={dict(self.loss)['type']}")
        bits += [f"{k.split('.')[-1]}={v}" for k, v in self.hparams]
        return " / ".join(bits)

    def slug(self, default_lr: Any = None) -> str:
        """Compact name for run names, e.g. 'virchow2+uni2h-mean-late_mean-lr3e-05'."""
        agg = dict(self.aggregator)
        ew = float(agg.get("entropy_weight", 0) or 0)
        parts = ["+".join(self.fms), agg["name"] + (f"+aem{ew:g}" if ew > 0 else "")]
        if len(self.fms) > 1:
            parts.append(dict(self.fusion)["name"] + ("+con" if self.contrastive else ""))
        head = dict(self.head)["name"]
        if head not in ("cox", "identity"):
            parts.append(head)
        hp = dict(self.hparams)
        lr = hp.pop("train.lr", default_lr)
        if lr is not None:
            mant, exp = f"{float(lr):.3e}".split("e")
            parts.append(f"lr{mant.rstrip('0').rstrip('.')}e{exp}")
        for k, v in sorted(hp.items()):
            short = SHORT_KEYS.get(k.split(".")[-1], k.split(".")[-1])
            parts.append(f"{short}{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{short}{v}")
        # the identity head of late fusions does not show the loss: tag it at the end (as the grids'
        # name_tag did, so names of earlier trials are unchanged)
        tag = LOSS_TAGS.get(dict(self.loss).get("type", ""))
        if tag and head == "identity":
            parts.append(tag)
        return "-".join(parts)


def _freeze(d: Mapping[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    return tuple(sorted((k, v if not isinstance(v, list) else tuple(v)) for k, v in dict(d).items()))


@dataclass
class SearchSpace:
    fms: List[str]
    aggregators: List[Dict[str, Any]]
    fusions: List[Dict[str, Any]] = field(default_factory=lambda: [{"name": "concat"}])
    contrastive: List[bool] = field(default_factory=lambda: [False])
    heads: List[Dict[str, Any]] = field(default_factory=lambda: [dict(DEFAULT_HEAD)])
    # losses: task settings per candidate loss, e.g. [{type: survival_nll, n_bins: 4, alpha: 0.0},
    # {type: survival}]; the first is used from S1 on, S1b compares all (each picks its head).
    # Empty: the base experiment's loss, and S1b compares ``heads`` as before.
    losses: List[Dict[str, Any]] = field(default_factory=list)
    hparams: Dict[str, List[Any]] = field(default_factory=dict)   # S4: model-specific key -> candidate values
    defaults: Dict[str, Any] = field(default_factory=dict)        # config key -> base value
    lr: Dict[str, Any] = field(default_factory=dict)              # per-candidate lr: {grid, bounds, factor,
    #                                                               extend_edges, auto_extend}
    fusion_fms: List[str] = field(default_factory=list)          # S3 on these FMs instead of the S2 selection

    @classmethod
    def load(cls, path: str | Path) -> "SearchSpace":
        d = yaml.safe_load(Path(path).read_text())
        return cls(**d)

    def to_dict(self) -> Dict[str, Any]:
        return {"fms": self.fms, "aggregators": self.aggregators, "fusions": self.fusions,
                "contrastive": self.contrastive, "heads": self.heads, "losses": self.losses,
                "hparams": self.hparams,
                "defaults": self.defaults, "lr": self.lr, "fusion_fms": self.fusion_fms}
