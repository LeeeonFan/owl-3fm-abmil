"""Data-driven tile phenotypes (unsupervised) and their link to outcome.

Tiles of the training patients are clustered in a PCA space of one encoder's
features. Clusters are morphological phenotypes learned from the data alone,
without any annotation or grading system. For reports we use:
  * the patient's tile composition over phenotypes,
  * how the patient's attribution mass distributes over phenotypes,
  * each phenotype's association with outcome on the training cohort
    (univariate Cox on the per-patient phenotype fraction).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from pathfusion.seeding import derive_seed, rng


@dataclass
class PhenotypeModel:
    encoder: str
    mean: np.ndarray        # (D,)
    components: np.ndarray  # (P, D)
    centers: np.ndarray     # (K, P)
    info: Dict = field(default_factory=dict)

    @property
    def n_clusters(self) -> int:
        return len(self.centers)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float32) - self.mean) @ self.components.T

    def assign(self, x: np.ndarray, batch: int = 65536) -> np.ndarray:
        out = np.empty(len(x), dtype=np.int64)
        c2 = (self.centers ** 2).sum(1)
        for s in range(0, len(x), batch):
            z = self.transform(x[s:s + batch])
            out[s:s + batch] = np.argmin(c2[None, :] - 2 * z @ self.centers.T, axis=1)
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        np.savez(path.with_suffix(".npz"), mean=self.mean, components=self.components, centers=self.centers)
        path.with_suffix(".json").write_text(json.dumps({"encoder": self.encoder, **self.info}, indent=2, default=str))

    @classmethod
    def load(cls, path: str | Path) -> "PhenotypeModel":
        path = Path(path)
        arrays = np.load(path.with_suffix(".npz"))
        info = json.loads(path.with_suffix(".json").read_text())
        return cls(encoder=info.pop("encoder"), mean=arrays["mean"], components=arrays["components"],
                   centers=arrays["centers"], info=info)


def fit_phenotypes(
    tiles_by_slide: Mapping[str, np.ndarray],
    encoder: str,
    n_clusters: int = 10,
    n_components: int = 32,
    tiles_per_slide: int = 2000,
    seed: int = 0,
) -> PhenotypeModel:
    """Fit PCA + k-means on a seeded subsample of tiles from each slide."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    parts = []
    for sid in sorted(tiles_by_slide):
        x = tiles_by_slide[sid]
        if len(x) > tiles_per_slide:
            x = x[np.sort(rng(seed, "phenotype_fit", sid).choice(len(x), tiles_per_slide, replace=False))]
        parts.append(np.asarray(x, dtype=np.float32))
    data = np.concatenate(parts)
    pca = PCA(n_components=n_components, random_state=derive_seed(seed, "phenotype_pca"))
    z = pca.fit_transform(data)
    km = KMeans(n_clusters=n_clusters, n_init=4, random_state=derive_seed(seed, "phenotype_kmeans")).fit(z)
    info = {"n_clusters": n_clusters, "n_components": n_components, "tiles_per_slide": tiles_per_slide,
            "seed": seed, "n_fit_tiles": int(len(data)), "n_slides": len(parts),
            "explained_variance": float(pca.explained_variance_ratio_.sum()), "inertia": float(km.inertia_)}
    return PhenotypeModel(encoder=encoder, mean=pca.mean_.astype(np.float32),
                          components=pca.components_.astype(np.float32),
                          centers=km.cluster_centers_.astype(np.float32), info=info)


def composition(labels: np.ndarray, n_clusters: int) -> np.ndarray:
    counts = np.bincount(np.asarray(labels), minlength=n_clusters).astype(np.float64)
    return counts / max(counts.sum(), 1.0)


def cluster_outcome_table(compositions: np.ndarray, time: np.ndarray, event: np.ndarray) -> pd.DataFrame:
    """Univariate Cox per phenotype: hazard ratio per 1 SD of the patient's phenotype fraction."""
    from lifelines import CoxPHFitter

    rows = []
    for k in range(compositions.shape[1]):
        frac = compositions[:, k]
        sd = frac.std()
        row = {"phenotype": k, "mean_fraction": float(frac.mean()), "hr_per_sd": np.nan,
               "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
        if sd > 0:
            df = pd.DataFrame({"x": (frac - frac.mean()) / sd, "time": time, "event": event})
            try:
                cph = CoxPHFitter(penalizer=1e-3).fit(df, duration_col="time", event_col="event")
                s = cph.summary.loc["x"]
                row.update(hr_per_sd=float(s["exp(coef)"]), ci_low=float(s["exp(coef) lower 95%"]),
                           ci_high=float(s["exp(coef) upper 95%"]), p=float(s["p"]))
            except Exception:  # convergence problems leave NaNs
                pass
        rows.append(row)
    return pd.DataFrame(rows)


def attribution_by_phenotype(labels: np.ndarray, attribution: np.ndarray, n_clusters: int) -> pd.DataFrame:
    """Per phenotype: share of tiles, of risk-increasing and of risk-decreasing attribution."""
    labels = np.asarray(labels)
    a = np.asarray(attribution, dtype=np.float64)
    pos, neg = np.clip(a, 0, None), np.clip(-a, 0, None)
    return pd.DataFrame({
        "phenotype": np.arange(n_clusters),
        "tile_share": composition(labels, n_clusters),
        "increase_share": np.bincount(labels, weights=pos, minlength=n_clusters) / max(pos.sum(), 1e-12),
        "decrease_share": np.bincount(labels, weights=neg, minlength=n_clusters) / max(neg.sum(), 1e-12),
    })


def representative_tiles(model: PhenotypeModel, x: np.ndarray, per_cluster: int = 4) -> Dict[int, np.ndarray]:
    """Row indices of the tiles closest to each phenotype center."""
    z = model.transform(x)
    out = {}
    for k in range(model.n_clusters):
        d = ((z - model.centers[k]) ** 2).sum(1)
        out[k] = np.argsort(d, kind="stable")[:per_cluster]
    return out


def phenotype_names(path: Optional[str | Path]) -> Dict[int, str]:
    """Optional human-written names (JSON {cluster: name}) made during development."""
    if path is None or not Path(path).is_file():
        return {}
    return {int(k): str(v) for k, v in json.loads(Path(path).read_text()).items()}
