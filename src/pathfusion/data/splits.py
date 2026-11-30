"""Cross-validation folds inside an existing split.

The train/val/test assignment comes from the manifest and is never changed.
For model search we additionally cut the patients of one split (cv.source_split,
default "train") into K stratified folds. Folds are deterministic given (patients, labels, K, seed), are written
to a file once, and are verified against the cohort on every later load.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Hashable, List, Sequence, Tuple

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from pathfusion.config import file_sha256


class FoldError(ValueError):
    """Stored folds do not match the cohort."""


def make_folds(
    patient_ids: Sequence[str],
    strata: Sequence[Hashable],
    n_folds: int,
    seed: int,
) -> pd.DataFrame:
    """Assign each patient to one of ``n_folds`` folds, stratified by ``strata``."""
    if len(patient_ids) != len(strata):
        raise ValueError("patient_ids and strata must have the same length")
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("patient_ids must be unique")
    order = sorted(range(len(patient_ids)), key=lambda i: patient_ids[i])
    ids = [patient_ids[i] for i in order]
    y = [str(strata[i]) for i in order]
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = [0] * len(ids)
    for k, (_, held_out) in enumerate(splitter.split(ids, y)):
        for i in held_out:
            fold[i] = k
    return pd.DataFrame({"patient_id": ids, "fold": fold})


def load_or_create_folds(
    path: str | Path,
    patient_ids: Sequence[str],
    strata: Sequence[Hashable],
    n_folds: int,
    seed: int,
) -> Tuple[pd.DataFrame, str]:
    """Return (folds, sha256 of the folds file); create the file if absent.

    An existing file is never regenerated silently: if it does not match the
    given patients or K, a FoldError is raised.
    """
    path = Path(path)
    if path.is_file():
        folds = pd.read_csv(path, dtype={"patient_id": str, "fold": int})
        if set(folds["patient_id"]) != set(patient_ids) or folds["fold"].nunique() != n_folds:
            raise FoldError(
                f"{path} does not match the current cohort (patients or K differ); "
                "refusing to overwrite. Use a new file name for a new fold set."
            )
    else:
        folds = make_folds(patient_ids, strata, n_folds, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic: parallel fold processes may create the (identical) file at once.
        tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
        folds.to_csv(tmp, index=False)
        os.replace(tmp, path)
    return folds, file_sha256(path)


def cv_source(patients: Sequence[Any], stratum: Callable[[Any], Hashable]) -> Tuple[List[str], List[Hashable]]:
    """(patient ids, strata) of the patients the CV folds are cut from (the records of
    ``cv.source_split``); ``stratum(labels)`` gives the stratification value."""
    return [p.patient_id for p in patients], [stratum(p.labels) for p in patients]


def fold_partition(folds: pd.DataFrame, k: int) -> Tuple[List[str], List[str]]:
    """(train patient ids, held-out patient ids) for fold ``k``."""
    held_out = folds["fold"] == k
    return folds.loc[~held_out, "patient_id"].tolist(), folds.loc[held_out, "patient_id"].tolist()
