"""Read a downstream manifest into patient and slide records.

The manifest is the single source of truth for which slides exist, which
patient they belong to, which split the patient is in, and the labels. This
module never creates or changes splits; it only validates them.

Column names are not hard-coded: each task config maps logical names
(patient_id, slide_id, split, exclude, image, plus task label columns) to
manifest columns.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional
from urllib.parse import unquote, urlparse

import pandas as pd

DEFAULT_COLUMNS: Dict[str, str] = {
    "patient_id": "patient_id",
    "slide_id": "slide_id",
    "split": "split",
    "exclude": "exclude_reason",
    "image": "image_uri",
}


class ManifestError(ValueError):
    """The manifest violates an invariant (leakage, duplicates, bad labels)."""


@dataclass(frozen=True)
class SlideRecord:
    slide_id: str
    patient_id: str
    image_uri: str
    image_path: Optional[Path]


@dataclass
class PatientRecord:
    patient_id: str
    split: str
    slide_ids: List[str] = field(default_factory=list)
    labels: Optional[Dict[str, Any]] = None


def uri_to_path(uri: str) -> Optional[Path]:
    """``file:///abs/path`` or a plain absolute path -> Path; other schemes -> None."""
    if not isinstance(uri, str) or not uri:
        return None
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    if parsed.scheme == "" and uri.startswith("/"):
        return Path(uri)
    return None


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == ""


class Cohort:
    """Patients and slides of one task, validated."""

    def __init__(self, patients: Dict[str, PatientRecord], slides: Dict[str, SlideRecord], source: str) -> None:
        self.patients = patients
        self.slides = slides
        self.source = source

    def split(self, name: str) -> List[PatientRecord]:
        return [p for p in self.patients.values() if p.split == name]

    def split_names(self) -> List[str]:
        return sorted({p.split for p in self.patients.values()})

    def slides_of(self, patient_id: str) -> List[SlideRecord]:
        return [self.slides[s] for s in self.patients[patient_id].slide_ids]

    def summary(self) -> Dict[str, Any]:
        """Counts only; contains no labels or identifiers."""
        per_patient = Counter(len(p.slide_ids) for p in self.patients.values())
        return {
            "n_patients": len(self.patients),
            "n_slides": len(self.slides),
            "patients_per_split": dict(Counter(p.split for p in self.patients.values())),
            "slides_per_patient_hist": {int(k): int(v) for k, v in sorted(per_patient.items())},
            "n_missing_image_path": sum(1 for s in self.slides.values() if s.image_path is None),
        }


def load_cohort(
    manifest_path: str | Path,
    columns: Optional[Mapping[str, str]] = None,
    filters: Optional[Mapping[str, Any]] = None,
    parse_labels: Optional[Callable[[Mapping[str, Any]], Optional[Dict[str, Any]]]] = None,
    label_columns: Optional[Mapping[str, str]] = None,
) -> Cohort:
    """Load and validate a manifest.

    ``parse_labels`` receives a mapping of logical label name -> raw value
    (one per patient) and returns typed labels, or None if the patient has no
    labels (allowed, e.g. for inference cohorts). It must raise on invalid values.
    """
    cols = {**DEFAULT_COLUMNS, **dict(columns or {})}
    label_columns = dict(label_columns or {})
    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)

    required = [cols["patient_id"], cols["slide_id"], cols["split"], cols["image"], *label_columns.values()]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ManifestError(f"{manifest_path}: missing columns {missing}")

    for column, value in (filters or {}).items():
        if column not in df.columns:
            raise ManifestError(f"{manifest_path}: filter column '{column}' not found")
        df = df[df[column] == str(value)]

    if cols.get("exclude") in df.columns:
        df = df[df[cols["exclude"]].map(_is_blank)]
    df = df[~df[cols["split"]].map(_is_blank)]
    if df.empty:
        raise ManifestError(f"{manifest_path}: no usable rows after filtering")

    duplicated = df[cols["slide_id"]].duplicated()
    if duplicated.any():
        raise ManifestError(f"{manifest_path}: {int(duplicated.sum())} duplicated slide ids")

    patients: Dict[str, PatientRecord] = {}
    slides: Dict[str, SlideRecord] = {}
    for pid, group in df.groupby(cols["patient_id"], sort=True):
        splits = set(group[cols["split"]])
        if len(splits) != 1:
            raise ManifestError(f"patient appears in several splits: {sorted(splits)} (leakage)")

        labels = None
        if label_columns:
            raw_rows = group[list(label_columns.values())].drop_duplicates()
            if len(raw_rows) != 1:
                raise ManifestError("slides of one patient carry different labels")
            raw = {name: raw_rows.iloc[0][col] for name, col in label_columns.items()}
            labels = parse_labels(raw) if parse_labels is not None else raw

        record = PatientRecord(patient_id=str(pid), split=splits.pop(), labels=labels)
        for _, row in group.iterrows():
            sid = str(row[cols["slide_id"]])
            uri = str(row[cols["image"]])
            slides[sid] = SlideRecord(slide_id=sid, patient_id=str(pid), image_uri=uri, image_path=uri_to_path(uri))
            record.slide_ids.append(sid)
        patients[str(pid)] = record

    return Cohort(patients=patients, slides=slides, source=str(manifest_path))
