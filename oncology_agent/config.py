"""Path resolution for data, models, and cohort references.

The repo ships no patient DICOM. Point it at a local TCIA NSCLC-Radiomics
download with --data-root or $ONCOLOGY_DATA_ROOT. Expected layout (either
form is accepted):

    <data-root>/data/Lung1.clinical.csv      (or <data-root>/Lung1.clinical.csv)
    <data-root>/output/series_list.csv       (or <data-root>/series_list.csv)
    <data-root>/data/dicom/<SeriesInstanceUID>/*.dcm
                                             (or <data-root>/dicom/...)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _first_existing(*candidates: Path) -> Path | None:
    for c in candidates:
        if c.exists():
            return c
    return None


@dataclass
class Paths:
    """Resolved locations of the local data download and shipped models."""

    data_root: Path
    clinical_csv: Path
    series_list_csv: Path
    dicom_dir: Path
    cox_models_json: Path
    cohort_distributions_json: Path

    @classmethod
    def resolve(cls, data_root: str | Path | None = None) -> Paths:
        """Resolve paths from an explicit root, $ONCOLOGY_DATA_ROOT,
        a sibling nsclc-radiomics workspace, or the repo data/ dir."""
        root = None
        if data_root:
            root = Path(data_root).expanduser()
        elif os.environ.get("ONCOLOGY_DATA_ROOT"):
            root = Path(os.environ["ONCOLOGY_DATA_ROOT"]).expanduser()
        else:
            # Local development layout: sibling nsclc-radiomics workspace,
            # otherwise the repo's own (empty) data/ directory.
            sibling = REPO_ROOT.parent / "nsclc-radiomics"
            root = sibling if sibling.exists() else REPO_ROOT / "data"

        clinical = _first_existing(
            root / "data" / "Lung1.clinical.csv",
            root / "Lung1.clinical.csv",
            REPO_ROOT / "data" / "Lung1.clinical.csv",
        )
        series = _first_existing(
            root / "output" / "series_list.csv",
            root / "series_list.csv",
            root / "data" / "series_list.csv",
        )
        dicom = _first_existing(root / "data" / "dicom", root / "dicom")
        return cls(
            data_root=root,
            clinical_csv=clinical or (root / "data" / "Lung1.clinical.csv"),
            series_list_csv=series or (root / "output" / "series_list.csv"),
            dicom_dir=dicom or (root / "data" / "dicom"),
            cox_models_json=REPO_ROOT / "models" / "cox_models.json",
            cohort_distributions_json=REPO_ROOT / "models" / "cohort_feature_distributions.json",
        )
