"""Single-patient radiomics extraction from CT + RTSTRUCT DICOM.

Custom extraction (PyRadiomics would not build on Python 3.12 in the
development environment): shape (10), first-order intensity (24), and
GLCM texture (12) features from the union of GTV/tumor ROIs rasterized
from RTSTRUCT contours, aligned to CT slices by SOP Instance UID.
Feature definitions match the cohort extraction used for model training,
so live-extracted values are directly comparable to the training table.
"""
from __future__ import annotations

import csv
import glob
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import Paths

warnings.filterwarnings("ignore")


def _series_rows(series_list_csv: Path, patient_id: str) -> list[dict]:
    with open(series_list_csv, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("PatientID") == patient_id]


def patient_series(paths: Paths, patient_id: str) -> tuple[Path, Path, dict]:
    """Locate the patient's CT directory and RTSTRUCT file."""
    rows = _series_rows(paths.series_list_csv, patient_id)
    ct = [r for r in rows if r.get("Modality") == "CT"]
    rt = [r for r in rows if r.get("Modality") == "RTSTRUCT"]
    if not ct or not rt:
        raise FileNotFoundError(
            f"{patient_id}: CT or RTSTRUCT series not in {paths.series_list_csv}"
        )
    ct_dir = paths.dicom_dir / ct[0]["SeriesInstanceUID"]
    rt_files = sorted(glob.glob(str(paths.dicom_dir / rt[0]["SeriesInstanceUID"] / "*.dcm")))
    if not ct_dir.is_dir() or not rt_files:
        raise FileNotFoundError(
            f"{patient_id}: DICOM not downloaded under {paths.dicom_dir} "
            f"(CT dir exists={ct_dir.is_dir()}, RTSTRUCT files={len(rt_files)})"
        )
    have = len(glob.glob(str(ct_dir / "*.dcm")))
    try:
        expect = int(float(ct[0].get("ImageCount") or have))
    except ValueError:
        expect = have
    meta = {
        "ct_series_uid": ct[0]["SeriesInstanceUID"],
        "rtstruct_series_uid": rt[0]["SeriesInstanceUID"],
        "ct_slices_present": have,
        "ct_slices_expected": expect,
    }
    if have < expect:
        raise FileNotFoundError(
            f"{patient_id}: CT incomplete ({have}/{expect} slices)"
        )
    return ct_dir, Path(rt_files[0]), meta


def extract_features(paths: Paths, patient_id: str) -> tuple[dict, dict]:
    """Extract the 46 training features for one patient, live from DICOM.

    Returns (features, meta). Features exclude PatientID/roi bookkeeping.
    """
    import pydicom
    from scipy import ndimage
    from skimage.draw import polygon as draw_polygon

    ct_dir, rt_file, meta = patient_series(paths, patient_id)
    files = sorted(glob.glob(str(ct_dir / "*.dcm")))
    slices = [pydicom.dcmread(f) for f in files]
    slices.sort(
        key=lambda d: float(d.ImagePositionPatient[2])
        if hasattr(d, "ImagePositionPatient")
        else int(getattr(d, "InstanceNumber", 0))
    )

    # Rasterize union of all GTV/tumor ROIs; tolerant of contours that
    # reference missing slices.
    sop = {str(d.SOPInstanceUID): i for i, d in enumerate(slices)}
    rt = pydicom.dcmread(str(rt_file))
    names = {int(x.ROINumber): str(x.ROIName) for x in rt.StructureSetROISequence}
    d0 = slices[0]
    mask = np.zeros((int(d0.Rows), int(d0.Columns), len(slices)), bool)
    used: list[str] = []
    for rc in rt.ROIContourSequence:
        name = names.get(int(rc.ReferencedROINumber), "")
        if not any(k in name.lower() for k in ("gtv", "tumor", "tumour")):
            continue
        used.append(name)
        for contour in getattr(rc, "ContourSequence", []):
            try:
                uid = str(contour.ContourImageSequence[0].ReferencedSOPInstanceUID)
            except Exception:
                continue
            if uid not in sop:
                continue
            z = sop[uid]
            d = slices[z]
            ipp = np.array(d.ImagePositionPatient, float)
            ps = np.array(d.PixelSpacing, float)
            pts = np.array(contour.ContourData, float).reshape(-1, 3)
            col = (pts[:, 0] - ipp[0]) / ps[1]
            row = (pts[:, 1] - ipp[1]) / ps[0]
            rr, cc = draw_polygon(row, col, shape=(int(d0.Rows), int(d0.Columns)))
            mask[rr, cc, z] = True
    if not used:
        raise ValueError(f"{patient_id}: no GTV/tumor ROI in RTSTRUCT ({list(names.values())})")

    vol = np.stack(
        [
            d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
            + float(getattr(d, "RescaleIntercept", 0))
            for d in slices
        ],
        axis=-1,
    )
    if vol.shape != mask.shape:
        raise ValueError(f"{patient_id}: volume {vol.shape} vs mask {mask.shape} mismatch")

    ps = [float(x) for x in d0.PixelSpacing]  # row, col mm
    if len(slices) > 1 and hasattr(slices[0], "ImagePositionPatient"):
        zs = sorted(float(d.ImagePositionPatient[2]) for d in slices)
        dz = (float(np.median(np.diff(zs))) if len(zs) > 1
              else float(getattr(d0, "SliceThickness", 1)))
    else:
        dz = float(getattr(d0, "SliceThickness", 1))
    vox_vol = ps[0] * ps[1] * abs(dz)  # mm^3
    vals = vol[mask]
    if vals.size == 0:
        raise ValueError(f"{patient_id}: empty tumor mask")

    f: dict[str, float] = {}
    coords = np.argwhere(mask)
    extents = coords.max(axis=0) - coords.min(axis=0) + 1
    f["shape_voxel_count"] = int(vals.size)
    f["shape_volume_mm3"] = float(vals.size * vox_vol)
    f["shape_volume_cm3"] = float(vals.size * vox_vol / 1000)
    f["shape_extent_row_mm"] = float(extents[0] * ps[0])
    f["shape_extent_col_mm"] = float(extents[1] * ps[1])
    f["shape_extent_slice_mm"] = float(extents[2] * abs(dz))
    f["shape_max_diameter_mm"] = float(
        max(f["shape_extent_row_mm"], f["shape_extent_col_mm"], f["shape_extent_slice_mm"])
    )
    eroded = ndimage.binary_erosion(mask)
    surf_vox = int((mask & ~eroded).sum())
    f["shape_surface_voxels"] = surf_vox
    f["shape_sphericity_proxy"] = float((36 * np.pi * (vals.size**2)) ** (1 / 3) / max(surf_vox, 1))

    pcts = [0, 5, 10, 25, 50, 75, 90, 95, 100]
    pv = np.percentile(vals, pcts)
    for p, v in zip(pcts, pv):
        f[f"fo_p{p}"] = float(v)
    mean, std = float(vals.mean()), float(vals.std())
    f["fo_mean"] = mean
    f["fo_std"] = std
    f["fo_var"] = float(vals.var())
    f["fo_iqr"] = float(pv[5] - pv[3])
    f["fo_range"] = float(pv[-1] - pv[0])
    f["fo_skewness"] = float(((vals - mean) ** 3).mean() / (std**3 + 1e-9))
    f["fo_kurtosis"] = float(((vals - mean) ** 4).mean() / (std**4 + 1e-9))
    f["fo_energy"] = float((vals.astype(np.float64) ** 2).sum())
    f["fo_rms"] = float(np.sqrt((vals.astype(np.float64) ** 2).mean()))
    hist, _ = np.histogram(vals, bins=64)
    p = hist / hist.sum()
    p = p[p > 0]
    f["fo_entropy"] = float(-(p * np.log2(p)).sum())
    f["fo_uniformity"] = float((p**2).sum())
    for lo, hi, name in [
        (-1000, -100, "airlike"), (-100, 0, "fatlike"), (0, 50, "soft"),
        (50, 150, "enhanced"), (150, 10000, "dense"),
    ]:
        f[f"fo_frac_{name}"] = float(((vals >= lo) & (vals < hi)).mean())

    from skimage.feature import graycomatrix, graycoprops

    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    acc: dict[str, list[float]] = {k: [] for k in props}
    for z in range(mask.shape[2]):
        m = mask[:, :, z]
        if m.sum() < 20:
            continue
        img = np.clip(vol[:, :, z], -200, 300)
        q = ((img + 200) / 500 * 31).astype(np.uint8)
        r = np.where(m.any(axis=1))[0]
        c = np.where(m.any(axis=0))[0]
        sub = q[r.min():r.max() + 1, c.min():c.max() + 1].copy()
        subm = m[r.min():r.max() + 1, c.min():c.max() + 1]
        if subm.sum() > 0:
            sub[~subm] = int(np.median(sub[subm]))
        glcm = graycomatrix(
            sub, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=32, symmetric=True, normed=True,
        )
        for k in props:
            acc[k].append(float(graycoprops(glcm, k).mean()))
    for k in props:
        f[f"glcm_{k}_mean"] = float(np.mean(acc[k])) if acc[k] else float("nan")
        f[f"glcm_{k}_std"] = float(np.std(acc[k])) if acc[k] else float("nan")

    meta.update({
        "roi_names": sorted(used),
        "mask_voxels": int(vals.size),
        "median_hu_in_mask": float(np.median(vals)),
        "n_features": len(f),
    })
    return f, meta
