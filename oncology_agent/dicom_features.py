"""Single-patient radiomics extraction from CT + RTSTRUCT DICOM.

Custom extraction (PyRadiomics would not build on Python 3.12 in the
development environment): shape (10), first-order intensity (24), and
GLCM texture (12) features from the union of GTV/tumor ROIs rasterized
from RTSTRUCT contours, aligned to CT slices by SOP Instance UID.
Feature definitions match the cohort extraction used for model training,
so live-extracted values are directly comparable to the training table.

Identity contract (Patch B, plan item 20 / F-5 / Q3 identity part):
``series_list.csv`` is a claim, not proof. Exactly one CT and one
RTSTRUCT candidate series must be listed for the bound patient; every
DICOM file read must carry ``PatientID`` equal to the bound id,
``SeriesInstanceUID`` equal to its ``series_list.csv`` row, and the
expected ``Modality``; SOP Instance UIDs must be present and unique;
series UIDs must be well-formed DICOM UIDs resolving inside
``dicom_dir``; RTSTRUCT contours must reference SOPs of the validated
CT series (and its FrameOfReference / referenced series, when present,
must agree). Any mismatch fails closed -- another patient's imaging is
never scored under the bound patient's id. ROI names are sanitized
before they leave this module (they are untrusted free text).
"""
from __future__ import annotations

import csv
import glob
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import Paths

warnings.filterwarnings("ignore")


# DICOM UID: dot-separated numeric components, max 64 chars. Anything
# else in a series_list.csv UID (path separators, "..", whitespace) is
# rejected before it can become a filesystem path.
_UID_RE = re.compile(r"^[0-9]+(\.[0-9]+)*$")
_ROI_NAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9 _\-]+")


def sanitize_roi_name(name: object) -> str:
    """Make an untrusted RTSTRUCT ROI name safe to return to a model.

    Allowlist charset, collapsed whitespace, 64-char cap; a name with
    nothing safe left becomes ``"unnamed-roi"``. The raw name is used
    only for ROI selection inside this module, never returned.
    """
    cleaned = _ROI_NAME_UNSAFE_RE.sub(" ", str(name))
    cleaned = " ".join(cleaned.split())[:64].strip()
    return cleaned or "unnamed-roi"


def _validated_series_dir(dicom_dir: Path, uid: object, patient_id: str) -> Path:
    """Resolve ``dicom_dir/<uid>`` after UID-format + containment checks."""
    uid_str = str(uid) if uid is not None else ""  # exact: no padding tolerance in CSV
    if len(uid_str) > 64 or not _UID_RE.match(uid_str):
        raise ValueError(f"{patient_id}: invalid SeriesInstanceUID in series list")
    base = dicom_dir.resolve()
    resolved = (base / uid_str).resolve()
    if not resolved.is_relative_to(base) or resolved == base:
        raise ValueError(f"{patient_id}: series path escapes DICOM directory")
    return resolved


def _series_rows(series_list_csv: Path, patient_id: str) -> list[dict]:
    with open(series_list_csv, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("PatientID") == patient_id]


def patient_series(paths: Paths, patient_id: str) -> tuple[Path, Path, dict]:
    """Locate the patient's CT directory and RTSTRUCT file.

    Exactly one CT and one RTSTRUCT candidate row must exist for the
    patient: multiple candidates are ambiguous (which series is the
    patient's?) and are rejected rather than resolved by CSV order.
    """
    rows = _series_rows(paths.series_list_csv, patient_id)
    ct = [r for r in rows if r.get("Modality") == "CT"]
    rt = [r for r in rows if r.get("Modality") == "RTSTRUCT"]
    if not ct or not rt:
        raise FileNotFoundError(
            f"{patient_id}: CT or RTSTRUCT series not in {paths.series_list_csv}"
        )
    if len(ct) > 1 or len(rt) > 1:
        raise ValueError(
            f"{patient_id}: multiple candidate series in series list "
            f"({len(ct)} CT, {len(rt)} RTSTRUCT); refusing to pick by row order"
        )
    if str(ct[0].get("SeriesInstanceUID")).strip() == str(
            rt[0].get("SeriesInstanceUID")).strip():
        raise ValueError(f"{patient_id}: CT and RTSTRUCT share a SeriesInstanceUID")
    ct_dir = _validated_series_dir(
        paths.dicom_dir, ct[0].get("SeriesInstanceUID"), patient_id)
    rt_dir = _validated_series_dir(
        paths.dicom_dir, rt[0].get("SeriesInstanceUID"), patient_id)
    rt_files = sorted(glob.glob(str(rt_dir / "*.dcm")))
    if not ct_dir.is_dir() or not rt_files:
        raise FileNotFoundError(
            f"{patient_id}: DICOM not downloaded under {paths.dicom_dir} "
            f"(CT dir exists={ct_dir.is_dir()}, RTSTRUCT files={len(rt_files)})"
        )
    if len(rt_files) > 1:
        raise ValueError(
            f"{patient_id}: {len(rt_files)} RTSTRUCT files in series directory; "
            "refusing to pick by filename order"
        )
    have = len(glob.glob(str(ct_dir / "*.dcm")))
    if have == 0:
        raise FileNotFoundError(f"{patient_id}: no CT DICOM files under {ct_dir}")
    raw_count = ct[0].get("ImageCount")
    if raw_count is None or str(raw_count).strip() == "":
        expect = have
    else:
        try:
            expect = int(float(raw_count))
        except (TypeError, ValueError):
            raise ValueError(
                f"{patient_id}: unparseable ImageCount in series list") from None
        if expect <= 0:
            raise ValueError(f"{patient_id}: non-positive ImageCount in series list")
    meta = {
        "ct_series_uid": str(ct[0]["SeriesInstanceUID"]).strip(),
        "rtstruct_series_uid": str(rt[0]["SeriesInstanceUID"]).strip(),
        "ct_slices_present": have,
        "ct_slices_expected": expect,
    }
    if have != expect:
        raise FileNotFoundError(
            f"{patient_id}: CT slice count mismatch ({have} present, {expect} listed)"
        )
    return ct_dir, Path(rt_files[0]), meta


def _check_dicom_identity(ds, patient_id: str, series_uid: str,
                          modality: str) -> str:
    """Verify one DICOM object's identity; return its SOP Instance UID."""
    dicom_patient = str(getattr(ds, "PatientID", "") or "").strip()
    if dicom_patient != patient_id:
        raise ValueError(
            f"{patient_id}: DICOM PatientID mismatch (file belongs to a "
            "different patient); refusing to use it")
    dicom_series = str(getattr(ds, "SeriesInstanceUID", "") or "").strip()
    if dicom_series != series_uid:
        raise ValueError(
            f"{patient_id}: DICOM SeriesInstanceUID does not match series list")
    if str(getattr(ds, "Modality", "") or "").strip() != modality:
        raise ValueError(f"{patient_id}: DICOM Modality is not {modality}")
    sop_uid = str(getattr(ds, "SOPInstanceUID", "") or "").strip()
    if not sop_uid or len(sop_uid) > 64 or not _UID_RE.match(sop_uid):
        raise ValueError(f"{patient_id}: missing/invalid SOPInstanceUID in DICOM")
    return sop_uid


def _rtstruct_referenced_series_uids(rt) -> list[str]:
    """SeriesInstanceUIDs an RTSTRUCT declares it references, if any."""
    uids = []
    for for_item in getattr(rt, "ReferencedFrameOfReferenceSequence", []) or []:
        for study in getattr(for_item, "RTReferencedStudySequence", []) or []:
            for series in getattr(study, "RTReferencedSeriesSequence", []) or []:
                uid = str(getattr(series, "SeriesInstanceUID", "") or "").strip()
                if uid:
                    uids.append(uid)
    return uids


def load_validated_series(paths: Paths, patient_id: str):
    """Load CT slices + RTSTRUCT after full identity validation.

    Returns (slices sorted by ImagePositionPatient z, rtstruct dataset,
    meta). Shared by feature extraction and segmentation so both paths
    enforce the same identity contract.
    """
    import pydicom

    ct_dir, rt_file, meta = patient_series(paths, patient_id)
    files = sorted(glob.glob(str(ct_dir / "*.dcm")))
    slices = [pydicom.dcmread(f) for f in files]
    sop_uids = [
        _check_dicom_identity(d, patient_id, meta["ct_series_uid"], "CT")
        for d in slices
    ]
    if len(set(sop_uids)) != len(sop_uids):
        raise ValueError(f"{patient_id}: duplicate SOPInstanceUID in CT series")
    frames = {
        str(getattr(d, "FrameOfReferenceUID", "") or "").strip()
        for d in slices
    } - {""}
    if len(frames) > 1:
        raise ValueError(f"{patient_id}: CT slices span multiple FramesOfReference")
    slices.sort(
        key=lambda d: float(d.ImagePositionPatient[2])
        if hasattr(d, "ImagePositionPatient")
        else int(getattr(d, "InstanceNumber", 0))
    )
    rt = pydicom.dcmread(str(rt_file))
    _check_dicom_identity(rt, patient_id, meta["rtstruct_series_uid"], "RTSTRUCT")
    referenced = _rtstruct_referenced_series_uids(rt)
    if referenced and set(referenced) != {meta["ct_series_uid"]}:
        raise ValueError(
            f"{patient_id}: RTSTRUCT references a different CT series than "
            "the validated one")
    rt_frame = str(getattr(rt, "FrameOfReferenceUID", "") or "").strip()
    if rt_frame and frames and rt_frame not in frames:
        raise ValueError(
            f"{patient_id}: RTSTRUCT FrameOfReferenceUID does not match CT")
    return slices, rt, meta


def rasterize_rtstruct_mask(slices, rt, patient_id: str):
    """Union mask of GTV/tumor ROIs, contours bound to validated CT SOPs.

    A contour referencing a SOP outside the validated CT series (or no
    SOP at all) is an identity inconsistency and is rejected, not
    silently dropped. Returns (mask, sanitized used ROI names).
    Geometry (identity orientation assumption) is unchanged from the
    training extractor; see plan item 21 for that separate fix.
    """
    from skimage.draw import polygon as draw_polygon

    sop = {str(d.SOPInstanceUID).strip(): i for i, d in enumerate(slices)}
    names: dict[int, str] = {}
    for x in rt.StructureSetROISequence:
        number = int(x.ROINumber)
        if number in names:
            raise ValueError(f"{patient_id}: duplicate ROINumber in RTSTRUCT")
        names[number] = str(x.ROIName)
    d0 = slices[0]
    mask = np.zeros((int(d0.Rows), int(d0.Columns), len(slices)), bool)
    used: list[str] = []
    for rc in rt.ROIContourSequence:
        name = names.get(int(rc.ReferencedROINumber), "")
        if not any(k in name.lower() for k in ("gtv", "tumor", "tumour")):
            continue
        used.append(sanitize_roi_name(name))
        for contour in getattr(rc, "ContourSequence", []) or []:
            refs = getattr(contour, "ContourImageSequence", None) or []
            uid = str(getattr(refs[0], "ReferencedSOPInstanceUID", "") or "").strip() \
                if refs else ""
            if uid not in sop:
                raise ValueError(
                    f"{patient_id}: RTSTRUCT contour references a SOP outside "
                    "the validated CT series")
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
        safe = sorted(sanitize_roi_name(n) for n in names.values())
        raise ValueError(f"{patient_id}: no GTV/tumor ROI in RTSTRUCT ({safe})")
    return mask, used


def extract_features(paths: Paths, patient_id: str) -> tuple[dict, dict]:
    """Extract the 46 training features for one patient, live from DICOM.

    Returns (features, meta). Features exclude PatientID/roi bookkeeping.
    """
    from scipy import ndimage

    slices, rt, meta = load_validated_series(paths, patient_id)
    mask, used = rasterize_rtstruct_mask(slices, rt, patient_id)
    d0 = slices[0]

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
