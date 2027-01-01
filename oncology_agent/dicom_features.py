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

Geometry contract: ImageOrientationPatient / ImagePositionPatient /
PixelSpacing are required and validated (orthonormal orientation,
constant grid geometry, slices differing only along the slice normal,
no duplicate slice positions). Contours are projected through the
orientation basis, so flipped/oblique acquisitions rasterize onto the
image grid instead of being silently mirrored/rotated; for the
identity orientation of the training cohort the projection reduces
exactly to the historical ``col=(x-IPPx)/ps[1], row=(y-IPPy)/ps[0]``
mapping, so historical features are bit-identical. Slices are ordered
by projection onto the slice normal (identity: ascending IPP z, as
before). Missing-slice gaps are flagged in meta, not rejected (the
cohort contains such series). Selected GTV/tumor contours must be
CLOSED_PLANAR, reference exactly one validated CT SOP, and lie on
that slice's plane. Non-identity in-plane orientation is flagged in
meta (``geometry.inplane_identity_orientation``): extraction remains
valid for research/QC, but the Cox scoring pathway rejects it until
feature compatibility with the identity-orientation training cohort
is established. Identity IOP with a descending slice stack
(diag(1,1,-1) slice order) is in-plane identity. Duplicate slice
positions are rejected conservatively, with no special-case
exception: measured extraction coverage of the historical
422-participant research cohort is 421/422 accepted, and among the
accepted cases masks are voxel-identical to the historical
reconstruction (Dice 1.0, voxel counts exact), Cox scores agree to
four decimal places (clinical delta 0, combined maximum delta
1.93e-8), and 4 cases carry slice-gap flags (28 gaps total).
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
_CT_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.2"
_SOP_CLASS_BY_MODALITY = {
    "CT": _CT_SOP_CLASS_UID,
    "RTSTRUCT": "1.2.840.10008.5.1.4.1.1.481.3",
}
# Geometry tolerances. DICOM DS values carry limited decimal precision,
# so orientation cosines are accepted within 1e-3 of orthonormal; the
# identity orientation in the training cohort is exact. In-plane slice
# origins must agree to 0.1 mm (well under a pixel) or the stacked
# volume would be misaligned. Duplicate slice positions are planes
# within 1e-3 mm of each other. A contour must lie within 1 mm of its
# referenced slice plane, and within half the median slice spacing
# when that is tighter, so it cannot belong to a neighbouring slice.
_ORIENTATION_TOL = 1e-3
_IDENTITY_TOL = 1e-6
_PIXEL_SPACING_TOL_MM = 1e-4
_INPLANE_ORIGIN_TOL_MM = 0.1
_DUPLICATE_POSITION_TOL_MM = 1e-3
_CONTOUR_PLANE_TOL_MM = 1.0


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
    sop_class = str(getattr(ds, "SOPClassUID", "") or "").strip()
    if sop_class and sop_class != _SOP_CLASS_BY_MODALITY[modality]:
        raise ValueError(
            f"{patient_id}: DICOM SOPClassUID is not {modality} storage")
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


def _float_vector(value, length: int, patient_id: str, name: str) -> np.ndarray:
    """A required DICOM numeric vector of exact length, all finite."""
    if isinstance(value, str | bytes):
        raise ValueError(
            f"{patient_id}: DICOM {name} missing or not {length} numbers")
    try:
        items = list(value)
    except TypeError:
        items = []
    if len(items) != length or any(
            isinstance(v, bool | str | bytes) for v in items):
        raise ValueError(
            f"{patient_id}: DICOM {name} missing or not {length} numbers")
    try:
        vec = np.array([float(v) for v in items], dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"{patient_id}: DICOM {name} missing or not {length} numbers"
        ) from None
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{patient_id}: DICOM {name} is not finite")
    return vec


def _positive_int(value, patient_id: str, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) \
            or int(value) <= 0:
        raise ValueError(f"{patient_id}: DICOM {name} missing or not positive")
    return int(value)


def _optional_positive_float(ds, name: str, patient_id: str):
    value = getattr(ds, name, None)
    if value is None:
        return None
    if isinstance(value, bool | str | bytes):
        raise ValueError(f"{patient_id}: DICOM {name} is not a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{patient_id}: DICOM {name} is not a positive number") from None
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{patient_id}: DICOM {name} is not a positive number")
    return number


def _validate_ct_geometry(slices, patient_id: str) -> dict:
    """Validate series geometry; return basis, positions, meta summary.

    Fails closed on anything the stacked-volume feature definitions
    cannot represent: missing/non-orthonormal/varying orientation,
    varying grid size or PixelSpacing, in-plane origin shifts between
    slices, and duplicate slice positions. Slice gaps are flagged in
    the summary, not rejected. Positions are projections of IPP onto
    the slice normal, in input slice order.
    """
    if not slices:
        raise ValueError(f"{patient_id}: no CT slices")
    rows = cols = None
    pixel_spacing = orientation = None
    ipps = []
    thickness = spacing_between = None
    for ds in slices:
        ds_rows = _positive_int(getattr(ds, "Rows", None), patient_id, "Rows")
        ds_cols = _positive_int(
            getattr(ds, "Columns", None), patient_id, "Columns")
        if rows is None:
            rows, cols = ds_rows, ds_cols
        elif (ds_rows, ds_cols) != (rows, cols):
            raise ValueError(f"{patient_id}: Rows/Columns vary across CT slices")
        ds_ps = _float_vector(
            getattr(ds, "PixelSpacing", None), 2, patient_id, "PixelSpacing")
        if np.any(ds_ps <= 0):
            raise ValueError(f"{patient_id}: DICOM PixelSpacing is not positive")
        if pixel_spacing is None:
            pixel_spacing = ds_ps
        elif np.max(np.abs(ds_ps - pixel_spacing)) > _PIXEL_SPACING_TOL_MM:
            raise ValueError(f"{patient_id}: PixelSpacing varies across CT slices")
        ds_iop = _float_vector(
            getattr(ds, "ImageOrientationPatient", None), 6, patient_id,
            "ImageOrientationPatient")
        if orientation is None:
            orientation = ds_iop
        elif np.max(np.abs(ds_iop - orientation)) > _ORIENTATION_TOL:
            raise ValueError(
                f"{patient_id}: ImageOrientationPatient varies across CT slices")
        ipps.append(_float_vector(
            getattr(ds, "ImagePositionPatient", None), 3, patient_id,
            "ImagePositionPatient"))
        ds_thickness = _optional_positive_float(ds, "SliceThickness", patient_id)
        if thickness is None:
            thickness = ds_thickness
        ds_between = _optional_positive_float(
            ds, "SpacingBetweenSlices", patient_id)
        if spacing_between is None:
            spacing_between = ds_between
    row_dir, col_dir = orientation[:3], orientation[3:]
    if abs(np.linalg.norm(row_dir) - 1) > _ORIENTATION_TOL \
            or abs(np.linalg.norm(col_dir) - 1) > _ORIENTATION_TOL \
            or abs(float(row_dir @ col_dir)) > _ORIENTATION_TOL:
        raise ValueError(
            f"{patient_id}: ImageOrientationPatient is not orthonormal")
    normal = np.cross(row_dir, col_dir)
    normal = normal / np.linalg.norm(normal)
    ipps_arr = np.array(ipps)
    # Slices of one stacked volume may differ only along the normal.
    for basis in (row_dir, col_dir):
        origins = ipps_arr @ basis
        if float(origins.max() - origins.min()) > _INPLANE_ORIGIN_TOL_MM:
            raise ValueError(
                f"{patient_id}: CT slice in-plane origin shifts across slices; "
                "stacked volume would be misaligned")
    positions = ipps_arr @ normal
    diffs = np.diff(np.sort(positions))
    if len(diffs) and float(diffs.min()) <= _DUPLICATE_POSITION_TOL_MM:
        raise ValueError(f"{patient_id}: duplicate slice position in CT series")
    if len(diffs):
        median_spacing = float(np.median(diffs))
        spacing_min, spacing_max = float(diffs.min()), float(diffs.max())
        n_gaps = int((diffs > 1.5 * median_spacing).sum())
        plane_tol = min(_CONTOUR_PLANE_TOL_MM, 0.5 * median_spacing)
    else:
        # Single slice: spacing definition falls back to SliceThickness,
        # as the historical extractor did; absence is handled by callers
        # that need a spacing.
        median_spacing = thickness
        spacing_min = spacing_max = None
        n_gaps = 0
        plane_tol = _CONTOUR_PLANE_TOL_MM
    inplane_identity = bool(
        np.max(np.abs(row_dir - [1.0, 0.0, 0.0])) <= _IDENTITY_TOL
        and np.max(np.abs(col_dir - [0.0, 1.0, 0.0])) <= _IDENTITY_TOL)
    summary = {
        "image_orientation_patient": [float(v) for v in orientation],
        "slice_normal": [float(v) for v in normal],
        "inplane_identity_orientation": inplane_identity,
        "pixel_spacing_mm": [float(v) for v in pixel_spacing],
        "rows": rows,
        "columns": cols,
        "slice_spacing_median_mm": median_spacing,
        "slice_spacing_min_mm": spacing_min,
        "slice_spacing_max_mm": spacing_max,
        "slice_gap_detected": bool(n_gaps),
        "n_slice_gaps": n_gaps,
        "slice_thickness_mm": thickness,
        "spacing_between_slices_mm": spacing_between,
    }
    return {
        "rows": rows,
        "columns": cols,
        "pixel_spacing": pixel_spacing,
        "row_dir": row_dir,
        "col_dir": col_dir,
        "normal": normal,
        "ipps": ipps_arr,
        "positions": positions,
        "plane_tolerance_mm": plane_tol,
        "summary": summary,
    }


def load_validated_series(paths: Paths, patient_id: str):
    """Load CT slices + RTSTRUCT after identity + geometry validation.

    Returns (slices sorted by projection of ImagePositionPatient onto
    the slice normal -- ascending IPP z for identity orientation, as
    historically -- rtstruct dataset, meta with a ``geometry``
    summary). Shared by feature extraction and segmentation so both
    paths enforce the same contracts.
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
    geometry = _validate_ct_geometry(slices, patient_id)
    order = np.argsort(geometry["positions"], kind="stable")
    slices = [slices[i] for i in order]
    meta["geometry"] = geometry["summary"]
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
    for for_item in getattr(rt, "ReferencedFrameOfReferenceSequence", []) or []:
        ref_frame = str(
            getattr(for_item, "FrameOfReferenceUID", "") or "").strip()
        if ref_frame and frames and ref_frame not in frames:
            raise ValueError(
                f"{patient_id}: RTSTRUCT referenced FrameOfReferenceUID "
                "does not match CT")
    return slices, rt, meta


def _roi_number(value, patient_id: str, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{patient_id}: RTSTRUCT {name} missing or not an integer")
    return int(value)


def rasterize_rtstruct_mask(slices, rt, patient_id: str):
    """Union mask of GTV/tumor ROIs, contours bound to validated CT SOPs.

    Series geometry is validated here as well as in
    ``load_validated_series`` so direct callers get the same contract;
    the mask is indexed by the slice order passed in. Contours are
    projected through the ImageOrientationPatient basis: increasing
    column follows the first IOP triplet, increasing row the second.
    For identity orientation this is exactly the historical mapping.

    A selected contour that references a SOP outside the validated CT
    series (or no SOP, or several), is not CLOSED_PLANAR, has
    inconsistent point count/data, or does not lie on its referenced
    slice's plane is rejected, not silently dropped or rasterized
    onto the wrong tissue. Non-selected ROIs (markers, organs) are
    not rasterized and their contours are not validated. Returns
    (mask, sanitized used ROI names).
    """
    from skimage.draw import polygon as draw_polygon

    geometry = _validate_ct_geometry(slices, patient_id)
    sop: dict[str, int] = {}
    for i, d in enumerate(slices):
        uid = str(getattr(d, "SOPInstanceUID", "") or "").strip()
        if not uid or uid in sop:
            raise ValueError(
                f"{patient_id}: missing/duplicate SOPInstanceUID in CT series")
        sop[uid] = i
    ct_frames = {
        str(getattr(d, "FrameOfReferenceUID", "") or "").strip()
        for d in slices
    } - {""}
    roi_sequence = getattr(rt, "StructureSetROISequence", None) or []
    if not roi_sequence:
        raise ValueError(f"{patient_id}: RTSTRUCT has no StructureSetROISequence")
    names: dict[int, str] = {}
    roi_frames: dict[int, str] = {}
    for x in roi_sequence:
        number = _roi_number(
            getattr(x, "ROINumber", None), patient_id, "ROINumber")
        if number in names:
            raise ValueError(f"{patient_id}: duplicate ROINumber in RTSTRUCT")
        roi_name = getattr(x, "ROIName", None)
        if roi_name is None or str(roi_name) == "":
            raise ValueError(f"{patient_id}: RTSTRUCT ROI without ROIName")
        names[number] = str(roi_name)
        roi_frames[number] = str(
            getattr(x, "ReferencedFrameOfReferenceUID", "") or "").strip()
    contour_sequence = getattr(rt, "ROIContourSequence", None) or []
    if not contour_sequence:
        raise ValueError(f"{patient_id}: RTSTRUCT has no ROIContourSequence")
    rows, cols = geometry["rows"], geometry["columns"]
    ps = geometry["pixel_spacing"]  # row, col mm
    mask = np.zeros((rows, cols, len(slices)), bool)
    used: list[str] = []
    n_contours = 0
    for rc in contour_sequence:
        number = _roi_number(
            getattr(rc, "ReferencedROINumber", None), patient_id,
            "ReferencedROINumber")
        if number not in names:
            raise ValueError(
                f"{patient_id}: RTSTRUCT contour sequence references "
                "unknown ROINumber")
        name = names[number]
        if not any(k in name.lower() for k in ("gtv", "tumor", "tumour")):
            continue
        if roi_frames[number] and ct_frames \
                and roi_frames[number] not in ct_frames:
            raise ValueError(
                f"{patient_id}: RTSTRUCT ROI FrameOfReferenceUID does "
                "not match CT")
        used.append(sanitize_roi_name(name))
        for contour in getattr(rc, "ContourSequence", None) or []:
            n_contours += 1
            geometric_type = str(
                getattr(contour, "ContourGeometricType", "") or ""
            ).strip().upper()
            if geometric_type != "CLOSED_PLANAR":
                raise ValueError(
                    f"{patient_id}: RTSTRUCT ContourGeometricType is not "
                    "CLOSED_PLANAR; unsupported contour geometry")
            refs = getattr(contour, "ContourImageSequence", None) or []
            if len(refs) != 1:
                raise ValueError(
                    f"{patient_id}: RTSTRUCT contour must have exactly one "
                    "referenced CT SOP")
            ref_class = str(
                getattr(refs[0], "ReferencedSOPClassUID", "") or "").strip()
            if ref_class and ref_class != _CT_SOP_CLASS_UID:
                raise ValueError(
                    f"{patient_id}: RTSTRUCT contour ReferencedSOPClassUID "
                    "is not CT Image Storage")
            uid = str(
                getattr(refs[0], "ReferencedSOPInstanceUID", "") or "").strip()
            if uid not in sop:
                raise ValueError(
                    f"{patient_id}: RTSTRUCT contour references a SOP outside "
                    "the validated CT series")
            z = sop[uid]
            raw = getattr(contour, "ContourData", None)
            if isinstance(raw, str | bytes):
                raise ValueError(
                    f"{patient_id}: RTSTRUCT ContourData is not xyz triples")
            try:
                values = list(raw) if raw is not None else []
            except TypeError:
                values = []
            if len(values) % 3 or any(
                    isinstance(v, bool | str | bytes) for v in values):
                raise ValueError(
                    f"{patient_id}: RTSTRUCT ContourData is not xyz triples")
            try:
                pts = np.array([float(v) for v in values], dtype=float)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{patient_id}: RTSTRUCT ContourData is not numeric"
                ) from None
            if not np.all(np.isfinite(pts)):
                raise ValueError(
                    f"{patient_id}: RTSTRUCT ContourData is not finite")
            pts = pts.reshape(-1, 3)
            if len(pts) < 3:
                raise ValueError(
                    f"{patient_id}: RTSTRUCT contour does not have "
                    "at least 3 points")
            n_points = _roi_number(
                getattr(contour, "NumberOfContourPoints", None), patient_id,
                "NumberOfContourPoints")
            if n_points != len(pts):
                raise ValueError(
                    f"{patient_id}: RTSTRUCT NumberOfContourPoints does "
                    "not match ContourData")
            rel = pts - geometry["ipps"][z]
            off_plane = np.abs(rel @ geometry["normal"])
            if float(off_plane.max()) > geometry["plane_tolerance_mm"]:
                raise ValueError(
                    f"{patient_id}: RTSTRUCT contour lies "
                    f"{float(off_plane.max()):.2f} mm off the plane of its "
                    "referenced CT slice")
            col = (rel @ geometry["row_dir"]) / ps[1]
            row = (rel @ geometry["col_dir"]) / ps[0]
            rr, cc = draw_polygon(row, col, shape=(rows, cols))
            mask[rr, cc, z] = True
    if not used:
        safe = sorted(sanitize_roi_name(n) for n in names.values())
        raise ValueError(f"{patient_id}: no GTV/tumor ROI in RTSTRUCT ({safe})")
    if n_contours == 0:
        raise ValueError(
            f"{patient_id}: GTV/tumor ROI in RTSTRUCT has no contours")
    if not mask.any():
        raise ValueError(f"{patient_id}: empty tumor mask after rasterization")
    return mask, used


def extract_features(paths: Paths, patient_id: str) -> tuple[dict, dict]:
    """Extract the 46 training features for one patient, live from DICOM.

    Returns (features, meta). Features exclude PatientID/roi bookkeeping.
    """
    from scipy import ndimage

    slices, rt, meta = load_validated_series(paths, patient_id)
    mask, used = rasterize_rtstruct_mask(slices, rt, patient_id)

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

    # Validated geometry: PixelSpacing (row, col mm) and the historical
    # slice-spacing definition -- median IPP difference, now along the
    # slice normal (identical values for identity orientation, where
    # the normal is +z; gaps flagged in meta, median unchanged).
    ps = meta["geometry"]["pixel_spacing_mm"]
    dz = meta["geometry"]["slice_spacing_median_mm"]
    if dz is None:
        raise ValueError(
            f"{patient_id}: single CT slice without SliceThickness; "
            "slice spacing undefined")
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
