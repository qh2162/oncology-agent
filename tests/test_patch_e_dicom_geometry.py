"""DICOM geometry regression tests.

Synthetic DICOM only; no network, no real patient data. Pins down:
identity-orientation rasterization (rotated contour gave 0 mask pixels
instead of 16), contours displaced off their referenced slice plane
(20 mm off-plane was accepted), and unvalidated IOP/IPP/PixelSpacing,
slice spacing, duplicate positions, contour references, and geometric
types. The identity-orientation path must stay bit-identical to the
historical extractor, which the training features were computed with.
Non-identity in-plane orientation still extracts (research/QC) but
the Cox scoring pathway rejects it; a synthetic descending slice
stack with identity IOP (diag(1,1,-1) slice order, no duplicate
positions) is identity and scores like the ascending stack. That
synthetic behavior does not describe the one rejected historical
case: measured extraction coverage of the historical
422-participant research cohort is 421/422 accepted, the single
rejection being a duplicate slice position under the conservative
rule (no special-case exception). Among accepted cases, masks are
voxel-identical to the historical reconstruction (Dice 1.0, voxel
counts exact) and Cox scores agree to four decimal places
(clinical delta 0, combined maximum delta 1.93e-8).
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian
from skimage.draw import polygon as draw_polygon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.config import Paths  # noqa: E402
from oncology_agent.cox import orientation_scoring_rejection  # noqa: E402
from oncology_agent.dicom_features import (  # noqa: E402
    extract_features,
    load_validated_series,
    rasterize_rtstruct_mask,
)
from oncology_agent.tools import OncologyTools  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PID = "LUNG1-001"
CT_UID = "1.2.3.4.100"
RT_UID = "1.2.3.4.200"
FOR_UID = "1.2.3.4.300"
CT_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.2"
IDENTITY_IOP = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
# Increasing column -> +y, increasing row -> -x (90-degree in-plane rotation).
ROTATED_IOP = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0]


def _slice(sop, ipp, iop=IDENTITY_IOP, ps=(1.0, 1.0), rows=8, cols=8, **extra):
    ds = Dataset()
    ds.PatientID = PID
    ds.SeriesInstanceUID = CT_UID
    ds.SOPInstanceUID = sop
    ds.SOPClassUID = CT_SOP_CLASS
    ds.Modality = "CT"
    ds.FrameOfReferenceUID = FOR_UID
    ds.Rows, ds.Columns = rows, cols
    ds.PixelSpacing = list(ps)
    ds.ImagePositionPatient = list(ipp)
    if iop is not None:
        ds.ImageOrientationPatient = list(iop)
    ds.SliceThickness = 3.0
    for key, value in extra.items():
        setattr(ds, key, value)
    return ds


def _contour(sop, pts, geometric_type="CLOSED_PLANAR", n_points=None,
             refs=None, ref_class=CT_SOP_CLASS):
    contour = Dataset()
    if refs is None:
        refs = [sop]
    ref_items = []
    for ref_sop in refs:
        ref = Dataset()
        if ref_class is not None:
            ref.ReferencedSOPClassUID = ref_class
        ref.ReferencedSOPInstanceUID = ref_sop
        ref_items.append(ref)
    contour.ContourImageSequence = Sequence(ref_items)
    if geometric_type is not None:
        contour.ContourGeometricType = geometric_type
    contour.NumberOfContourPoints = len(pts) if n_points is None else n_points
    contour.ContourData = [float(v) for pt in pts for v in pt]
    return contour


def _rt(contours, roi_name="GTV-1", roi_number=1, extra_rois=()):
    ds = Dataset()
    ds.PatientID = PID
    ds.SeriesInstanceUID = RT_UID
    ds.SOPInstanceUID = "1.2.3.4.200.1"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    ds.Modality = "RTSTRUCT"
    ds.FrameOfReferenceUID = FOR_UID
    roi_items, contour_items = [], []
    for number, name, roi_contours in [(roi_number, roi_name, contours),
                                       *extra_rois]:
        roi = Dataset()
        roi.ROINumber = number
        roi.ROIName = name
        roi.ReferencedFrameOfReferenceUID = FOR_UID
        roi.ROIGenerationAlgorithm = "MANUAL"
        roi_items.append(roi)
        rc = Dataset()
        rc.ReferencedROINumber = number
        rc.ContourSequence = Sequence(roi_contours)
        contour_items.append(rc)
    ds.StructureSetROISequence = Sequence(roi_items)
    ds.ROIContourSequence = Sequence(contour_items)
    return ds


def _patient_pt(ipp, iop, row, col, ps=(1.0, 1.0), off_plane_mm=0.0):
    """Patient coordinates of a (row, col) grid point under an IOP."""
    ipp = np.array(ipp, float)
    row_dir = np.array(iop[:3], float)   # direction of increasing column
    col_dir = np.array(iop[3:], float)   # direction of increasing row
    normal = np.cross(row_dir, col_dir)
    pt = ipp + col * ps[1] * row_dir + row * ps[0] * col_dir
    return tuple(pt + off_plane_mm * normal)


def _square(ipp, iop, lo=2, hi=5, ps=(1.0, 1.0), off_plane_mm=0.0):
    return [_patient_pt(ipp, iop, r, c, ps, off_plane_mm)
            for r, c in [(lo, lo), (lo, hi), (hi, hi), (hi, lo)]]


# -- the two reproduced defects -------------------------------------------
def test_rotated_contour_rasterizes_16_pixels_not_zero():
    # 90-degree rotated acquisition: the historical identity mapping
    # col=(x-IPPx)/ps, row=(y-IPPy)/ps put this square at negative
    # columns and produced an empty (0-pixel) mask.
    slices = [_slice("1.2.3.4.100.1", (0.0, 0.0, 0.0), iop=ROTATED_IOP)]
    rt = _rt([_contour("1.2.3.4.100.1",
                        _square((0.0, 0.0, 0.0), ROTATED_IOP))])
    mask, used = rasterize_rtstruct_mask(slices, rt, PID)
    assert used == ["GTV-1"]
    assert mask.sum() == 16
    expected = np.zeros((8, 8, 1), bool)
    expected[2:6, 2:6, 0] = True
    assert np.array_equal(mask, expected)


def test_contour_20mm_off_referenced_plane_rejected():
    slices = [_slice(f"1.2.3.4.100.{z + 1}", (0.0, 0.0, 3.0 * z))
              for z in range(3)]
    pts = _square((0.0, 0.0, 0.0), IDENTITY_IOP, off_plane_mm=20.0)
    rt = _rt([_contour("1.2.3.4.100.1", pts)])
    with pytest.raises(ValueError, match="off the plane"):
        rasterize_rtstruct_mask(slices, rt, PID)


def test_identity_orientation_bit_identical_to_historical_mapping():
    # Historical formula: col=(x-IPPx)/ps[1], row=(y-IPPy)/ps[0].
    ipp, ps = (10.0, 20.0, 6.0), (0.9, 1.1)
    pts = [(12.3, 22.1, 6.0), (16.8, 21.4, 6.0), (17.5, 26.9, 6.0),
           (13.1, 27.6, 6.0), (11.9, 24.8, 6.0)]
    slices = [_slice("1.2.3.4.100.1", ipp, ps=ps, rows=16, cols=16)]
    mask, _ = rasterize_rtstruct_mask(
        slices, _rt([_contour("1.2.3.4.100.1", pts)]), PID)
    row = [(p[1] - ipp[1]) / ps[0] for p in pts]
    col = [(p[0] - ipp[0]) / ps[1] for p in pts]
    rr, cc = draw_polygon(row, col, shape=(16, 16))
    expected = np.zeros((16, 16, 1), bool)
    expected[rr, cc, 0] = True
    assert mask.sum() > 0
    assert np.array_equal(mask, expected)


@pytest.mark.parametrize("iop", [
    [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0],                    # x-flip, normal -z
    [math.sqrt(0.5), math.sqrt(0.5), 0.0,
     -math.sqrt(0.5), math.sqrt(0.5), 0.0],              # 45-degree oblique
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0],                     # sagittal, normal -y
])
def test_nonidentity_orientations_rasterize_on_grid(iop):
    ipp = (100.0, -50.0, 25.0)
    slices = [_slice("1.2.3.4.100.1", ipp, iop=iop)]
    rt = _rt([_contour("1.2.3.4.100.1", _square(ipp, iop))])
    mask, _ = rasterize_rtstruct_mask(slices, rt, PID)
    expected = np.zeros((8, 8, 1), bool)
    expected[2:6, 2:6, 0] = True
    assert np.array_equal(mask, expected)


def test_off_plane_measured_along_normal_not_patient_z():
    iop = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # normal is -y
    ipp = (0.0, 0.0, 0.0)
    slices = [_slice("1.2.3.4.100.1", ipp, iop=iop)]
    pts = _square(ipp, iop, off_plane_mm=20.0)  # displaced in y, z varies in-plane
    with pytest.raises(ValueError, match="off the plane"):
        rasterize_rtstruct_mask(
            slices, _rt([_contour("1.2.3.4.100.1", pts)]), PID)


def test_contour_within_plane_tolerance_accepted_beyond_rejected():
    slices = [_slice(f"1.2.3.4.100.{z + 1}", (0.0, 0.0, 3.0 * z))
              for z in range(3)]
    ok = _rt([_contour("1.2.3.4.100.2",
                        _square((0.0, 0.0, 3.0), IDENTITY_IOP,
                                off_plane_mm=0.5))])
    mask, _ = rasterize_rtstruct_mask(slices, ok, PID)
    assert mask[:, :, 1].sum() == 16
    bad = _rt([_contour("1.2.3.4.100.2",
                         _square((0.0, 0.0, 3.0), IDENTITY_IOP,
                                 off_plane_mm=2.0))])
    with pytest.raises(ValueError, match="off the plane"):
        rasterize_rtstruct_mask(slices, bad, PID)


# -- IOP / IPP / PixelSpacing / grid validation ---------------------------
@pytest.mark.parametrize("slices,match", [
    ([_slice("1.2.3.4.100.1", (0, 0, 0), iop=None)],
     "ImageOrientationPatient"),
    ([_slice("1.2.3.4.100.1", (0, 0, 0), iop=[1, 0, 0, 0, 1])],
     "ImageOrientationPatient"),
    ([_slice("1.2.3.4.100.1", (0, 0, 0), iop=[2, 0, 0, 0, 1, 0])],
     "not orthonormal"),
    ([_slice("1.2.3.4.100.1", (0, 0, 0), iop=[1, 0, 0, 1, 0, 0])],
     "not orthonormal"),
    ([_slice("1.2.3.4.100.1", (0, 0, float("nan")))],
     "ImagePositionPatient"),
    ([_slice("1.2.3.4.100.1", (0, 0, 0), ps=(0.0, 1.0))], "PixelSpacing"),
    ([_slice("1.2.3.4.100.1", (0, 0, 0), ps=(1.0, -1.0))], "PixelSpacing"),
    # Orientation changes between slices of one series.
    ([_slice("1.2.3.4.100.1", (0, 0, 0)),
      _slice("1.2.3.4.100.2", (0, 0, 3), iop=ROTATED_IOP)],
     "ImageOrientationPatient varies"),
    # PixelSpacing / grid size changes between slices.
    ([_slice("1.2.3.4.100.1", (0, 0, 0)),
      _slice("1.2.3.4.100.2", (0, 0, 3), ps=(2.0, 1.0))],
     "PixelSpacing varies"),
    ([_slice("1.2.3.4.100.1", (0, 0, 0)),
      _slice("1.2.3.4.100.2", (0, 0, 3), rows=9)],
     "Rows/Columns vary"),
    # Duplicate slice position (distinct SOPs, same plane).
    ([_slice("1.2.3.4.100.1", (0, 0, 0)),
      _slice("1.2.3.4.100.2", (0, 0, 0))],
     "duplicate slice position"),
    # In-plane origin shift: stacked volume would be misaligned.
    ([_slice("1.2.3.4.100.1", (0, 0, 0)),
      _slice("1.2.3.4.100.2", (1.0, 0, 3))],
     "in-plane origin"),
])
def test_invalid_series_geometry_rejected(slices, match):
    iop = list(getattr(slices[0], "ImageOrientationPatient", IDENTITY_IOP))
    if len(iop) != 6:
        iop = IDENTITY_IOP
    rt = _rt([_contour(str(slices[0].SOPInstanceUID),
                        _square(tuple(slices[0].ImagePositionPatient), iop))])
    with pytest.raises(ValueError, match=match):
        rasterize_rtstruct_mask(slices, rt, PID)


def test_missing_ipp_rejected():
    ds = _slice("1.2.3.4.100.1", (0, 0, 0))
    del ds.ImagePositionPatient
    rt = _rt([_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP))])
    with pytest.raises(ValueError, match="ImagePositionPatient"):
        rasterize_rtstruct_mask([ds], rt, PID)


# -- contour reference / type / data validation ---------------------------
@pytest.mark.parametrize("contour,match", [
    (_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP),
              geometric_type="POINT"), "ContourGeometricType"),
    (_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP),
              geometric_type="OPEN_PLANAR"), "ContourGeometricType"),
    (_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP),
              geometric_type=None), "ContourGeometricType"),
    (_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP),
              refs=["1.2.3.4.100.1", "1.2.3.4.100.1"]),
     "exactly one referenced"),
    (_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP), refs=[]),
     "exactly one referenced"),
    (_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP),
              ref_class="1.2.840.10008.5.1.4.1.1.4"),  # MR Image Storage
     "ReferencedSOPClassUID"),
    (_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP),
              n_points=99), "NumberOfContourPoints"),
    (_contour("1.2.3.4.100.1", [(2, 2, 0), (5, 5, 0)]),
     "at least 3 points"),
    (_contour("1.2.3.4.100.1",
              [(2, 2, 0), (5, 2, float("inf")), (5, 5, 0), (2, 5, 0)]),
     "ContourData"),
])
def test_invalid_contour_rejected(contour, match):
    slices = [_slice("1.2.3.4.100.1", (0.0, 0.0, 0.0))]
    with pytest.raises(ValueError, match=match):
        rasterize_rtstruct_mask(slices, _rt([contour]), PID)


def test_unknown_referenced_roi_number_rejected():
    slices = [_slice("1.2.3.4.100.1", (0.0, 0.0, 0.0))]
    rt = _rt([_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP))])
    rt.ROIContourSequence[0].ReferencedROINumber = 7
    with pytest.raises(ValueError, match="unknown ROINumber"):
        rasterize_rtstruct_mask(slices, rt, PID)


def test_non_gtv_roi_contours_not_validated_or_rasterized():
    # Marker/organ ROIs may hold POINT contours referencing other SOPs;
    # only the selected GTV/tumor ROIs are geometry-validated.
    slices = [_slice("1.2.3.4.100.1", (0.0, 0.0, 0.0))]
    marker = _contour("1.2.3.9.9", [(1, 1, 0)], geometric_type="POINT")
    rt = _rt([_contour("1.2.3.4.100.1", _square((0, 0, 0), IDENTITY_IOP))],
             extra_rois=[(2, "Marker", [marker])])
    mask, used = rasterize_rtstruct_mask(slices, rt, PID)
    assert used == ["GTV-1"] and mask.sum() == 16


def test_selected_roi_without_contours_rejected():
    slices = [_slice("1.2.3.4.100.1", (0.0, 0.0, 0.0))]
    with pytest.raises(ValueError, match="no contours"):
        rasterize_rtstruct_mask(slices, _rt([]), PID)


# -- full path: sorting, spacing, gaps, meta flags ------------------------
def _save(ds, path):
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), write_like_original=False)


def _full_paths(tmp_path, slice_specs, contours):
    """slice_specs: [(ipp, iop)]; contours: [(slice_index, pts)]."""
    dicom_dir = tmp_path / "dicom"
    for i, (ipp, iop) in enumerate(slice_specs):
        ds = _slice(f"1.2.3.4.100.{i + 1}", ipp, iop=iop, rows=32, cols=32)
        ds.InstanceNumber = i + 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = 1
        ds.RescaleIntercept = 0
        ds.PixelData = np.full((32, 32), 40, dtype=np.int16).tobytes()
        _save(ds, dicom_dir / CT_UID / f"ct{i}.dcm")
    rt = _rt([_contour(f"1.2.3.4.100.{i + 1}", pts) for i, pts in contours])
    series = Dataset()
    series.SeriesInstanceUID = CT_UID
    study = Dataset()
    study.RTReferencedSeriesSequence = Sequence([series])
    for_item = Dataset()
    for_item.FrameOfReferenceUID = FOR_UID
    for_item.RTReferencedStudySequence = Sequence([study])
    rt.ReferencedFrameOfReferenceSequence = Sequence([for_item])
    _save(rt, dicom_dir / RT_UID / "rt.dcm")
    series_csv = tmp_path / "series_list.csv"
    with open(series_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["PatientID", "Modality", "SeriesInstanceUID",
                           "ImageCount"])
        writer.writeheader()
        writer.writerow({"PatientID": PID, "Modality": "CT",
                         "SeriesInstanceUID": CT_UID,
                         "ImageCount": str(len(slice_specs))})
        writer.writerow({"PatientID": PID, "Modality": "RTSTRUCT",
                         "SeriesInstanceUID": RT_UID, "ImageCount": "1"})
    return Paths(
        data_root=tmp_path, clinical_csv=tmp_path / "clinical.csv",
        series_list_csv=series_csv, dicom_dir=dicom_dir,
        cox_models_json=REPO / "models" / "cox_models.json",
        cohort_distributions_json=REPO / "models"
        / "cohort_feature_distributions.json")


def _identity_specs(zs):
    return [((0.0, 0.0, float(z)), IDENTITY_IOP) for z in zs]


def test_extract_identity_meta_and_spacing(tmp_path):
    specs = _identity_specs([0, 3, 6])
    contours = [(i, _square(ipp, IDENTITY_IOP, lo=10, hi=20))
                for i, (ipp, _iop) in enumerate(specs)]
    features, meta = extract_features(_full_paths(tmp_path, specs, contours), PID)
    assert len(features) == 46
    geo = meta["geometry"]
    assert geo["inplane_identity_orientation"] is True
    assert geo["image_orientation_patient"] == IDENTITY_IOP
    assert geo["slice_normal"] == [0.0, 0.0, 1.0]
    assert geo["pixel_spacing_mm"] == [1.0, 1.0]
    assert geo["slice_spacing_median_mm"] == 3.0
    assert geo["slice_gap_detected"] is False
    # 11x11 square on 3 slices, 1x1x3 mm voxels: historical definitions.
    assert features["shape_voxel_count"] == 363
    assert features["shape_volume_mm3"] == 363 * 3.0
    assert features["shape_extent_slice_mm"] == 9.0


def test_missing_slice_gap_flagged_not_rejected(tmp_path):
    # Historical cohort has missing-slice series (4 of the 421
    # extraction-accepted cases flagged, 28 gaps in total): flag the
    # gap in meta, keep the median-spacing feature definition.
    specs = _identity_specs([0, 3, 6, 12])
    contours = [(i, _square(ipp, IDENTITY_IOP, lo=10, hi=20))
                for i, (ipp, _iop) in enumerate(specs)]
    features, meta = extract_features(_full_paths(tmp_path, specs, contours), PID)
    geo = meta["geometry"]
    assert geo["slice_gap_detected"] is True
    assert geo["n_slice_gaps"] == 1
    assert geo["slice_spacing_median_mm"] == 3.0
    assert geo["slice_spacing_max_mm"] == 6.0
    assert features["shape_volume_mm3"] == features["shape_voxel_count"] * 3.0


def test_nonidentity_orientation_flagged_in_meta(tmp_path):
    specs = [((0.0, 0.0, 3.0 * z), ROTATED_IOP) for z in range(3)]
    contours = [(i, _square(ipp, ROTATED_IOP, lo=10, hi=20))
                for i, (ipp, _iop) in enumerate(specs)]
    features, meta = extract_features(_full_paths(tmp_path, specs, contours), PID)
    assert meta["geometry"]["inplane_identity_orientation"] is False
    assert features["shape_voxel_count"] == 363


def test_slices_sorted_by_normal_projection_not_patient_z(tmp_path):
    # x-flip: normal is -z, so slice order along the normal is
    # descending patient z. Sorting by IPP[2] alone reverses the volume
    # relative to the orientation basis.
    flip_iop = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    specs = [((31.0, 0.0, 3.0 * z), flip_iop) for z in range(3)]
    contours = [(2, _square(specs[2][0], flip_iop, lo=10, hi=20))]
    paths = _full_paths(tmp_path, specs, contours)
    slices, rt, meta = load_validated_series(paths, PID)
    assert [float(d.ImagePositionPatient[2]) for d in slices] == [6.0, 3.0, 0.0]
    assert meta["geometry"]["slice_normal"] == [0.0, 0.0, -1.0]
    mask, _ = rasterize_rtstruct_mask(slices, rt, PID)
    assert mask[:, :, 0].sum() == 121
    assert mask[:, :, 1:].sum() == 0


# -- Cox scoring orientation gate -----------------------------------------
def _tools(tmp_path, specs, contours):
    paths = _full_paths(tmp_path, specs, contours)
    clinical_csv = tmp_path / "clinical.csv"
    with open(clinical_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["PatientID", "age", "gender",
                           "clinical.T.Stage", "Clinical.N.Stage",
                           "Clinical.M.Stage", "Overall.Stage", "Histology"])
        writer.writeheader()
        writer.writerow({"PatientID": PID, "age": "70", "gender": "male",
                         "clinical.T.Stage": "2", "Clinical.N.Stage": "1",
                         "Clinical.M.Stage": "0", "Overall.Stage": "IIB",
                         "Histology": "adenocarcinoma"})
    paths.clinical_csv = clinical_csv
    tools = OncologyTools(paths, bound_patient_id=PID)
    assert "error" not in tools.load_patient(PID)
    return tools


def _single_slice_tools(tmp_path, iop, ipp=(0.0, 0.0, 0.0)):
    # Square covering rows/cols 2-5: 16 mask pixels under any IOP.
    return _tools(tmp_path, [(ipp, iop)],
                  [(0, _square(ipp, iop, lo=2, hi=5))])



def _scoreable_identity_tools(tmp_path):
    # Integration (E2+F2): the 16-pixel square above yields an all-NaN
    # GLCM block (no slice reaches the extractor's 20-voxel GLCM
    # threshold), which Patch F2 rejects as unevidenced imaging
    # missingness. Identity-scoring equivalence therefore uses a
    # 9x9 square (81 mask pixels, GLCM present, complete input).
    ipp = (0.0, 0.0, 0.0)
    return _tools(tmp_path, [(ipp, IDENTITY_IOP)],
                  [(0, _square(ipp, IDENTITY_IOP, lo=2, hi=10))])

def test_rotated_extraction_16px_but_cox_scoring_rejected(tmp_path):
    tools = _single_slice_tools(tmp_path, ROTATED_IOP)
    extracted = tools.extract_features_from_dicom(PID)
    # Research/QC extraction is preserved, orientation-aware: 16 px.
    assert extracted["dicom"]["mask_voxels"] == 16
    assert extracted["dicom"]["inplane_identity_orientation"] is False
    assert tools.state[PID]["features"]["shape_voxel_count"] == 16
    # Descriptive percentiles remain available for research validation.
    assert "error" not in tools.cohort_percentile(PID)
    result = tools.cox_risk_score(PID)
    assert result["error_code"] == "nonidentity_orientation_scoring_rejected"
    assert "non-identity in-plane" in result["error"]
    assert "no risk score" in result["error"]
    assert result["inplane_identity_orientation"] is False
    assert "cox" not in result and "cox" not in tools.state[PID]
    # No report scaffold from rejected scoring; dispatch keeps the code.
    assert "cox_risk_score first" in tools.generate_report(PID)["error"]
    dispatched = tools.dispatch("cox_risk_score", {"patient_id": PID})
    assert dispatched["error_code"] == \
        "nonidentity_orientation_scoring_rejected"


def test_x_flip_normal_minus_z_rejected_not_slice_order(tmp_path):
    # IOP [-1,0,0, 0,1,0]: slice normal -z via a flipped in-plane
    # axis. This is non-identity, unlike a descending slice stack
    # with identity IOP (next test).
    flip_iop = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    tools = _single_slice_tools(tmp_path, flip_iop, ipp=(31.0, 0.0, 0.0))
    extracted = tools.extract_features_from_dicom(PID)
    assert extracted["dicom"]["mask_voxels"] == 16
    assert extracted["dicom"]["inplane_identity_orientation"] is False
    assert tools.state[PID]["dicom_meta"]["geometry"]["slice_normal"] == \
        [0.0, 0.0, -1.0]
    assert tools.cox_risk_score(PID)["error_code"] == \
        "nonidentity_orientation_scoring_rejected"


def test_identity_scoring_unchanged(tmp_path):
    tools = _scoreable_identity_tools(tmp_path)
    extracted = tools.extract_features_from_dicom(PID)
    assert extracted["dicom"]["mask_voxels"] == 81
    assert extracted["dicom"]["inplane_identity_orientation"] is True
    result = tools.cox_risk_score(PID)
    # Bit-identical to scoring the same clinical/features directly:
    # the gate adds no transformation on the identity path. The
    # envelope additionally carries the Patch F disclosure fields.
    expected = tools.scorer.score(tools.state[PID]["clinical"],
                                  tools.state[PID]["features"])
    assert result == {"patient_id": PID, "cox": expected,
                      "input_quality_disclosure":
                          expected["input_quality"]["disclosure"],
                      "m_stage": expected["input_quality"]["m_stage"],
                      "legacy_stage_codings":
                          expected["input_quality"]
                          ["legacy_stage_codings"],
                      "training_cohort": {"n": 422, "events": 373}}
    assert tools.cox_risk_score(PID) == result


def test_tiny_identity_mask_rejected_by_f2_glcm_policy(tmp_path):
    # Integration (E2+F2): identity orientation passes the E2 gate,
    # but the 16-pixel mask's all-NaN GLCM block is imaging
    # missingness Patch F2 does not score. Extraction/QC still work.
    tools = _single_slice_tools(tmp_path, IDENTITY_IOP)
    extracted = tools.extract_features_from_dicom(PID)
    assert extracted["dicom"]["inplane_identity_orientation"] is True
    with pytest.raises(ValueError, match="glcm imputed 12/12"):
        tools.cox_risk_score(PID)
    assert "cox" not in tools.state[PID]


def test_descending_slice_stack_identity_iop_scores_like_ascending(tmp_path):
    # Synthetic diag(1,1,-1): identity in-plane axes with slice
    # order flipped (descending IPP z stack, distinct positions),
    # not non-identity in-plane orientation. It must extract and
    # score exactly like the ascending stack. (The one rejected
    # historical case is rejected for a duplicate slice position,
    # a separate rule; see module docstring.)
    def build(subdir, zs):
        specs = _identity_specs(zs)
        contours = [(i, _square(ipp, IDENTITY_IOP, lo=10, hi=20))
                    for i, (ipp, _iop) in enumerate(specs)]
        tools = _tools(tmp_path / subdir, specs, contours)
        extracted = tools.extract_features_from_dicom(PID)
        assert extracted["dicom"]["inplane_identity_orientation"] is True
        geo = tools.state[PID]["dicom_meta"]["geometry"]
        assert geo["slice_normal"] == [0.0, 0.0, 1.0]
        return tools

    ascending = build("asc", [0, 3, 6])
    descending = build("desc", [6, 3, 0])
    assert descending.state[PID]["features"] == \
        ascending.state[PID]["features"]
    assert descending.cox_risk_score(PID) == ascending.cox_risk_score(PID)
    assert "cox" in descending.cox_risk_score(PID)


def test_scoring_rejected_when_orientation_provenance_missing(tmp_path):
    tools = _single_slice_tools(tmp_path, IDENTITY_IOP)
    tools.extract_features_from_dicom(PID)
    del tools.state[PID]["dicom_meta"]  # unproven is not identity
    result = tools.cox_risk_score(PID)
    assert result["error_code"] == "orientation_not_established"
    assert result["inplane_identity_orientation"] is None
    assert "cox" not in tools.state[PID]


@pytest.mark.parametrize("meta,code", [
    ({"geometry": {"inplane_identity_orientation": True}}, None),
    ({"geometry": {"inplane_identity_orientation": False}},
     "nonidentity_orientation_scoring_rejected"),
    (None, "orientation_not_established"),
    ({}, "orientation_not_established"),
    ({"geometry": {}}, "orientation_not_established"),
    ({"geometry": {"inplane_identity_orientation": "true"}},
     "orientation_not_established"),
    ({"geometry": {"inplane_identity_orientation": 1}},
     "orientation_not_established"),
])
def test_orientation_scoring_rejection_provenance(meta, code):
    rejection = orientation_scoring_rejection(meta)
    assert (rejection[0] if rejection else None) == code


def test_stale_identity_score_cleared_by_nonidentity_reextraction(tmp_path):
    tools = _scoreable_identity_tools(tmp_path / "identity")
    tools.extract_features_from_dicom(PID)
    assert "cox" in tools.cox_risk_score(PID)
    # Re-extracting non-identity geometry must not leave the stale
    # identity score usable for a report.
    rotated = _single_slice_tools(tmp_path / "rotated", ROTATED_IOP)
    tools.paths = rotated.paths
    tools.extract_features_from_dicom(PID)
    assert "cox" not in tools.state[PID]
    assert "cox_risk_score first" in tools.generate_report(PID)["error"]
    assert tools.cox_risk_score(PID)["error_code"] == \
        "nonidentity_orientation_scoring_rejected"
