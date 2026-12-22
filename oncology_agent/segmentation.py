"""Classical (non-learned) tumor segmentation baseline.

Method (semi-automatic, seeded geodesic region growing)
-------------------------------------------------------
This is NOT a fully automatic segmenter and NOT a learned model. It uses
exactly one piece of prior information: a single seed point inside the
tumor (in intended use, a clinician click on solid tumor; in this
repository's evaluation, the solid-tissue RTSTRUCT mask voxel closest to
the mask centroid, used as a surrogate click). No bounding box, no tumor
volume, and no other RTSTRUCT information is used by the algorithm
itself. The RTSTRUCT mask is used afterwards only to score Dice in
evaluation / QC.

Why not plain HU thresholding + connected components? It was tried first
and fails catastrophically on this cohort: soft-tissue candidate voxels
(HU roughly -200..300) form one giant connected component containing
tumor, chest wall, mediastinum, heart, and vessels, so the seeded
component is essentially all soft tissue in the search region
(predicted volumes >1000 cm3, Dice <0.2). HU alone does not separate
tumor from other soft tissue; a spatial constraint is essential.

Pipeline (classical image processing on the CT volume in HU, computed on
a crop around the seed, downsampled 2x in-plane for CPU feasibility):

1. Cost image: traversal cost 1 per mm in soft-tissue HU (-150..150),
   rising linearly outside that range (air at -800 HU costs ~7.5/mm,
   bone similar). Crossing into lung air or bone is expensive; moving
   within soft tissue is cheap.
2. Geodesic distance from the seed through the cost image
   (``skimage.graph.MCP_Geometric``, Dijkstra-like fast marching).
3. Stopping radius T: for candidate radii T = 8..84 mm, compute the
   mean HU gradient magnitude in the geodesic shell at distance T. The
   tumor/lung boundary is a strong-gradient shell. T is chosen to
   maximize ``shell_gradient(T) * T * exp(-T / 35 mm)``; the second
   factor is a gamma-shaped radius prior (mode 35 mm: cohort median
   tumor volume ~60 cm3 is a ~24 mm equivalent sphere, and geodesic
   distance from an off-centre seed through heterogeneous tumor runs
   larger than the equivalent radius). The prior suppresses two
   failure modes of the raw gradient profile: spurious early peaks
   from seed-region heterogeneity (airway/cavity edges near the seed)
   and runaway to a distant pleural/mediastinal interface in central
   tumors, where the gradient keeps rising past the true boundary.
4. Prediction: soft-tissue voxels (HU -350..400) within geodesic
   distance T, seeded connected component, 2 mm closing, and filling of
   small enclosed holes only (<=25% of component volume; uncapped hole
   filling would fill the whole lung cavity when leaked soft tissue
   forms a shell around it). Necrotic/cavitary interior enclosed by the
   tumor rim is filled by this step.
5. Upsample (nearest neighbour) to full resolution.

The crop margin (130 mm in-plane, 100 mm through-plane from the seed) is
an anatomical sanity cap on single-lesion extent and what makes this
CPU-feasible (~2-4 s/patient on a small CPU-only machine).

Known failure modes (measured in ``results/segmentation_evaluation.md``):
broad contact with chest wall / mediastinum / heart leaks (same HU, no
classical cue separates them; the radius prior only bounds the leak);
multifocal disease (GTV-1+gtv-2+...) is missed beyond the seeded lesion;
ground-glass / very low-density tumor is under-segmented; adjacent
atelectasis/consolidation is included; very small tumors are sensitive
to the exact stopping radius. A production system would replace this
with a learned model (nnU-Net / MedSAM fine-tuned on in-domain GTV
contours, GPU inference, prospective validation); see README.
"""
from __future__ import annotations

import glob
from typing import TYPE_CHECKING

import numpy as np

from .dicom_features import patient_series

if TYPE_CHECKING:
    from .config import Paths


def load_ct_and_rtstruct_mask(
    paths: Paths, patient_id: str
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], dict]:
    """Load CT volume (HU, shape row x col x slice), RTSTRUCT GTV mask,
    voxel spacing (row_mm, col_mm, slice_mm), and metadata.

    Mirrors the loading in dicom_features.extract_features so masks are
    directly comparable with the training features.
    """
    import pydicom
    from skimage.draw import polygon as draw_polygon

    ct_dir, rt_file, meta = patient_series(paths, patient_id)
    files = sorted(glob.glob(str(ct_dir / "*.dcm")))
    slices = [pydicom.dcmread(f) for f in files]
    slices.sort(
        key=lambda d: float(d.ImagePositionPatient[2])
        if hasattr(d, "ImagePositionPatient")
        else int(getattr(d, "InstanceNumber", 0))
    )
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
        raise ValueError(f"{patient_id}: no GTV/tumor ROI in RTSTRUCT")
    vol = np.stack(
        [
            d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
            + float(getattr(d, "RescaleIntercept", 0))
            for d in slices
        ],
        axis=-1,
    )
    ps = [float(x) for x in d0.PixelSpacing]
    if len(slices) > 1 and hasattr(slices[0], "ImagePositionPatient"):
        zs = sorted(float(d.ImagePositionPatient[2]) for d in slices)
        dz = float(np.median(np.diff(zs))) if len(zs) > 1 else float(
            getattr(d0, "SliceThickness", 1))
    else:
        dz = float(getattr(d0, "SliceThickness", 1))
    spacing = (ps[0], ps[1], abs(dz))
    meta.update({"roi_names": sorted(used), "mask_voxels": int(mask.sum())})
    return vol, mask, spacing, meta


def seed_from_mask(vol_hu: np.ndarray, mask: np.ndarray) -> tuple[int, int, int]:
    """Single seed point: solid-tissue mask voxel closest to the mask
    centroid. Simulates one clinician click on solid tumor (the raw
    centroid can land in a cavity/airway). This is the only
    RTSTRUCT-derived input to the segmenter."""
    coords = np.argwhere(mask)
    if len(coords) == 0:
        raise ValueError("empty reference mask")
    centroid = coords.mean(axis=0)
    hu = vol_hu[mask]
    solid = (hu >= -100) & (hu <= 200)
    cand = coords[solid] if int(solid.sum()) > 20 else coords
    idx = int(np.argmin(((cand - centroid) ** 2).sum(axis=1)))
    return tuple(int(x) for x in cand[idx])


def _fill_small_holes(mask: np.ndarray, max_hole_voxels: int) -> np.ndarray:
    """Fill enclosed background components up to a size cap only.

    Uncapped 3D hole filling is dangerous here: leaked soft tissue can
    form a shell around the lung, and filling would then fill the whole
    lung cavity. Necrotic/cavitary tumor interior is comparatively
    small, so cap each filled hole.
    """
    from scipy import ndimage

    lab, n = ndimage.label(~mask)
    if n == 0:
        return mask
    border = set(np.unique(np.concatenate([
        lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(),
        lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel(),
    ]))) - {0}
    sizes = ndimage.sum_labels(~mask, lab, index=np.arange(1, n + 1))
    fill = [i + 1 for i in range(n)
            if (i + 1) not in border and sizes[i] <= max_hole_voxels]
    if not fill:
        return mask
    return mask | np.isin(lab, fill)


def _component_at_or_nearest(mask: np.ndarray, seed) -> np.ndarray:
    """Connected component of mask containing seed, else the component
    whose voxel is nearest to the seed."""
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask)
    at = lab[seed]
    if at > 0:
        return lab == at
    _, inds = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    nearest = tuple(int(inds[i][seed]) for i in range(3))
    return lab == lab[nearest]


def segment_tumor_classical(
    vol_hu: np.ndarray,
    spacing: tuple[float, float, float],
    seed: tuple[int, int, int],
    hu_soft: tuple[float, float] = (-350.0, 400.0),
    radius_prior_tau_mm: float = 35.0,
    crop_margin_mm: tuple[float, float, float] = (130.0, 130.0, 100.0),
    downsample_xy: int = 2,
) -> tuple[np.ndarray, dict]:
    """Seeded geodesic segmentation. vol_hu axes: (row, col, slice);
    spacing in mm per axis; seed is a (row, col, slice) voxel inside the
    tumor. Returns (boolean mask same shape as vol_hu, info dict)."""
    from scipy import ndimage
    from skimage.graph import MCP_Geometric

    lo, hi = [], []
    for ax in range(3):
        m = int(round(crop_margin_mm[ax] / spacing[ax]))
        lo.append(max(0, seed[ax] - m))
        hi.append(min(vol_hu.shape[ax], seed[ax] + m + 1))
    crop = vol_hu[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    ds = max(1, int(downsample_xy))
    vol = ndimage.gaussian_filter(
        crop[::ds, ::ds, :].astype(np.float32), sigma=(0.7, 0.7, 0.5))
    spd = (spacing[0] * ds, spacing[1] * ds, spacing[2])
    seed_ds = tuple((seed[ax] - lo[ax]) // (ds if ax < 2 else 1)
                    for ax in range(3))

    # 1-2. Cost image and geodesic distance from the seed.
    cost = np.ones_like(vol)
    below = vol < -150
    cost[below] = 1.0 + np.minimum(7.0, (-150.0 - vol[below]) / 100.0)
    above = vol > 150
    cost[above] = 1.0 + np.minimum(7.0, (vol[above] - 150.0) / 100.0)
    cum, _ = MCP_Geometric(cost, sampling=spd).find_costs(starts=[seed_ds])

    # 3. Stopping radius from the shell-gradient profile.
    grad = np.sqrt(sum(
        (np.gradient(vol, axis=i) / spd[i]) ** 2 for i in range(3)))
    radii = np.arange(8.0, 85.0, 2.0)
    shell_grad = []
    for t in radii:
        shell = (cum > t - 2.0) & (cum <= t + 2.0)
        shell_grad.append(float(grad[shell].mean()) if shell.any() else 0.0)
    shell_grad = np.array(shell_grad)
    if len(shell_grad) >= 3:  # light smoothing of the profile
        shell_grad = np.convolve(
            np.pad(shell_grad, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    score = shell_grad * radii * np.exp(-radii / radius_prior_tau_mm)
    t_best = float(radii[int(np.argmax(score))])

    # 4. Soft tissue within geodesic distance T, seeded component,
    #    closing, small-hole filling.
    pred = (cum <= t_best) & (vol >= hu_soft[0]) & (vol <= hu_soft[1])
    pred = _component_at_or_nearest(pred, seed_ds)
    radii_vox = [max(1, int(round(2.0 / s))) for s in spd]
    grid = np.ogrid[tuple(slice(-r, r + 1) for r in radii_vox)]
    ball = sum((g * s) ** 2 for g, s in zip(grid, spd)) <= 4.0
    closed = ndimage.binary_closing(pred, structure=ball)
    final = _component_at_or_nearest(closed, seed_ds) | pred
    final = _fill_small_holes(final, max(100, int(0.25 * pred.sum())))

    # 5. Upsample (nearest) into a full-size mask.
    up = np.repeat(np.repeat(final, ds, axis=0), ds, axis=1)
    up = up[: crop.shape[0], : crop.shape[1], :]
    out = np.zeros(vol_hu.shape, bool)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = up
    info = {
        "method": "seeded_geodesic_region_growing_classical",
        "semi_automatic": True,
        "prior_information": "single seed point inside tumor",
        "stopping_radius_mm": t_best,
        "seed_voxel_row_col_slice": [int(x) for x in seed],
    }
    return out, info


def dice_score(pred: np.ndarray, ref: np.ndarray) -> float:
    """Dice coefficient of two boolean masks (1.0 if both empty)."""
    pred = pred.astype(bool)
    ref = ref.astype(bool)
    denom = int(pred.sum()) + int(ref.sum())
    if denom == 0:
        return 1.0
    return 2.0 * int((pred & ref).sum()) / denom


def mask_volume_cm3(mask: np.ndarray, spacing: tuple[float, ...]) -> float:
    """Mask volume in cm3 given voxel spacing in mm per axis."""
    return float(mask.sum()) * float(np.prod(spacing)) / 1000.0
