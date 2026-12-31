"""Classical whole-tumor segmentation baseline for brain MRI (BraTS/MSD).

Adaptation of the seeded region-growing idea used for NSCLC CT
(``segmentation.py``) to a fully automatic MRI setting:

* Signal: peritumoral edema and most glioma tissue are hyperintense on
  FLAIR relative to normal white matter, and CSF is suppressed, so a
  robustly normalized FLAIR volume is the single input channel.
* Seed (automatic, no label information): candidate voxels are those
  with smoothed FLAIR robust z-score > 1.5 inside the brain mask
  (non-zero voxels; the MSD/BraTS volumes are skull-stripped).
  Connected candidate components of at least 50 voxels are scored by
  ``size * mean(z - 1.5)``; the seed is the voxel in the winning
  component maximizing ``min(z, 6) * sqrt(distance to component edge)``
  (bright and interior; the cap stops a small very-bright artifact
  from winning the seed location).
* Growing: the seeded connected component of voxels with smoothed
  z > 1.35, plus capped hole filling (necrotic core enclosed by
  edema). The two thresholds were selected on a 10-case development
  split and then frozen for the 30-case evaluation split
  (``scripts/evaluate_brats_segmentation.py``).

What did not transfer: the CT baseline's geodesic stopping radius
(shell-gradient maximum with a radius prior) was tried first on the
development split and under-segmented badly (median Dice 0.405,
precision high / recall low) because FLAIR hyperintensity extends
gradually through edema without a step edge at a consistent geodesic
distance, while a fixed robust-z threshold separates edema from
normal white matter far better. The seeded-region-growing structure
is retained; the stopping rule is modality-specific.

This is a classical feasibility baseline, not a learned model and not
a clinical contour. Published nnU-Net whole-tumor Dice on BraTS/MSD is
around 0.90 (literature context). Expected failure modes: low-contrast
tumors whose FLAIR signal barely exceeds white matter, bias-field /
intensity-scale outliers that make half the brain "hyperintense", and
FLAIR-bright non-tumor structures (cortex, periventricular change)
connected to the tumor component.
"""
from __future__ import annotations

import numpy as np

from .segmentation import _component_at_or_nearest, _fill_small_holes

SEED_Z = 1.5
GROW_Z = 1.35


def robust_zscore(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Median/MAD z-score of ``volume`` using voxels inside ``mask``."""
    vals = volume[mask].astype(np.float64)
    if vals.size == 0:
        raise ValueError("empty mask for robust z-score")
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad if mad > 0 else float(vals.std() or 1.0)
    return ((volume.astype(np.float64) - med) / scale).astype(np.float32)


def find_seed(z_smooth: np.ndarray, brain: np.ndarray,
              z_threshold: float = SEED_Z,
              min_component_voxels: int = 50) -> tuple[int, int, int]:
    """Automatic seed: bright, interior voxel of the best FLAIR-
    hyperintense component. Uses no label information."""
    from scipy import ndimage

    cand = (z_smooth > z_threshold) & brain
    lab, n = ndimage.label(cand)
    if n == 0:
        masked = np.where(brain, z_smooth, -np.inf)
        return tuple(int(x) for x in np.unravel_index(
            int(np.argmax(masked)), z_smooth.shape))
    sizes = ndimage.sum_labels(cand, lab, index=np.arange(1, n + 1))
    excess = ndimage.sum_labels(
        np.clip(z_smooth - z_threshold, 0, None), lab,
        index=np.arange(1, n + 1))
    score = excess.copy()  # size * mean excess
    score[sizes < min_component_voxels] = -np.inf
    if not np.isfinite(score).any():
        score = excess
    best = int(np.argmax(score)) + 1
    comp = lab == best
    dist = ndimage.distance_transform_edt(comp)
    seed_score = np.where(
        comp, np.minimum(z_smooth, 6.0) * np.sqrt(np.maximum(dist, 0)),
        -np.inf)
    return tuple(int(x) for x in np.unravel_index(
        int(np.argmax(seed_score)), z_smooth.shape))


def segment_whole_tumor_mri(
    flair: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    seed_z: float = SEED_Z,
    grow_z: float = GROW_Z,
) -> tuple[np.ndarray, dict]:
    """Fully automatic classical whole-tumor segmentation from FLAIR.

    ``flair`` is a skull-stripped 3D volume (background exactly 0).
    Returns (boolean mask same shape as ``flair``, info dict).
    ``spacing`` is accepted for interface symmetry with the CT
    segmenter; the threshold method itself is voxel-based.
    """
    from scipy import ndimage

    brain = flair != 0
    if not brain.any():
        raise ValueError("empty FLAIR volume")
    z = robust_zscore(flair, brain)
    z_smooth = ndimage.gaussian_filter(z, sigma=1.0)
    seed = find_seed(z_smooth, brain, z_threshold=seed_z)
    pred = _component_at_or_nearest((z_smooth > grow_z) & brain, seed)
    pred = _fill_small_holes(pred, max(100, int(0.5 * pred.sum())))
    pred &= brain
    info = {
        "method": "automatic_seeded_threshold_region_growing_flair",
        "semi_automatic": False,
        "prior_information": "none (automatic FLAIR-hyperintensity seed)",
        "seed_voxel": [int(x) for x in seed],
        "seed_z": round(float(z[seed]), 3),
        "seed_threshold_z": seed_z,
        "grow_threshold_z": grow_z,
    }
    return pred, info
