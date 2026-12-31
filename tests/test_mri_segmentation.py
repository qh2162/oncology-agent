"""Synthetic tests for the classical FLAIR whole-tumor segmenter.

No network, no real MRI data: a bright sphere inside a darker
ellipsoid "brain" with background exactly 0, mimicking skull-stripped
FLAIR with a hyperintense tumor/edema region.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.mri_segmentation import (  # noqa: E402
    find_seed,
    robust_zscore,
    segment_whole_tumor_mri,
)
from oncology_agent.segmentation import dice_score  # noqa: E402


def synthetic_flair(seed=0):
    rng = np.random.default_rng(seed)
    shape = (90, 100, 80)
    grid = np.ogrid[tuple(slice(s) for s in shape)]
    brain = (((grid[0] - 45) / 38) ** 2 + ((grid[1] - 50) / 44) ** 2
             + ((grid[2] - 40) / 34) ** 2) <= 1.0
    tumor = (((grid[0] - 40) / 14) ** 2 + ((grid[1] - 58) / 17) ** 2
             + ((grid[2] - 38) / 13) ** 2) <= 1.0
    flair = np.zeros(shape, dtype=np.float32)
    flair[brain] = 100 + rng.normal(0, 8, int(brain.sum()))
    flair[tumor] = 190 + rng.normal(0, 10, int(tumor.sum()))
    return flair, brain, tumor


def test_robust_zscore_centers_brain():
    flair, brain, _ = synthetic_flair()
    z = robust_zscore(flair, brain)
    assert abs(float(np.median(z[brain]))) < 0.1
    with pytest.raises(ValueError):
        robust_zscore(flair, np.zeros_like(brain))


def test_find_seed_lands_inside_bright_region():
    from scipy import ndimage

    flair, brain, tumor = synthetic_flair()
    z = robust_zscore(flair, brain)
    seed = find_seed(ndimage.gaussian_filter(z, sigma=1.0), brain)
    assert tumor[seed]


def test_segment_whole_tumor_synthetic_dice():
    flair, _, tumor = synthetic_flair()
    pred, info = segment_whole_tumor_mri(flair, spacing=(1.0, 1.0, 1.0))
    assert pred.shape == flair.shape
    assert dice_score(pred, tumor) > 0.75
    assert info["semi_automatic"] is False
    assert tumor[tuple(info["seed_voxel"])]


def test_segment_empty_volume_raises():
    with pytest.raises(ValueError):
        segment_whole_tumor_mri(np.zeros((10, 10, 10), dtype=np.float32))
