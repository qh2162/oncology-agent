"""Synthetic tests for cross-cancer utilities (no patient data)."""
import numpy as np
import pytest

from oncology_agent.cross_cancer import (
    auc_score,
    loo_folds,
    mask_features,
    oof_predictions,
    robust_zscore,
    stratified_folds,
)


def test_robust_zscore_centers_background():
    vol = np.zeros((10, 10, 3), dtype=float)
    rng = np.random.default_rng(0)
    vol[2:8, 2:8, :] = 100.0 + rng.normal(0, 5, (6, 6, 3))
    vol[4:6, 4:6, :] = 300.0
    z = robust_zscore(vol)
    assert abs(np.median(z[vol > 0])) < 1e-6
    assert z[5, 5, 0] > z[3, 3, 0]


def test_mask_features_shape_and_fractions():
    rng = np.random.default_rng(0)
    vol = rng.normal(0, 1, (20, 20, 5)).astype(np.float32)
    mask = np.zeros((20, 20, 5), bool)
    mask[5:15, 5:15, 1:4] = True
    f = mask_features(vol, mask, (1.0, 2.0, 3.0))
    assert f["shape_voxel_count"] == 300
    assert f["shape_volume_cm3"] == pytest.approx(300 * 6 / 1000)
    fracs = [v for k, v in f.items() if k.startswith("fo_frac_")]
    assert sum(fracs) == pytest.approx(1.0)
    assert np.isfinite(f["glcm_contrast_mean"])


def test_mask_features_empty_mask_raises():
    with pytest.raises(ValueError):
        mask_features(np.zeros((4, 4, 2), np.float32), np.zeros((4, 4, 2), bool), (1, 1, 1))


def test_auc_perfect_and_chance():
    y = np.array([0, 0, 1, 1])
    assert auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_oof_predictions_learn_separable_signal():
    rng = np.random.default_rng(1)
    y = np.array([0] * 25 + [1] * 25)
    x = rng.normal(0, 1, (50, 3))
    x[y == 1, 0] += 2.0
    pred = oof_predictions(x, y, lam=1.0, folds=loo_folds(50))
    assert auc_score(y, pred) > 0.85
    folds = stratified_folds(y, 5, rng)
    assert sorted(np.concatenate(folds).tolist()) == list(range(50))
    assert all(y[f].sum() == 5 for f in folds)
