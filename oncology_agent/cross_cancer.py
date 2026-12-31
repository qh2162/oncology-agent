"""Cross-cancer transport check utilities (soft-tissue sarcoma MRI).

Analogous feature extraction to the NSCLC CT pipeline (shape, first-order
intensity, GLCM texture from an expert tumor mask), adapted for MRI:
intensities have no absolute units, so the volume is robustly z-scored
(median / MAD over nonzero voxels) before first-order and GLCM features,
and the HU fraction bands of the CT pipeline are replaced by z-score
bands. Shape features are computed identically (physical spacing).

Also provides the small-sample modeling pieces used by
``scripts/evaluate_sarcoma_cross_cancer.py``: rank AUC, ridge-penalized
logistic regression (numpy/scipy only, no scikit-learn dependency),
leave-one-out and repeated stratified k-fold out-of-fold predictions with
preprocessing refit inside every fold.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize


def robust_zscore(volume: np.ndarray) -> np.ndarray:
    """Median/MAD z-score over nonzero voxels (MRI intensity normalization)."""
    vol = volume.astype(np.float64)
    nz = vol[vol > 0]
    if nz.size == 0:
        raise ValueError("volume has no nonzero voxels")
    med = float(np.median(nz))
    mad = float(np.median(np.abs(nz - med))) * 1.4826
    if mad <= 0:
        raise ValueError("volume MAD is zero; cannot normalize")
    return ((vol - med) / mad).astype(np.float32)


def mask_features(
    volume_z: np.ndarray, mask: np.ndarray, spacing_mm: tuple[float, float, float]
) -> dict[str, float]:
    """Shape + first-order + GLCM features of ``mask`` in a z-scored volume.

    ``spacing_mm`` is (row, col, slice). Mirrors the NSCLC CT feature set
    in :mod:`oncology_agent.dicom_features` with MRI-appropriate intensity
    handling (see module docstring).
    """
    if volume_z.shape != mask.shape:
        raise ValueError(f"volume {volume_z.shape} vs mask {mask.shape} mismatch")
    vals = volume_z[mask].astype(np.float64)
    if vals.size == 0:
        raise ValueError("empty tumor mask")
    ps_row, ps_col, dz = (abs(float(s)) for s in spacing_mm)
    vox_vol = ps_row * ps_col * dz

    f: dict[str, float] = {}
    coords = np.argwhere(mask)
    extents = coords.max(axis=0) - coords.min(axis=0) + 1
    f["shape_voxel_count"] = int(vals.size)
    f["shape_volume_mm3"] = float(vals.size * vox_vol)
    f["shape_volume_cm3"] = float(vals.size * vox_vol / 1000)
    f["shape_extent_row_mm"] = float(extents[0] * ps_row)
    f["shape_extent_col_mm"] = float(extents[1] * ps_col)
    f["shape_extent_slice_mm"] = float(extents[2] * dz)
    f["shape_max_diameter_mm"] = float(
        max(f["shape_extent_row_mm"], f["shape_extent_col_mm"], f["shape_extent_slice_mm"])
    )
    eroded = ndimage.binary_erosion(mask)
    surf_vox = int((mask & ~eroded).sum())
    f["shape_surface_voxels"] = surf_vox
    f["shape_sphericity_proxy"] = float((36 * np.pi * (vals.size**2)) ** (1 / 3) / max(surf_vox, 1))

    pcts = [0, 5, 10, 25, 50, 75, 90, 95, 100]
    pv = np.percentile(vals, pcts)
    for p, v in zip(pcts, pv, strict=True):
        f[f"fo_p{p}"] = float(v)
    mean, std = float(vals.mean()), float(vals.std())
    f["fo_mean"] = mean
    f["fo_std"] = std
    f["fo_var"] = float(vals.var())
    f["fo_iqr"] = float(pv[5] - pv[3])
    f["fo_range"] = float(pv[-1] - pv[0])
    f["fo_skewness"] = float(((vals - mean) ** 3).mean() / (std**3 + 1e-9))
    f["fo_kurtosis"] = float(((vals - mean) ** 4).mean() / (std**4 + 1e-9))
    f["fo_energy"] = float((vals**2).sum())
    f["fo_rms"] = float(np.sqrt((vals**2).mean()))
    hist, _ = np.histogram(vals, bins=64)
    p = hist / hist.sum()
    p = p[p > 0]
    f["fo_entropy"] = float(-(p * np.log2(p)).sum())
    f["fo_uniformity"] = float((p**2).sum())
    for lo, hi, name in [
        (-np.inf, -1, "z_lt_m1"), (-1, 0, "z_m1_0"), (0, 1, "z_0_1"),
        (1, 2, "z_1_2"), (2, np.inf, "z_gt_2"),
    ]:
        f[f"fo_frac_{name}"] = float(((vals >= lo) & (vals < hi)).mean())

    from skimage.feature import graycomatrix, graycoprops

    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    acc: dict[str, list[float]] = {k: [] for k in props}
    for z in range(mask.shape[2]):
        m = mask[:, :, z]
        if m.sum() < 20:
            continue
        img = np.clip(volume_z[:, :, z], -3, 3)
        q = ((img + 3) / 6 * 31).astype(np.uint8)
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
    return f


def auc_score(y: np.ndarray, scores: np.ndarray) -> float:
    """Rank AUC with tie handling (Mann-Whitney form)."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    pos, neg = scores[y == 1], scores[y == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("AUC needs both classes present")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return float((ranks[y == 1].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def _fit_ridge_logistic(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Ridge logistic regression; returns [intercept, coef...]."""
    n, d = x.shape
    xd = np.column_stack([np.ones(n), x])

    def nll(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = xd @ w
        # log(1+exp(z)) stably
        ll = np.sum(y * z - np.logaddexp(0.0, z))
        pen = 0.5 * lam * np.sum(w[1:] ** 2)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = -(xd.T @ (y - p))
        grad[1:] += lam * w[1:]
        return float(-ll + pen), grad

    res = optimize.minimize(nll, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(f"ridge logistic failed to converge: {res.message}")
    return res.x


def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(x, axis=0)
    filled = np.where(np.isnan(x), med, x)
    mu, sd = filled.mean(axis=0), filled.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return med, mu, sd


def _standardize_apply(
    x: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    return (np.where(np.isnan(x), med, x) - mu) / sd


def oof_predictions(
    x: np.ndarray, y: np.ndarray, lam: float, folds: list[np.ndarray]
) -> np.ndarray:
    """Out-of-fold predicted probabilities; preprocessing refit per fold."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pred = np.full(len(y), np.nan)
    all_idx = np.arange(len(y))
    for test_idx in folds:
        train_idx = np.setdiff1d(all_idx, test_idx)
        med, mu, sd = _standardize_fit(x[train_idx])
        w = _fit_ridge_logistic(_standardize_apply(x[train_idx], med, mu, sd), y[train_idx], lam)
        z = w[0] + _standardize_apply(x[test_idx], med, mu, sd) @ w[1:]
        pred[test_idx] = 1.0 / (1.0 + np.exp(-z))
    return pred


def loo_folds(n: int) -> list[np.ndarray]:
    return [np.array([i]) for i in range(n)]


def stratified_folds(y: np.ndarray, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    """One stratified k-fold split (test indices per fold)."""
    y = np.asarray(y)
    per_fold: list[list[int]] = [[] for _ in range(k)]
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for j, chunk in enumerate(np.array_split(idx, k)):
            per_fold[j].extend(chunk.tolist())
    return [np.array(sorted(f)) for f in per_fold]
