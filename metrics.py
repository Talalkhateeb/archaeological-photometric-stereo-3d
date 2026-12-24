"""Evaluation metrics."""
import numpy as np


def angular_error(n_est, n_gt, eps=1e-8):
    """Per-pixel angle (degrees) between estimated and ground-truth normals.

    cos(theta) = n_est . n_gt (both normalised); returns an (H, W) map.
    Zero-length vectors yield 90 degrees (cos = 0) rather than NaN.
    """
    n_est = np.asarray(n_est, dtype=np.float64)
    n_gt = np.asarray(n_gt, dtype=np.float64)
    if n_est.shape != n_gt.shape or n_est.ndim != 3 or n_est.shape[2] != 3:
        raise ValueError(f"Expected matching (H, W, 3) normal maps, got {n_est.shape} and {n_gt.shape}")

    a = n_est / np.maximum(np.linalg.norm(n_est, axis=-1, keepdims=True), eps)
    b = n_gt / np.maximum(np.linalg.norm(n_gt, axis=-1, keepdims=True), eps)
    cos = np.clip((a * b).sum(axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def depth_error(z_est, z_gt, mask):
    """MAE / RMSE after removing the unknown constant offset (integration is defined up to +c)."""
    z_est = np.asarray(z_est, dtype=np.float64)
    z_gt = np.asarray(z_gt, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if z_est.shape != z_gt.shape or mask.shape != z_est.shape:
        raise ValueError(f"Shape mismatch: z_est={z_est.shape}, z_gt={z_gt.shape}, mask={mask.shape}")
    if not np.any(mask):
        raise ValueError("mask contains zero foreground pixels")

    d = (z_est - z_gt)[mask]
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"mae": float("nan"), "rmse": float("nan")}
    d = d - d.mean()
    return {"mae": float(np.abs(d).mean()), "rmse": float(np.sqrt((d**2).mean()))}


def summarize(err_map, mask):
    """Mean / median / std of the error over object pixels only."""
    err_map = np.asarray(err_map, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != err_map.shape:
        raise ValueError(f"Shape mismatch: err_map={err_map.shape}, mask={mask.shape}")
    if not np.any(mask):
        raise ValueError("mask contains zero foreground pixels")

    e = err_map[mask]
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan")}
    return {"mean": float(e.mean()), "median": float(np.median(e)), "std": float(e.std())}
