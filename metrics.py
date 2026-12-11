"""Evaluation metrics."""
import numpy as np


def angular_error(n_est, n_gt, eps=1e-8):
    """Per-pixel angle (degrees) between estimated and ground-truth normals.

    cos(theta) = n_est . n_gt (both normalised); returns an (H, W) map.
    """
    a = n_est / np.maximum(np.linalg.norm(n_est, axis=-1, keepdims=True), eps)
    b = n_gt / np.maximum(np.linalg.norm(n_gt, axis=-1, keepdims=True), eps)
    cos = np.clip((a * b).sum(axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))

def depth_error(z_est, z_gt, mask):
    """MAE / RMSE after removing the unknown constant offset (integration is defined up to +c)."""
    d = (z_est - z_gt)[mask]
    d = d - d.mean()
    return {"mae": float(np.abs(d).mean()), "rmse": float(np.sqrt((d**2).mean()))}

def summarize(err_map, mask):
    """Mean / median / std of the error over object pixels only."""
    e = err_map[mask]
    return {"mean": float(e.mean()), "median": float(np.median(e)), "std": float(e.std())}