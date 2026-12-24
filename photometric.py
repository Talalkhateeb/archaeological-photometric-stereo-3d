"""Photometric Stereo: normal and albedo estimation.

Methods
  estimate_normals_ls          baseline Least Squares
  estimate_normals_threshold   Least Squares after discarding the darkest/brightest measurements
  estimate_normals_irls        Iteratively Reweighted Least Squares (robust M-estimator)
"""
import numpy as np


def _finalize(G, mask, H, W, eps=1e-8):
    """G (3, N) = rho * n  ->  normal map (H, W, 3) and albedo map (H, W)."""
    G = np.where(np.isfinite(G), G, 0.0)
    rho = np.linalg.norm(G, axis=0)
    n = np.divide(G, np.maximum(rho, eps), out=np.zeros_like(G), where=rho > eps)
    normals = np.zeros((H, W, 3), dtype=np.float32)
    albedo = np.zeros((H, W), dtype=np.float32)
    normals[mask] = n.T
    albedo[mask] = rho
    return normals, albedo


def _weighted_ls(I, L, Wt, reg=1e-8):
    """Per-pixel weighted LS:  g = (L^T W L + reg*I)^-1 L^T W I.

    I, Wt : (K, N)   L : (K, 3)   ->   G : (3, N)
    A (N,3,3) and b (N,3) are built for all pixels at once, then solved in one batched call.
    """
    A = np.einsum("kn,ki,kj->nij", Wt, L, L, optimize=True)   # L^T W L
    b = np.einsum("kn,ki,kn->ni", Wt, L, I, optimize=True)    # L^T W I
    A = A + reg * np.eye(3, dtype=np.float64)                 # tiny ridge: avoids singular systems
    return np.linalg.solve(A, b[..., None])[..., 0].T


def _prepare(images, L, mask):
    images = np.asarray(images)
    L = np.asarray(L, dtype=np.float64)
    if images.ndim != 3:
        raise ValueError(f"images must have shape (K, H, W), got {images.shape}")
    K, H, W = images.shape
    if L.shape != (K, 3):
        raise ValueError(f"L must have shape ({K}, 3), got {L.shape}")
    if mask is None:
        mask = np.ones((H, W), dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (H, W):
            raise ValueError(f"mask must have shape ({H}, {W}), got {mask.shape}")
    if not np.any(mask):
        raise ValueError("mask contains zero foreground pixels")
    if K < 3:
        raise ValueError(f"Need at least 3 images to solve for 3D normals, got K={K}")
    return images[:, mask].astype(np.float64), L, mask, H, W


def _solve_ls_core(I, L, reg=1e-8):
    """Ridge-stabilized baseline Least Squares solve: G = (L^T L + reg*I)^-1 L^T I."""
    A = L.T @ L + reg * np.eye(3, dtype=np.float64)
    return np.linalg.solve(A, L.T @ I)


def estimate_normals_ls(images, L, mask=None, reg=1e-8):
    """Baseline Least Squares (Lambertian):  I = L g,  g = rho * n.

    Normal equations  g = (L^T L + reg*I)^-1 L^T I  solved for all pixels at once.
    """
    I, L, mask, H, W = _prepare(images, L, mask)
    G = _solve_ls_core(I, L, reg=reg)
    return _finalize(G, mask, H, W)


def estimate_normals_threshold(images, L, mask=None, low_frac=0.1, high_frac=0.1, reg=1e-8):
    """Thresholded LS: per pixel, drop the darkest `low_frac` and brightest `high_frac`
    of the K measurements, then solve LS on the rest.

    Darkest values ~ shadows (intensity 0 instead of rho*n.l)
    Brightest values ~ specular highlights (extra, non-Lambertian light)
    Implemented as a binary weight matrix, so it reuses the weighted solver.
    """
    if not (0.0 <= low_frac < 1.0 and 0.0 <= high_frac < 1.0):
        raise ValueError("low_frac and high_frac must be in [0, 1)")
    I, L, mask, H, W = _prepare(images, L, mask)
    K = I.shape[0]
    n_low = int(round(low_frac * K))
    n_high = int(round(high_frac * K))
    if K - n_low - n_high < 3:
        raise ValueError(
            f"Thresholding drops too many images ({n_low} low + {n_high} high from K={K}); "
            "at least 3 measurements must remain per pixel."
        )

    # Sort values per pixel and keep the middle [n_low, K - n_high) order statistics.
    order = np.argsort(I, axis=0, kind="stable")
    Wt = np.zeros_like(I, dtype=np.float64)
    col_idx = np.arange(I.shape[1])[None, :]
    Wt[order[n_low:K - n_high], col_idx] = 1.0
    return _finalize(_weighted_ls(I, L, Wt, reg=reg), mask, H, W)


def estimate_normals_irls(images, L, mask=None, n_iter=10, loss="huber", c=None, init="ls", reg=1e-8):
    """IRLS: repeat  residual -> weights -> weighted LS.

    r = I - L g ;  sigma = 1.4826 * median(|r|) (robust scale per pixel, MAD)
    Huber : w = 1 if |r| <= c*sigma else c*sigma/|r|     (c = 1.345)
    Cauchy: w = 1 / (1 + (r / (c*sigma))^2)              (c = 2.385), rejects large outliers harder
    init  : 'ls' (default) or 'threshold' (safer under heavy shadows/specular highlights).
    """
    if loss not in ("huber", "cauchy"):
        raise ValueError("loss must be 'huber' or 'cauchy'")
    if init not in ("ls", "threshold"):
        raise ValueError("init must be 'ls' or 'threshold'")
    if n_iter < 0:
        raise ValueError("n_iter must be >= 0")
    if c is None:
        c = 1.345 if loss == "huber" else 2.385
    if c <= 0:
        raise ValueError("c must be > 0")

    I, L, mask, H, W = _prepare(images, L, mask)

    if init == "threshold" and I.shape[0] >= 5:
        n_low = int(round(0.1 * I.shape[0]))
        n_high = int(round(0.1 * I.shape[0]))
        if I.shape[0] - n_low - n_high >= 3:
            order = np.argsort(I, axis=0, kind="stable")
            Wt0 = np.zeros_like(I, dtype=np.float64)
            col_idx = np.arange(I.shape[1])[None, :]
            Wt0[order[n_low:I.shape[0] - n_high], col_idx] = 1.0
            G = _weighted_ls(I, L, Wt0, reg=reg)
        else:
            G = _solve_ls_core(I, L, reg=reg)
    else:
        G = _solve_ls_core(I, L, reg=reg)

    # Use a robust positive diffuse scale instead of the 99th percentile so extreme
    # specular spikes do not inflate sigma_floor and weaken outlier rejection globally.
    pos = I[I > 0]
    ref_scale = float(np.median(pos)) if pos.size > 0 else 1.0
    sigma_floor = max(1e-3 * ref_scale, 1e-6)

    for _ in range(n_iter):
        r = I - L @ G                                         # (K, N) residuals
        sigma = np.maximum(1.4826 * np.median(np.abs(r), axis=0), sigma_floor)
        denom = np.maximum(c * sigma, 1e-12)
        u = np.abs(r) / denom
        if loss == "huber":
            Wt = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
        else:
            Wt = 1.0 / (1.0 + u**2)
        G = _weighted_ls(I, L, Wt, reg=reg)

    return _finalize(G, mask, H, W)
