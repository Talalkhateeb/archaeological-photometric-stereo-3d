"""Photometric Stereo: normal and albedo estimation.

Methods
  estimate_normals_ls          baseline Least Squares
  estimate_normals_threshold   Least Squares after discarding the darkest/brightest measurements
  estimate_normals_irls        Iteratively Reweighted Least Squares (robust M-estimator)
"""
import numpy as np


def _finalize(G, mask, H, W, eps=1e-8):
    """G (3, N) = rho * n  ->  normal map (H, W, 3) and albedo map (H, W)."""
    rho = np.linalg.norm(G, axis=0)
    n = G / np.maximum(rho, eps)
    normals = np.zeros((H, W, 3), dtype=np.float32)
    albedo = np.zeros((H, W), dtype=np.float32)
    normals[mask] = n.T
    albedo[mask] = rho
    return normals, albedo


def _weighted_ls(I, L, Wt, reg=1e-8):
    """Per-pixel weighted LS:  g = (L^T W L)^-1 L^T W I,  W = diag(weights of that pixel).

    I, Wt : (K, N)   L : (K, 3)   ->   G : (3, N)
    A (N,3,3) and b (N,3) are built for all pixels at once, then solved in one batched call.
    """
    A = np.einsum("kn,ki,kj->nij", Wt, L, L, optimize=True)   # L^T W L
    b = np.einsum("kn,ki,kn->ni", Wt, L, I, optimize=True)    # L^T W I
    A = A + reg * np.eye(3)                                   # tiny ridge: avoids singular systems
    return np.linalg.solve(A, b[..., None])[..., 0].T


def _prepare(images, L, mask):
    K, H, W = images.shape
    if mask is None:
        mask = np.ones((H, W), dtype=bool)
    return images[:, mask].astype(np.float64), L.astype(np.float64), mask, H, W


def estimate_normals_ls(images, L, mask=None):
    """Baseline Least Squares (Lambertian):  I = L g,  g = rho * n.

    Normal equations  g = (L^T L)^-1 L^T I  solved for all pixels at once.
    """
    I, L, mask, H, W = _prepare(images, L, mask)
    G = np.linalg.solve(L.T @ L, L.T @ I)
    return _finalize(G, mask, H, W)


def estimate_normals_threshold(images, L, mask=None, low_frac=0.1, high_frac=0.1):
    """Thresholded LS: per pixel, drop the darkest `low_frac` and brightest `high_frac`
    of the K measurements, then solve LS on the rest.

    Darkest values ~ shadows (intensity 0 instead of rho*n.l)
    Brightest values ~ specular highlights (extra, non-Lambertian light)
    Implemented as a binary weight matrix, so it reuses the weighted solver.
    """
    I, L, mask, H, W = _prepare(images, L, mask)
    K = I.shape[0]
    n_low, n_high = int(round(low_frac * K)), int(round(high_frac * K))

    ranks = np.argsort(np.argsort(I, axis=0), axis=0)         # rank of each measurement per pixel
    Wt = ((ranks >= n_low) & (ranks < K - n_high)).astype(np.float64)
    return _finalize(_weighted_ls(I, L, Wt), mask, H, W)


def estimate_normals_irls(images, L, mask=None, n_iter=10, loss="huber", c=None):
    """IRLS: repeat  residual -> weights -> weighted LS.

    r = I - L g ;  sigma = 1.4826 * median(|r|) (robust scale per pixel, MAD)
    Huber : w = 1 if |r| <= c*sigma else c*sigma/|r|     (c = 1.345)
    Cauchy: w = 1 / (1 + (r / (c*sigma))^2)              (c = 2.385), rejects large outliers harder
    Starts from the plain LS solution.
    """
    if c is None:
        c = 1.345 if loss == "huber" else 2.385
    I, L, mask, H, W = _prepare(images, L, mask)

    G = np.linalg.solve(L.T @ L, L.T @ I)                     # LS initialisation
    sigma_floor = 1e-3 * np.percentile(I, 99)                 # avoids sigma -> 0 on noiseless data

    for _ in range(n_iter):
        r = I - L @ G                                         # (K, N) residuals
        sigma = np.maximum(1.4826 * np.median(np.abs(r), axis=0), sigma_floor)
        u = np.abs(r) / (c * sigma)
        if loss == "huber":
            Wt = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
        elif loss == "cauchy":
            Wt = 1.0 / (1.0 + u**2)
        else:
            raise ValueError("loss must be 'huber' or 'cauchy'")
        G = _weighted_ls(I, L, Wt)

    return _finalize(G, mask, H, W)