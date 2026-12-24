"""Surface integration: normals -> depth.

Project convention (matches data_loader.py with y_down=True):
  x -> image columns (+right)
  y -> image rows (+down)
  z -> toward camera (+out of screen)
Therefore:  p = dz/dx = -nx / nz,   q = dz/dy = -ny / nz.

If passing raw normals whose +y axis points UP (e.g., raw DiLiGenT Normal_gt.mat
loaded with y_down=False), pass y_up=True so q = +ny / nz.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def normals_to_gradients(normals, mask, nz_min=0.2, y_up=False):
    """p = dz/dx = -nx/nz,  q = dz/dy = (-ny/nz if +y down else +ny/nz).

    nz is clamped to nz_min to avoid blow-up at grazing silhouettes.
    """
    normals = np.asarray(normals, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if normals.ndim != 3 or normals.shape[2] != 3:
        raise ValueError(f"normals must have shape (H, W, 3), got {normals.shape}")
    if mask.shape != normals.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match normals {normals.shape[:2]}")
    if nz_min <= 0:
        raise ValueError("nz_min must be > 0")

    valid = mask & np.all(np.isfinite(normals), axis=-1)
    nz = np.maximum(normals[..., 2], nz_min)
    p = np.where(valid, -normals[..., 0] / nz, 0.0)
    ny_sign = 1.0 if y_up else -1.0
    q = np.where(valid, ny_sign * normals[..., 1] / nz, 0.0)
    return p, q


def frankot_chellappa(p, q, mask=None):
    """FFT least-squares integration. Mirror-extension makes the field periodic,
    which removes the wrap-around artefacts of the plain FFT version."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2:
        raise ValueError(f"p and q must have identical 2D shape, got {p.shape} and {q.shape}")
    H, W = p.shape
    if H == 0 or W == 0:
        return np.zeros((H, W), dtype=np.float64)

    p = np.where(np.isfinite(p), p, 0.0)
    q = np.where(np.isfinite(q), q, 0.0)

    pe = np.block([[p, -p[:, ::-1]], [p[::-1], -p[::-1, ::-1]]])
    qe = np.block([[q, q[:, ::-1]], [-q[::-1], -q[::-1, ::-1]]])
    wx = 2 * np.pi * np.fft.fftfreq(2 * W)[None, :]
    wy = 2 * np.pi * np.fft.fftfreq(2 * H)[:, None]
    denom = wx**2 + wy**2
    denom[0, 0] = 1.0
    Z = (-1j * wx * np.fft.fft2(pe) - 1j * wy * np.fft.fft2(qe)) / denom
    Z[0, 0] = 0.0
    z = np.real(np.fft.ifft2(Z))[:H, :W]
    if mask is None:
        return z
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (H, W):
        raise ValueError(f"mask shape {mask.shape} does not match gradients {(H, W)}")
    return np.where(mask, z, 0.0)


def poisson(p, q, mask):
    """Sparse least squares on object pixels only:
    z[i+1]-z[i] = (p[i]+p[i+1])/2  (same for y). Handles masks/holes natively.

    Note: disconnected mask components each have their own free constant offset;
    the tiny ridge regularization (1e-8 * I) centers them individually near 0.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if p.shape != q.shape or p.ndim != 2 or mask.shape != p.shape:
        raise ValueError(f"p, q, mask must have identical 2D shape; got {p.shape}, {q.shape}, {mask.shape}")

    H, W = mask.shape
    n_pix = int(mask.sum())
    if n_pix == 0:
        return np.zeros((H, W), dtype=np.float64)

    p = np.where(np.isfinite(p), p, 0.0)
    q = np.where(np.isfinite(q), q, 0.0)

    idx = -np.ones((H, W), dtype=np.int64)
    idx[mask] = np.arange(n_pix)
    rows, cols, vals, b = [], [], [], []
    r = 0
    for dy, dx, g in [(0, 1, p), (1, 0, q)]:
        if H - dy <= 0 or W - dx <= 0:
            continue
        a = mask[:H - dy, :W - dx] & mask[dy:, dx:]
        ys, xs = np.nonzero(a)
        n = len(ys)
        if n == 0:
            continue
        i0, i1 = idx[ys, xs], idx[ys + dy, xs + dx]
        rr = r + np.arange(n)
        rows += [rr, rr]
        cols += [i0, i1]
        vals += [-np.ones(n, dtype=np.float64), np.ones(n, dtype=np.float64)]
        b.append(0.5 * (g[ys, xs] + g[ys + dy, xs + dx]))
        r += n

    if r == 0:
        return np.zeros((H, W), dtype=np.float64)

    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(r, n_pix),
    )
    b = np.concatenate(b)
    lhs = (A.T @ A + 1e-8 * sp.eye(n_pix, format="csc")).tocsc()
    z = spsolve(lhs, A.T @ b)
    out = np.zeros((H, W), dtype=np.float64)
    out[mask] = z
    return out
