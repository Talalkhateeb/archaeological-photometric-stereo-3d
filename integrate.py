"""Surface integration: normals -> depth.  Convention: x = columns, y = rows, z toward camera."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def normals_to_gradients(normals, mask, nz_min=0.2):
    """p = dz/dx = -nx/nz,  q = dz/dy = -ny/nz.  nz is clamped to avoid blow-up at silhouettes."""
    nz = np.maximum(normals[..., 2], nz_min)
    p = np.where(mask, -normals[..., 0] / nz, 0.0)
    q = np.where(mask, -normals[..., 1] / nz, 0.0)
    return p, q


def frankot_chellappa(p, q, mask=None):
    """FFT least-squares integration. Mirror-extension makes the field periodic,
    which removes the wrap-around artefacts of the plain FFT version."""
    H, W = p.shape
    pe = np.block([[p, -p[:, ::-1]], [p[::-1], -p[::-1, ::-1]]])
    qe = np.block([[q, q[:, ::-1]], [-q[::-1], -q[::-1, ::-1]]])
    wx = 2 * np.pi * np.fft.fftfreq(2 * W)[None, :]
    wy = 2 * np.pi * np.fft.fftfreq(2 * H)[:, None]
    denom = wx**2 + wy**2
    denom[0, 0] = 1.0
    Z = (-1j * wx * np.fft.fft2(pe) - 1j * wy * np.fft.fft2(qe)) / denom
    Z[0, 0] = 0.0
    z = np.real(np.fft.ifft2(Z))[:H, :W]
    return z if mask is None else np.where(mask, z, 0.0)


def poisson(p, q, mask):
    """Sparse least squares on object pixels only:
    z[i+1]-z[i] = (p[i]+p[i+1])/2  (same for y). Handles masks/holes natively."""
    H, W = mask.shape
    idx = -np.ones((H, W), dtype=np.int64)
    idx[mask] = np.arange(mask.sum())
    rows, cols, vals, b = [], [], [], []
    r = 0
    for dy, dx, g in [(0, 1, p), (1, 0, q)]:
        a = mask[:H - dy, :W - dx] & mask[dy:, dx:]
        ys, xs = np.nonzero(a)
        i0, i1 = idx[ys, xs], idx[ys + dy, xs + dx]
        n = len(ys)
        rr = r + np.arange(n)
        rows += [rr, rr]; cols += [i0, i1]; vals += [-np.ones(n), np.ones(n)]
        b.append(0.5 * (g[ys, xs] + g[ys + dy, xs + dx]))
        r += n
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(r, mask.sum()))
    b = np.concatenate(b)
    z = spsolve((A.T @ A + 1e-8 * sp.eye(mask.sum())).tocsc(), A.T @ b)
    out = np.zeros((H, W)); out[mask] = z
    return out