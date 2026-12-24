"""Data loading: DiLiGenT benchmark objects and a synthetic sphere generator.

Conventions used by every module in the project:
  images  : (K, H, W) float32, grayscale, intensity-normalised
  L       : (K, 3) unit light directions (one row per image)
  mask    : (H, W) bool, True on object pixels
  normals : (H, W, 3) unit vectors; x -> image columns (+right),
            y -> image rows (+down), z -> toward camera (+out)
"""
import os
import re
import numpy as np
import cv2
from scipy.io import loadmat

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)  # RGB -> luminance


def _natural_key(name):
    """Sort key so 'img2.png' precedes 'img10.png'."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def _to_float01(img):
    """Convert integer images via dtype max; keep float images as float32."""
    if np.issubdtype(img.dtype, np.integer):
        return img.astype(np.float32) / float(np.iinfo(img.dtype).max)
    return img.astype(np.float32)


def _normalize_rows(L, eps=1e-12):
    L = np.atleast_2d(np.asarray(L, dtype=np.float64))
    if L.ndim != 2 or L.shape[1] != 3:
        raise ValueError(f"Expected light matrix of shape (K, 3), got {L.shape}")
    norms = np.linalg.norm(L, axis=1, keepdims=True)
    if np.any(norms < eps):
        raise ValueError("Light matrix contains a zero-length direction vector")
    return (L / norms).astype(np.float32)


def load_diligent(obj_dir, normalize_intensity=True, y_down=True):
    """Load one DiLiGenT object folder (e.g. 'data/pmsData/ballPNG').

    IMPORTANT: DiLiGenT stores light directions and ground-truth normals with +y
    pointing UP (opposite to image row index). Setting y_down=True (default) flips
    the y component of L and normal_gt so they match this project's (+x right,
    +y down, +z toward camera) convention used by integrate.normals_to_gradients().
    Set y_down=False only if you want raw DiLiGenT RGB visualization colors (and
    then pass y_up=True to normals_to_gradients()).
    """
    L = _normalize_rows(np.loadtxt(os.path.join(obj_dir, "light_directions.txt")))
    scales = np.atleast_2d(np.loadtxt(os.path.join(obj_dir, "light_intensities.txt"))).astype(np.float32)

    # Image order must match the rows of L, so use filenames.txt
    with open(os.path.join(obj_dir, "filenames.txt"), encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]

    if len(names) != len(L) or len(names) != len(scales):
        raise ValueError(
            f"Count mismatch in {obj_dir}: {len(names)} filenames, "
            f"{len(L)} lights, {len(scales)} intensity rows"
        )
    if normalize_intensity and np.any(scales <= 0):
        raise ValueError(f"Non-positive light intensity scale found in {obj_dir}")

    imgs = []
    for k, name in enumerate(names):
        path = os.path.join(obj_dir, name)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # BGR uint16 (or grayscale)
        if img is None:
            raise FileNotFoundError(path)
        img_f = _to_float01(img)
        if img_f.ndim == 3:
            rgb = img_f[..., :3][..., ::-1]            # BGR -> RGB (ignore alpha if present)
            if normalize_intensity:
                rgb = rgb / scales[k]
            gray = rgb @ GRAY_WEIGHTS
        elif img_f.ndim == 2:
            gray = img_f / (scales[k] @ GRAY_WEIGHTS) if normalize_intensity else img_f
        else:
            raise ValueError(f"Unsupported image shape {img_f.shape} for {path}")
        imgs.append(gray)
    images = np.stack(imgs).astype(np.float32)

    mask_path = os.path.join(obj_dir, "mask.png")
    mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_raw is None:
        raise FileNotFoundError(mask_path)
    mask = mask_raw > 0

    normal_gt = None
    gt_path = os.path.join(obj_dir, "Normal_gt.mat")
    if os.path.exists(gt_path):
        mat = loadmat(gt_path)
        if "Normal_gt" in mat:
            normal_gt = mat["Normal_gt"].astype(np.float32)
        else:
            keys = [k for k in mat if not k.startswith("__")]
            if not keys:
                raise ValueError(f"No data array found in {gt_path}")
            normal_gt = mat[keys[0]].astype(np.float32)

    if y_down:
        L = L.copy()
        L[:, 1] *= -1.0
        if normal_gt is not None:
            normal_gt = normal_gt.copy()
            normal_gt[..., 1] *= -1.0

    return dict(images=images, L=L, mask=mask, normal_gt=normal_gt)


def make_sphere(size=256, K=24, albedo=0.8, noise_std=0.0, seed=0,
                min_elev=20.0, max_elev=80.0, clamp_shadows=True,
                specular_ks=0.0, shininess=50):
    """Synthetic Lambertian sphere with exact ground-truth normals and depth.

    depth_gt is expressed in pixel units so it matches the (p, q) gradients
    computed from normals during integration.
    clamp_shadows=True models attached shadows (negative shading -> 0), which act as
    outliers; set False for a perfectly linear model (used to validate the solver).
    specular_ks > 0 adds a Phong highlight (ks * max(r.v, 0)^shininess, view v = +z),
    which produces bright outliers at a few pixels per image.
    """
    if size < 2:
        raise ValueError(f"size must be >= 2, got {size}")
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")

    rng = np.random.default_rng(seed)

    # Pixel grid on [-1, 1]; sphere of radius 0.9 (+x right, +y down, +z toward camera)
    x = np.linspace(-1, 1, size)
    X, Y = np.meshgrid(x, x)
    r = 0.9
    inside = X**2 + Y**2 < r**2
    Z = np.zeros_like(X)
    Z[inside] = np.sqrt(r**2 - X[inside]**2 - Y[inside]**2)

    normals = np.stack([X, Y, Z], axis=-1) / r
    normals[~inside] = 0
    depth_gt = Z / (x[1] - x[0])              # convert to pixel units

    # Random light directions in the upper hemisphere (elevation 20-80 deg)
    az = rng.uniform(0, 2 * np.pi, K)
    el = np.radians(rng.uniform(min_elev, max_elev, K))
    L = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)

    # Lambertian rendering: I = rho * max(n . l, 0)  (clamp = attached shadow)
    ndotl = normals @ L.T                              # (H, W, K)
    shading = np.clip(ndotl, 0, None) if clamp_shadows else ndotl
    images = albedo * shading.transpose(2, 0, 1)       # (K, H, W)

    if specular_ks > 0:
        # Phong specular term: reflection vector r = 2(n.l)n - l, only its z-component is needed
        r_z = 2 * ndotl * normals[..., 2:3] - L[:, 2][None, None, :]
        spec = specular_ks * np.clip(r_z, 0, None) ** shininess * (ndotl > 0)
        images = images + spec.transpose(2, 0, 1)
    if noise_std > 0:
        images = images + rng.normal(0, noise_std, images.shape)
    images = images * inside                           # background = 0

    return dict(images=images.astype(np.float32), L=L.astype(np.float32), mask=inside,
                normal_gt=normals.astype(np.float32), depth_gt=depth_gt.astype(np.float32))


def load_custom(img_dir, light_file, mask_path=None, gamma=1.0):
    """Own data: folder of images (natural-sorted by name) + K x 3 light file (same order).
    gamma=2.2 linearises ordinary sRGB photos (use 1.0 for RAW/linear)."""
    names = sorted(
        (f for f in os.listdir(img_dir)
         if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))),
        key=_natural_key,
    )
    if not names:
        raise FileNotFoundError(f"No supported images found in {img_dir}")

    imgs = []
    for n in names:
        path = os.path.join(img_dir, n)
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(path)
        im_f = _to_float01(im)
        if im_f.ndim == 3:
            gray = im_f[..., :3][..., ::-1] @ GRAY_WEIGHTS
        elif im_f.ndim == 2:
            gray = im_f
        else:
            raise ValueError(f"Unsupported image shape {im_f.shape} for {path}")
        gray = np.clip(gray, 0.0, None) ** gamma
        imgs.append(gray)
    images = np.stack(imgs).astype(np.float32)

    L = _normalize_rows(np.loadtxt(light_file))
    if L.shape != (len(names), 3):
        raise ValueError(f"{len(names)} images but light matrix is {L.shape}")

    if mask_path:
        mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_raw is None:
            raise FileNotFoundError(mask_path)
        mask = mask_raw > 0
    else:
        # Use a high percentile instead of global max() so a single hot pixel / specular
        # highlight cannot threshold out the entire object.
        ref = float(np.percentile(images, 99))
        mask = images.max(axis=0) > 0.1 * max(ref, 1e-6)

    return dict(images=images, L=L, mask=mask, normal_gt=None)
