"""Data loading: DiLiGenT benchmark objects and a synthetic sphere generator.

Conventions used by every module in the project:
  images  : (K, H, W) float32, grayscale, intensity-normalised
  L       : (K, 3) unit light directions (one row per image)
  mask    : (H, W) bool, True on object pixels
  normals : (H, W, 3) unit vectors; x -> image columns, y -> image rows, z -> toward camera
"""
import os
import numpy as np
import cv2
from scipy.io import loadmat

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)  # RGB -> luminance


def load_diligent(obj_dir, normalize_intensity=True):
    """Load one DiLiGenT object folder (e.g. 'data/pmsData/ballPNG')."""
    # Light directions (K,3) and per-light RGB intensities (K,3)
    L = np.loadtxt(os.path.join(obj_dir, "light_directions.txt"))
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    scales = np.loadtxt(os.path.join(obj_dir, "light_intensities.txt"))

    # Image order must match the rows of L, so use filenames.txt
    with open(os.path.join(obj_dir, "filenames.txt")) as f:
        names = [line.strip() for line in f if line.strip()]

    imgs = []
    for k, name in enumerate(names):
        img = cv2.imread(os.path.join(obj_dir, name), cv2.IMREAD_UNCHANGED)  # BGR, uint16
        if img is None:
            raise FileNotFoundError(os.path.join(obj_dir, name))
        img = img[..., ::-1].astype(np.float32) / np.iinfo(img.dtype).max    # RGB in [0,1]
        if normalize_intensity:
            img = img / scales[k].astype(np.float32)   # undo per-light source intensity
        imgs.append(img @ GRAY_WEIGHTS)                # grayscale (H, W)
    images = np.stack(imgs).astype(np.float32)

    mask = cv2.imread(os.path.join(obj_dir, "mask.png"), cv2.IMREAD_GRAYSCALE) > 0

    normal_gt = None
    gt_path = os.path.join(obj_dir, "Normal_gt.mat")
    if os.path.exists(gt_path):
        mat = loadmat(gt_path)
        key = [k for k in mat if not k.startswith("__")][0]   # variable name inside the .mat
        normal_gt = mat[key].astype(np.float32)

    return dict(images=images, L=L.astype(np.float32), mask=mask, normal_gt=normal_gt)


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
    rng = np.random.default_rng(seed)

    # Pixel grid on [-1, 1]; sphere of radius 0.9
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
    shading = normals @ L.T                              # (H, W, K)
    if clamp_shadows:
        shading = np.clip(shading, 0, None)
    images = albedo * shading.transpose(2, 0, 1)         # (K, H, W)

    if specular_ks > 0:
        # Phong specular term: reflection vector r = 2(n.l)n - l, only its z-component is needed
        ndotl = normals @ L.T
        r_z = 2 * ndotl * normals[..., 2:3] - L[:, 2][None, None, :]
        spec = specular_ks * np.clip(r_z, 0, None) ** shininess * (ndotl > 0)
        images = images + spec.transpose(2, 0, 1)
    images = images + rng.normal(0, noise_std, images.shape)
    images = images * inside                             # background = 0

    return dict(images=images.astype(np.float32), L=L.astype(np.float32), mask=inside,
                normal_gt=normals.astype(np.float32), depth_gt=depth_gt.astype(np.float32))