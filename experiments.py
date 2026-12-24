"""Final experiments -> every figure/table used in the report is written to results/."""
import os
import json
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt

from data_loader import make_sphere, load_diligent
from photometric import estimate_normals_ls, estimate_normals_threshold, estimate_normals_irls
from integrate import normals_to_gradients, frankot_chellappa, poisson
from metrics import angular_error, depth_error, summarize
from visualize import show_depth

os.makedirs("results", exist_ok=True)
DATA_DIR = "data/pmsData"
OBJECTS = ["ball", "bear", "buddha", "cat", "cow", "goblet", "harvest", "pot1", "pot2", "reading"]
METHODS = {
    "LS": estimate_normals_ls,
    "Threshold": estimate_normals_threshold,
    "IRLS-Huber": lambda i, L, m: estimate_normals_irls(i, L, m, loss="huber"),
    "IRLS-Cauchy": lambda i, L, m: estimate_normals_irls(i, L, m, loss="cauchy"),
}


def core(mask, k=9):
    """Erode mask to exclude grazing silhouette boundary pixels."""
    kernel = np.ones((k, k), dtype=np.uint8)
    return cv2.erode(np.asarray(mask, dtype=np.uint8), kernel) > 0


# ---------- A. synthetic sweeps: noise / specular strength / number of lights ----------
def sphere_eval(**kw):
    d = make_sphere(**kw)
    c = core(d["mask"])
    out = {}
    for name, f in METHODS.items():
        n, _ = f(d["images"], d["L"], d["mask"])
        ang = summarize(angular_error(n, d["normal_gt"]), c)["mean"]
        z = poisson(*normals_to_gradients(n, d["mask"]), d["mask"])
        out[name] = (ang, depth_error(z, d["depth_gt"], c)["rmse"])
    return out


def sphere_eval_avg(seeds=range(5), **kw):
    rs = [sphere_eval(seed=s, **kw) for s in seeds]
    return {m: tuple(float(np.mean([r[m][i] for r in rs])) for i in (0, 1)) for m in METHODS}


def sweeps():
    base = dict(K=24, noise_std=0.01, specular_ks=2.0, shininess=30)
    grid = {
        "noise_std": [0, 0.005, 0.01, 0.02, 0.05],
        "specular_ks": [0, 1, 2, 4, 8, 12, 24],
        "K": [4, 6, 8, 12, 24, 48],
    }
    res = {p: {v: sphere_eval_avg(**{**base, p: v}) for v in vals} for p, vals in grid.items()}
    with open("results/synthetic_sweeps.json", "w", encoding="utf-8") as f:
        json.dump({p: {str(v): r for v, r in rs.items()} for p, rs in res.items()}, f, indent=1)

    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    for j, (p, rs) in enumerate(res.items()):
        xs = list(rs)
        for m in METHODS:
            for i in range(2):
                ax[i, j].plot(xs, [rs[x][m][i] for x in xs], marker="o", label=m)
        ax[1, j].set_xlabel(p)
        ax[0, j].set_title(f"Effect of {p}")
        ax[0, j].grid(alpha=0.3)
        ax[1, j].grid(alpha=0.3)
    ax[0, 0].set_ylabel("Normal error (deg)")
    ax[1, 0].set_ylabel("Depth RMSE (px)")
    ax[0, 0].legend()
    plt.tight_layout()
    plt.savefig("results/synthetic_sweeps.png", dpi=150)
    plt.close(fig)


# ---------- B. normals x integration (depth MAE / RMSE / time) ----------
def integration_table(seeds=range(5)):
    rows = {}
    for nn in ["LS", "IRLS-Cauchy"]:
        for iname, g in {"Frankot-Chellappa": frankot_chellappa, "Poisson": poisson}.items():
            maes, rmses, times = [], [], []
            for s in seeds:
                d = make_sphere(noise_std=0.01, specular_ks=2.0, shininess=30, seed=s)
                c = core(d["mask"])
                n, _ = METHODS[nn](d["images"], d["L"], d["mask"])
                p, q = normals_to_gradients(n, d["mask"])
                t0 = time.perf_counter()
                z = g(p, q, d["mask"])
                times.append(time.perf_counter() - t0)
                err = depth_error(z, d["depth_gt"], c)
                maes.append(err["mae"])
                rmses.append(err["rmse"])
            key = f"{nn} + {iname}"
            rows[key] = {
                "mae": float(np.mean(maes)),
                "rmse": float(np.mean(rmses)),
                "time_s": float(np.mean(times)),
            }
            print(f"{nn:12s} {iname:18s}", {k: round(v, 3) for k, v in rows[key].items()})
    with open("results/integration_comparison.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


# ---------- C. DiLiGenT: all objects, all methods ----------
def diligent_all():
    res = {}
    for o in OBJECTS:
        d = load_diligent(os.path.join(DATA_DIR, f"{o}PNG"))
        res[o] = {}
        for nm, f in METHODS.items():
            t0 = time.perf_counter()
            n, _ = f(d["images"], d["L"], d["mask"])
            dt = time.perf_counter() - t0
            s = summarize(angular_error(n, d["normal_gt"]), d["mask"])
            res[o][nm] = (s["mean"], s["median"], dt)
    with open("results/diligent_comparison.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    x, w = np.arange(len(OBJECTS)), 0.2
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, m in enumerate(METHODS):
        ax.bar(x + (i - 1.5) * w, [res[o][m][0] for o in OBJECTS], w, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(OBJECTS)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylabel("Mean angular error (deg)")
    ax.set_title("DiLiGenT: LS vs robust estimation")
    plt.tight_layout()
    plt.savefig("results/diligent_comparison.png", dpi=150)
    plt.close(fig)
    for m in METHODS:
        print(f"{m:12s} avg = {np.mean([res[o][m][0] for o in OBJECTS]):.2f}")


# ---------- D. failure cases: where robust estimation does NOT help ----------
def failure_cases(objs=("harvest", "cow")):
    if not objs:
        raise ValueError("objs must be non-empty")
    fig, ax = plt.subplots(len(objs), 3, figsize=(15, 4.5 * len(objs)))
    ax = np.atleast_2d(ax)
    for r, o in enumerate(objs):
        d = load_diligent(os.path.join(DATA_DIR, f"{o}PNG"))
        im0 = d["images"][0]
        ax[r, 0].imshow(im0, cmap="gray", vmax=np.percentile(im0[d["mask"]], 99))
        ax[r, 0].set_title(f"{o} (sample input)")
        im = None
        for c, nm in enumerate(["LS", "IRLS-Cauchy"], start=1):
            n, _ = METHODS[nm](d["images"], d["L"], d["mask"])
            e = angular_error(n, d["normal_gt"])
            im = ax[r, c].imshow(np.ma.masked_where(~d["mask"], e), cmap="jet", vmin=0, vmax=45)
            ax[r, c].set_title(f"{nm}: mean {summarize(e, d['mask'])['mean']:.1f} deg")
        if im is not None:
            fig.colorbar(im, ax=ax[r, :], fraction=0.02, extend="max")
    for a in ax.ravel():
        a.axis("off")
    plt.savefig("results/failure_cases.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- E. real-data depth reconstruction (3D view) ----------
def real_depth(obj="pot2", pad=8):
    d = load_diligent(os.path.join(DATA_DIR, f"{obj}PNG"))
    H, W = d["mask"].shape
    ys, xs = np.nonzero(d["mask"])
    if ys.size == 0:
        raise ValueError(f"Empty mask for object '{obj}'")
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + 1 + pad, H)
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + 1 + pad, W)
    imgs, m = d["images"][:, y0:y1, x0:x1], d["mask"][y0:y1, x0:x1]
    n, _ = estimate_normals_irls(imgs, d["L"], m, loss="cauchy")
    z = poisson(*normals_to_gradients(n, m), m)
    fig = show_depth(z, m, title=f"{obj}: IRLS-Cauchy + Poisson", save_path=f"results/{obj}_depth.png")
    plt.close(fig)

def real_depth_all():
    for o in OBJECTS:
        real_depth(o)
        print(f"[saved] results/{o}_depth.png")


if __name__ == "__main__":
    for step in (sweeps, integration_table, diligent_all, failure_cases, real_depth_all):
        t0 = time.perf_counter()
        step()
        print(f"[done] {step.__name__} ({time.perf_counter() - t0:.1f}s)")