"""Visualisation helpers."""
import numpy as np
import matplotlib.pyplot as plt


def normals_to_rgb(N, mask=None):
    """Map normal components from [-1, 1] to RGB [0, 1]; background black."""
    rgb = np.clip((np.asarray(N, dtype=np.float64) + 1.0) / 2.0, 0.0, 1.0)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        rgb = rgb * m[..., None]
    return rgb


def show_normals(n_est, n_gt, err_map, mask, title="", vmax=20, save_path=None, show=None):
    """Estimated normals | ground-truth normals | angular error map (degrees)."""
    mask = np.asarray(mask, dtype=bool)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(normals_to_rgb(n_est, mask))
    ax[0].set_title("Estimated normals")
    ax[1].imshow(normals_to_rgb(n_gt, mask))
    ax[1].set_title("Ground-truth normals")
    im = ax[2].imshow(np.ma.masked_where(~mask, err_map), cmap="jet", vmin=0, vmax=vmax)
    ax[2].set_title("Angular error (deg)")
    fig.colorbar(im, ax=ax[2], fraction=0.046, extend="max")
    for a in ax:
        a.axis("off")
    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show is None:
        show = save_path is None
    if show:
        plt.show()
    return fig


def show_inputs(images, n=6, show=True):
    """First n input images, to inspect lighting variation."""
    n = min(int(n), len(images))
    if n <= 0:
        raise ValueError("images must be non-empty and n must be >= 1")
    fig, ax = plt.subplots(1, n, figsize=(3 * n, 3))
    axes = np.atleast_1d(ax)
    for i in range(n):
        axes[i].imshow(images[i], cmap="gray")
        axes[i].axis("off")
        axes[i].set_title(f"#{i + 1}")
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def show_depth(z_est, mask, z_gt=None, title="Depth", stride=3, z_scale=0.35, save_path=None):
    """Display 2D depth map and balanced 3D surface view (with optional GT error)."""
    mask = np.asarray(mask, dtype=bool)
    stride = max(1, int(stride))
    H, W = mask.shape

    # Mask outside pixels so silhouette edges do not drop sharply to 0 or -inf.
    z_plot = np.where(mask, z_est, np.nan).astype(np.float64)
    valid = np.isfinite(z_plot)
    if np.any(valid):
        z_plot = z_plot - np.nanmean(z_plot)
        vmin, vmax = np.nanpercentile(z_plot[valid], [2, 98])
        if vmax - vmin < 1e-6:
            vmin, vmax = vmin - 0.5, vmax + 0.5
    else:
        vmin, vmax = -1.0, 1.0

    n_cols = 3 if z_gt is not None else 2
    fig = plt.figure(figsize=(5.5 * n_cols, 4.5))
    fig.suptitle(title)

    # Left panel: 2D depth map
    ax1 = fig.add_subplot(1, n_cols, 1)
    im = ax1.imshow(z_plot, cmap="viridis", vmin=vmin, vmax=vmax)
    ax1.set_title("Depth map")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Middle panel (optional): absolute depth error vs ground truth
    if z_gt is not None:
        z_gt_plot = np.where(mask, z_gt, np.nan).astype(np.float64)
        valid_both = valid & np.isfinite(z_gt_plot)
        err = np.full_like(z_plot, np.nan)
        if np.any(valid_both):
            diff = z_plot - (z_gt_plot - np.nanmean(z_gt_plot[valid_both]))
            err[valid_both] = np.abs(diff[valid_both])
        ax_err = fig.add_subplot(1, n_cols, 2)
        im_e = ax_err.imshow(err, cmap="magma")
        ax_err.set_title("|Depth error| (px)")
        fig.colorbar(im_e, ax=ax_err, fraction=0.046, pad=0.04)

    # Right panel: balanced 3D surface view
    ax2 = fig.add_subplot(1, n_cols, n_cols, projection="3d")
    yy, xx = np.mgrid[0:H:stride, 0:W:stride]
    zz = z_plot[::stride, ::stride]
    if np.any(np.isfinite(zz)):
        # Normalize z strictly for 3D display aspect balance.
        span = max(vmax - vmin, 1e-6)
        zz_norm = (zz / span) * (max(H, W) * z_scale)
        ax2.plot_surface(xx, yy, zz_norm, cmap="viridis", linewidth=0, antialiased=True)
    ax2.set_title("3D view")
    ax2.view_init(elev=35, azim=-60)
    ax2.set_box_aspect((W, H, max(H, W) * z_scale))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
