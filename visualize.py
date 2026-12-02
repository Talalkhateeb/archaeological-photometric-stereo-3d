"""Visualisation helpers."""
import numpy as np
import matplotlib.pyplot as plt


def normals_to_rgb(N, mask=None):
    """Map normal components from [-1, 1] to RGB [0, 1]; background black."""
    rgb = np.clip((N + 1) / 2, 0, 1)
    if mask is not None:
        rgb = rgb * mask[..., None]
    return rgb


def show_normals(n_est, n_gt, err_map, mask, title="", vmax=20, save_path=None):
    """Estimated normals | ground-truth normals | angular error map (degrees)."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(normals_to_rgb(n_est, mask)); ax[0].set_title("Estimated normals")
    ax[1].imshow(normals_to_rgb(n_gt, mask));  ax[1].set_title("Ground-truth normals")
    im = ax[2].imshow(np.ma.masked_where(~mask, err_map), cmap="jet", vmin=0, vmax=vmax)
    ax[2].set_title("Angular error (deg)")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.suptitle(title,y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def show_inputs(images, n=6):
    """First n input images, to inspect lighting variation."""
    fig, ax = plt.subplots(1, n, figsize=(3 * n, 3))
    for i in range(n):
        ax[i].imshow(images[i], cmap="gray"); ax[i].axis("off"); ax[i].set_title(f"#{i + 1}")
    plt.tight_layout()
    plt.show()