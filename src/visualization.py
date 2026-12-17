"""Figures. Everything is saved to disk."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LUNG_WINDOW = (-1000, 400)


def views(volume, center):
    z, y, x = center
    return [volume[z], volume[:, y, :], volume[:, :, x]]


def aspects(spacing):
    """Pixel aspect of the axial, coronal and sagittal views."""
    sz, sy, sx = spacing if spacing is not None else (1, 1, 1)
    return [sy / sx, sz / sx, sz / sy]


def mask_center(mask, shape=None):
    """Median voxel of the mask, or the centre of `shape` if the mask is empty."""
    if mask is not None and mask.any():
        return [int(np.median(i)) for i in np.nonzero(mask)]
    return [n // 2 for n in (shape if shape is not None else mask.shape)]


def save(fig, path, dpi=110):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_triplanar(ct, spacing, path, title="", reference=None, prediction=None, center=None, window=LUNG_WINDOW):
    """Three orthogonal views. Reference contour green, prediction red dashed;
    false positives filled red, false negatives blue."""
    if center is None:
        center = mask_center(reference if reference is not None else prediction, ct.shape)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    refs = views(reference, center) if reference is not None else [None] * 3
    preds = views(prediction, center) if prediction is not None else [None] * 3
    names = [f"axial z={center[0]}", f"coronal y={center[1]}", f"sagittal x={center[2]}"]
    origins = ["upper", "lower", "lower"]  # z = 0 is the most inferior slice: draw the head at the top
    for ax, img, ref, pred, name, aspect, origin in zip(axes, views(ct, center), refs, preds, names,
                                                        aspects(spacing), origins):
        ax.imshow(img, cmap="gray", vmin=window[0], vmax=window[1], aspect=aspect, origin=origin,
                  interpolation="nearest")
        if ref is not None and pred is not None:
            err = np.zeros(img.shape + (4,))
            err[(pred > 0) & (ref == 0)] = (1, 0, 0, 0.45)
            err[(pred == 0) & (ref > 0)] = (0, 0.4, 1, 0.45)
            ax.imshow(err, aspect=aspect, origin=origin, interpolation="nearest")
        if ref is not None and ref.any():
            ax.contour(ref, levels=[0.5], colors="lime", linewidths=0.9)
        if pred is not None and pred.any():
            ax.contour(pred, levels=[0.5], colors="red", linewidths=0.9, linestyles="--")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title + "   [green: reference, red dashed: prediction, red: FP, blue: FN]", fontsize=10)
    save(fig, path)


def plot_augmentation_examples(examples, spacing, path):
    """examples: list of (title, image, mask) on the model grid. Axial and coronal view each."""
    fig, axes = plt.subplots(2, len(examples), figsize=(3.2 * len(examples), 6.4))
    ax_aspect, cor_aspect, _ = aspects(spacing)
    for col, (title, image, mask) in enumerate(examples):
        z, y = image.shape[0] // 2, image.shape[1] // 2
        for row, (img, m, aspect) in enumerate([(image[z], mask[z], ax_aspect), (image[:, y], mask[:, y], cor_aspect)]):
            ax = axes[row, col]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect=aspect, origin="lower" if row else "upper")
            if m.any():
                ax.contour(m, levels=[0.5], colors="lime", linewidths=0.8)
            ax.axis("off")
            if row == 0:
                ax.set_title(title, fontsize=9)
    save(fig, path)


def plot_dice_distribution(dice_by_run, path, title="Per-patient Dice (validation)"):
    names = list(dice_by_run)
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(names), 4.5))
    ax.boxplot([dice_by_run[n] for n in names], showmeans=True, widths=0.5)
    rng = np.random.default_rng(0)
    for i, name in enumerate(names, 1):
        values = np.asarray(dice_by_run[name])
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=18, alpha=0.8, zorder=3)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=20)
    ax.set_ylabel("Dice per patient")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    save(fig, path, dpi=120)


def plot_training_curves(history, path):
    def series(key):
        return list(zip(*[(r["epoch"], r[key]) for r in history if r.get(key) is not None]))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
    ax1.plot(*series("train_loss"), label="train (patches)")
    if series("val_loss"):
        ax1.plot(*series("val_loss"), "o-", label="val (full volumes)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.legend()
    ax1.grid(alpha=.3)
    if series("val_dice"):
        ax2.plot(*series("val_dice"), "o-", color="C2", label="val Dice")
    ax2.plot(*series("train_soft_dice"), color="C0", alpha=.6, label="train soft Dice")
    ax2.set_xlabel("epoch")
    ax2.legend()
    ax2.grid(alpha=.3)
    ax3.semilogy(*series("lr"))
    ax3.set_title("learning rate")
    ax3.set_xlabel("epoch")
    save(fig, path)


def plot_3d_surface(mask, spacing, path, title="", reference=None, step=2):
    """Marching-cubes surface, in-plane downsampled by `step`."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage.measure import marching_cubes

    panels = [("prediction", mask)] + ([("reference", reference)] if reference is not None else [])
    fig = plt.figure(figsize=(6 * len(panels), 6))
    for i, (name, m) in enumerate(panels, 1):
        ax = fig.add_subplot(1, len(panels), i, projection="3d")
        small = m[:, ::step, ::step].astype(np.float32)
        if not small.any():
            ax.set_title(f"{name}: empty")
            continue
        voxel = (spacing[0], spacing[1] * step, spacing[2] * step)
        verts, faces, _, _ = marching_cubes(np.pad(small, 1), 0.5, spacing=voxel, step_size=2)
        ax.add_collection3d(Poly3DCollection(verts[faces][:, :, ::-1], alpha=0.35,
                                             facecolor="C0" if i == 1 else "C2", edgecolor="none"))
        ez, ey, ex = (n * s for n, s in zip(small.shape, voxel))
        ax.set_xlim(0, ex)
        ax.set_ylim(0, ey)
        ax.set_zlim(0, ez)
        ax.set_box_aspect((ex, ey, ez))
        ax.view_init(elev=10, azim=-90)
        ax.set_title(name)
    fig.suptitle(title)
    save(fig, path, dpi=100)


def plot_reliability_diagram(scores, labels, path, n_bins=15):
    """Returns the expected calibration error."""
    bins = np.clip(np.digitize(scores, np.linspace(0, 1, n_bins + 1)) - 1, 0, n_bins - 1)
    mean_score, frac, count = [], [], []
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            mean_score.append(scores[sel].mean())
            frac.append(labels[sel].mean())
            count.append(sel.sum())
    count = np.asarray(count, float)
    ece = float(np.sum(count / count.sum() * np.abs(np.asarray(frac) - np.asarray(mean_score))))
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(mean_score, frac, "o-")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("fraction of lung voxels")
    ax.set_title(f"Reliability (val), ECE={ece:.4f}")
    save(fig, path)
    return ece
