"""Dice per patient, surface distances and bootstrap statistics.

Dice is computed once per patient on the full volume and averaged over patients.
One mask empty -> 0, both empty -> 1.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wilcoxon


def binary_dice(pred, ref):
    pred, ref = pred.astype(bool), ref.astype(bool)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {ref.shape}")
    n_pred, n_ref = int(pred.sum()), int(ref.sum())
    if n_pred == 0 and n_ref == 0:
        return 1.0
    if n_pred == 0 or n_ref == 0:
        return 0.0
    return 2.0 * int((pred & ref).sum()) / (n_pred + n_ref)


def mean_patient_dice(values):
    values = np.asarray(list(values), float)
    if values.size == 0:
        raise ValueError("no patients")
    return float(values.mean())


def surface_distances(pred, ref, spacing):
    """Distances (mm) between the two surfaces, both directions. None if a mask is empty."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    if not pred.any() or not ref.any():
        return None
    nz = np.nonzero(pred | ref)
    box = tuple(slice(max(0, int(i.min()) - 2), int(i.max()) + 3) for i in nz)
    pred, ref = pred[box], ref[box]
    pred_surf = pred & ~ndi.binary_erosion(pred)
    ref_surf = ref & ~ndi.binary_erosion(ref)
    to_ref = ndi.distance_transform_edt(~ref_surf, sampling=spacing)
    to_pred = ndi.distance_transform_edt(~pred_surf, sampling=spacing)
    return np.concatenate([to_ref[pred_surf], to_pred[ref_surf]])


def segmentation_metrics(pred, ref, spacing=None, surface=True):
    pred, ref = pred.astype(bool), ref.astype(bool)
    tp = int((pred & ref).sum())
    fp = int((pred & ~ref).sum())
    fn = int((~pred & ref).sum())
    m = {"dice": binary_dice(pred, ref),
         "sensitivity": tp / (tp + fn) if tp + fn else 1.0,
         "precision": tp / (tp + fp) if tp + fp else float(fn == 0),
         "tp": tp, "fp": fp, "fn": fn}
    if spacing is not None:
        voxel_ml = float(np.prod(spacing)) / 1000
        m["vol_pred_ml"] = int(pred.sum()) * voxel_ml
        m["vol_ref_ml"] = int(ref.sum()) * voxel_ml
    if surface:
        d = surface_distances(pred, ref, spacing if spacing is not None else (1, 1, 1))
        m["hd95_mm"] = float(np.percentile(d, 95)) if d is not None else float("nan")
        m["assd_mm"] = float(d.mean()) if d is not None else float("nan")
    return m


def bootstrap_ci(values, n_resamples=10000, alpha=0.05, seed=0):
    """95 % CI of the mean, resampling patients."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_resamples, len(values)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_test(baseline, candidate, n_resamples=10000, seed=0):
    """Mean difference candidate - baseline on the same patients, bootstrap CI and p-values."""
    baseline, candidate = np.asarray(baseline, float), np.asarray(candidate, float)
    diff = candidate - baseline
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_resamples, len(diff)))].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    result = {"mean_diff": float(diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
              "p_boot": float(min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean())))}
    if np.any(diff != 0):
        result["p_wilcoxon"] = float(wilcoxon(baseline, candidate).pvalue)
    return result
