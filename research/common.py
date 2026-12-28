"""Shared helpers for the post-submission research experiments.

Nothing here changes the submitted pipeline in src/. Outputs go to results/research/ and
score caches to dataset/research_scores/ (ignored by git). Hidden-test data is never read.

Evaluation protocol (see research/README.md):
    development split   27 LCTSC-Train train / 9 LCTSC-Train val (dataset/split_holdout_seed42.json)
    held-out evaluation 24 LCTSC-Test patients, never used to train or to pick a checkpoint
                        for any research model.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_cached_cases  # noqa: E402
from metrics import binary_dice, surface_distances  # noqa: E402
from model import load_checkpoint  # noqa: E402
from preprocessing import postprocess, scores_to_original, to_slices  # noqa: E402
from sliding_window import sliding_window_logits  # noqa: E402

CACHE_DIR = ROOT / "dataset" / "cache"
SCORE_DIR = ROOT / "dataset" / "research_scores"
OUT_DIR = ROOT / "results" / "research"
TRACKER = OUT_DIR / "experiment_tracker.csv"
HELDOUT = sorted(p.name for p in CACHE_DIR.iterdir() if p.name.startswith("LCTSC-Test-"))
DEV_SPLIT = json.loads((ROOT / "dataset" / "split_holdout_seed42.json").read_text())


def forbid_hidden(case_ids):
    bad = [c for c in case_ids if not c.startswith("LCTSC-")]
    if bad:
        raise RuntimeError(f"research code must not touch non-LCTSC cases: {bad}")


# ---------------------------------------------------------------- prediction
@torch.no_grad()
def predict_logits(model, volume, patch, overlap=0.5, tta=False, device="cuda", batch_size=2):
    """Logits on the model grid; tta averages the logits of the identity and the L-R flip."""
    out = sliding_window_logits(model, volume, patch, overlap, device, device.startswith("cuda"), batch_size)
    if tta:
        flipped = sliding_window_logits(model, np.ascontiguousarray(volume[:, :, ::-1]), patch, overlap, device,
                                        device.startswith("cuda"), batch_size)
        out = 0.5 * (out + flipped[:, :, ::-1])
    return out


def run_cache_dir(run, checkpoint="best.pt"):
    """The preprocessing cache a run was trained on (same folder name under this copy's dataset/)."""
    ckpt = torch.load(Path(run) / checkpoint, map_location="cpu", weights_only=False)
    return ROOT / "dataset" / Path(ckpt["cfg"]["data"]["cache_dir"]).name


def model_scores(run, case_ids, tag="", checkpoint="best.pt", overlap=0.5, tta=False, transform=None,
                 cache=True, device="cuda"):
    """Probability maps on the model grid for `case_ids`, cached as float16 npy.

    transform(case_id, model_ct, geometry) -> model_ct lets the robustness benchmark perturb the input."""
    forbid_hidden(case_ids)
    run = Path(run)
    key = f"{run.name}__{Path(checkpoint).stem}__ov{overlap}{'__tta' if tta else ''}{'__' + tag if tag else ''}"
    out_dir = SCORE_DIR / key
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ckpt, patch = None, None, None
    scores, seconds = {}, []
    for case_id in case_ids:
        f = out_dir / f"{case_id}.npy"
        if cache and f.exists():
            scores[case_id] = np.load(f).astype(np.float32)
            continue
        if model is None:
            model, ckpt = load_checkpoint(run / checkpoint, device)
            patch = tuple(ckpt["cfg"]["train"]["patch_size"])
        case = load_cached_cases(run_cache_dir(run, checkpoint), [case_id])[case_id]
        x = case["model_ct"]
        if transform is not None:
            x = transform(case_id, x, case["geometry"])
        torch.cuda.synchronize() if device.startswith("cuda") else None
        t0 = time.time()
        logits = predict_logits(model, x, patch, overlap, tta, device)
        torch.cuda.synchronize() if device.startswith("cuda") else None
        seconds.append(time.time() - t0)
        s = (1 / (1 + np.exp(-logits))).astype(np.float32)
        if cache:
            np.save(f, s.astype(np.float16))
        scores[case_id] = s
    return scores, (float(np.mean(seconds)) if seconds else None)


# ---------------------------------------------------------------- metrics
def body_mask(ct_hu, threshold=-500.0):
    """Filled body (largest component above `threshold`, holes filled per slice), original grid."""
    body = ct_hu > threshold
    body = ndi.binary_opening(body, structure=np.ones((1, 3, 3), bool), iterations=2)
    labels, n = ndi.label(body)
    if n == 0:
        return np.ones_like(body)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    body = labels == sizes.argmax()
    for z in range(body.shape[0]):
        body[z] = ndi.binary_fill_holes(body[z])
    return body


def full_metrics(pred, ref, spacing, tolerances=(1.0, 2.0)):
    pred, ref = pred.astype(bool), ref.astype(bool)
    tp, fp, fn = int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum())
    voxel_ml = float(np.prod(spacing)) / 1000
    m = {"dice": binary_dice(pred, ref), "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
         "recall": tp / (tp + fn) if tp + fn else 1.0, "precision": tp / (tp + fp) if tp + fp else 1.0,
         "fp_ml": fp * voxel_ml, "fn_ml": fn * voxel_ml, "vol_ref_ml": int(ref.sum()) * voxel_ml,
         "rel_vol_err": (int(pred.sum()) - int(ref.sum())) / max(1, int(ref.sum()))}
    # surface metrics: pred->ref and ref->pred surface-voxel distances
    p_s = pred & ~ndi.binary_erosion(pred) if pred.any() else None
    if p_s is None or not ref.any():
        m.update(hd95_mm=np.nan, assd_mm=np.nan, **{f"nsd_{t:g}mm": 0.0 for t in tolerances})
        return m
    d = surface_distances(pred, ref, spacing)
    m["hd95_mm"] = float(np.percentile(d, 95))
    m["hd100_mm"] = float(d.max())
    m["assd_mm"] = float(d.mean())
    for t in tolerances:
        m[f"nsd_{t:g}mm"] = float((d <= t).mean())
    m["n_components"] = int(ndi.label(pred)[1])
    return m


def evaluate_scores(scores, case_ids, threshold=0.5, mode="none", body=False, keep_masks=False, cache_dir=CACHE_DIR):
    """Metrics per patient on the original grid (masks and spacing from the run's cache)."""
    rows, masks = [], {}
    for case_id in case_ids:
        case = load_cached_cases(cache_dir, [case_id])[case_id]
        geo = case["geometry"]
        prob = scores_to_original(scores[case_id], geo)
        pred = postprocess(prob >= threshold, mode).astype(bool)
        if body:
            lo, hi = geo.window
            ct = scores_to_original(case["model_ct"], geo) * (hi - lo) + lo  # windowed CT, original grid
            ct[~np.pad(np.ones([b - a for a, b in geo.crop], bool),
                       [(a, n - b) for (a, b), n in zip(geo.crop, geo.original_shape)])] = -1000
            pred &= body_mask(ct)
        rows.append({"case_id": case_id, "site": case_id.split("-")[2], **full_metrics(pred, case["original_mask"],
                                                                                        geo.original_spacing)})
        if keep_masks:
            masks[case_id] = pred
    return (rows, masks) if keep_masks else rows


# ---------------------------------------------------------------- statistics
def paired(base, cand, n=10000, seed=0):
    base, cand = np.asarray(base, float), np.asarray(cand, float)
    d = cand - base
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "n": int(len(d))}


def ci(values, n=10000, seed=0):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(rows, prefix=""):
    keys = ["dice", "iou", "hd95_mm", "assd_mm", "nsd_1mm", "nsd_2mm", "fp_ml", "fn_ml", "rel_vol_err"]
    s = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        s[f"{prefix}{k}_mean"] = float(np.nanmean(v))
    dice = np.array([r["dice"] for r in rows])
    lo, hi = ci(dice)
    s.update({f"{prefix}dice_median": float(np.median(dice)), f"{prefix}dice_min": float(dice.min()),
              f"{prefix}dice_sd": float(dice.std(ddof=1)), f"{prefix}dice_ci_lo": lo, f"{prefix}dice_ci_hi": hi,
              f"{prefix}hd95_median": float(np.nanmedian([r["hd95_mm"] for r in rows])),
              f"{prefix}worst_case": rows[int(dice.argmin())]["case_id"]})
    return s


def write_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def track(entry):
    """Append one experiment to results/research/experiment_tracker.csv (and .jsonl, all keys kept)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entry = {"time": time.strftime("%Y-%m-%d %H:%M"), **entry}
    with open(OUT_DIR / "experiment_tracker.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    rows = [json.loads(line) for line in open(OUT_DIR / "experiment_tracker.jsonl")]
    write_rows(rows, TRACKER)
