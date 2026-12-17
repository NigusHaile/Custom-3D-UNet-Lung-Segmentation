"""Validate a trained run and freeze the inference settings.

    python src/validate.py --run experiments/E4_cr3d_unet
    python src/validate.py                 # every run in experiments/ with a best.pt

Predicts the validation patients, maps the scores back to the original grid and searches
threshold x post-processing. A setting other than (0.5, none) is kept only if it improves
the mean Dice by at least --min-gain. The result is written to <run>/inference_config.json;
metrics and figures go to <run>/validation/.
"""
import argparse
import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import load_npz_case, sha256
from dataset import load_cached_cases
from metrics import binary_dice, bootstrap_ci, segmentation_metrics
from model import load_checkpoint
from preprocessing import postprocess, scores_to_original, to_slices
from sliding_window import predict_scores
from utils import EXPERIMENTS_DIR, get_device, project_path, save_json, setup_logging, with_local_paths
from visualization import (mask_center, plot_3d_surface, plot_dice_distribution, plot_reliability_diagram,
                            plot_triplanar)

log = logging.getLogger("validate")


def grid_search(scores, cases, thresholds, modes, min_gain):
    """Returns (table, chosen row, default row, best row)."""
    rows = []
    for t, mode in itertools.product(thresholds, modes):
        dice = [binary_dice(postprocess(scores[c] >= t, mode), cases[c]["original_mask"]) for c in cases]
        rows.append({"threshold": t, "postprocess": mode, "mean_dice": float(np.mean(dice)),
                     "min_dice": float(np.min(dice))})
    grid = pd.DataFrame(rows).sort_values("mean_dice", ascending=False)
    default = grid[(grid.threshold == 0.5) & (grid.postprocess == "none")].iloc[0]
    best = grid.iloc[0]
    chosen = best if best.mean_dice - default.mean_dice >= min_gain else default
    return grid, chosen, default, best


def case_figures(cases, table, config, out_dir):
    """Overlays and 3-D renders for the worst, median and best patient."""
    ids = table.case_id.tolist()  # sorted by Dice
    dice = table.set_index("case_id").dice
    for label, case_id in {"worst": ids[0], "median": ids[len(ids) // 2], "best": ids[-1]}.items():
        case = cases[case_id]
        geo, pred, ref = case["geometry"], case["prediction"], case["original_mask"]
        npz = Path(config["data"]["train_dir"]) / f"{case_id}.npz"
        if npz.exists():
            ct = load_npz_case(npz, need_mask=False).ct
        else:  # windowed CT mapped back from the model grid
            lo, hi = geo.window
            ct = scores_to_original(case["model_ct"], geo) * (hi - lo) + lo
        spacing = geo.original_spacing
        title = f"{label}: {case_id}  Dice={dice[case_id]:.4f}"
        plot_triplanar(ct, spacing, out_dir / f"overlay_{label}_{case_id}.png", title, reference=ref, prediction=pred)
        z = int((pred != ref).sum((1, 2)).argmax())
        _, cy, cx = mask_center(ref)
        plot_triplanar(ct, spacing, out_dir / f"overlay_{label}_{case_id}_maxerror_slice.png",
                       f"{label}: {case_id}, slice with most errors (z={z})", reference=ref, prediction=pred,
                       center=(z, cy, cx))
        plot_3d_surface(pred, spacing, out_dir / f"render3d_{label}_{case_id}.png", title, reference=ref)


def calibration(cases, scores, out_dir, voxels_per_patient=200_000):
    """Reliability diagram on voxels sampled inside each body crop; returns the ECE."""
    rng = np.random.default_rng(0)
    all_scores, all_labels = [], []
    for case_id, case in cases.items():
        crop = to_slices(case["geometry"].crop)
        s, y = scores[case_id][crop].ravel(), case["original_mask"][crop].ravel()
        idx = rng.choice(s.size, min(voxels_per_patient, s.size), replace=False)
        all_scores.append(s[idx])
        all_labels.append(y[idx])
    return plot_reliability_diagram(np.concatenate(all_scores), np.concatenate(all_labels).astype(float),
                                    out_dir / "reliability_diagram.png")


def validate_run(run_dir, min_gain=0.002, figures=True):
    out_dir = run_dir / "validation"
    setup_logging(out_dir / "validate.log")
    device = get_device()
    model, ckpt = load_checkpoint(run_dir / "best.pt", device)
    config = with_local_paths(ckpt["cfg"])
    inf = config["inference"]
    patch_shape = tuple(config["train"]["patch_size"])
    overlap = inf.get("overlap", 0.5)
    amp = device == "cuda" and config["train"].get("amp", True)
    val_ids = ckpt["split"]["val"]
    cases = load_cached_cases(Path(config["data"]["cache_dir"]), val_ids)
    log.info("validating %d patients, checkpoint epoch %d", len(cases), ckpt["epoch"])

    scores = {c: scores_to_original(predict_scores(model, case["model_ct"], patch_shape, overlap, device, amp),
                                    case["geometry"]) for c, case in cases.items()}

    grid, chosen, default, best = grid_search(scores, cases, inf.get("threshold_grid", [0.3, 0.4, 0.5, 0.6, 0.7]),
                                              inf.get("postprocess_grid", ["none", "lcc", "lcc_fill"]), min_gain)
    grid.to_csv(out_dir / "threshold_postproc_grid.csv", index=False)
    log.info("default (0.5, none): %.4f | best (%.2f, %s): %.4f -> using (%.2f, %s)", default.mean_dice,
             best.threshold, best.postprocess, best.mean_dice, chosen.threshold, chosen.postprocess)
    threshold, mode = float(chosen.threshold), str(chosen.postprocess)
    save_json({"checkpoint": "best.pt", "checkpoint_sha256": sha256(run_dir / "best.pt"),
               "checkpoint_epoch": ckpt["epoch"], "threshold": threshold, "postprocess": mode, "overlap": overlap,
               "patch_size": list(patch_shape), "preprocessing": config["preprocessing"],
               "selected_on": "validation patients only: " + ",".join(val_ids), "min_gain_rule": min_gain},
              run_dir / "inference_config.json")

    rows = []
    for case_id in val_ids:
        case = cases[case_id]
        case["prediction"] = postprocess(scores[case_id] >= threshold, mode)
        rows.append({"case_id": case_id, **segmentation_metrics(case["prediction"], case["original_mask"],
                                                                case["geometry"].original_spacing)})
    table = pd.DataFrame(rows).sort_values("dice")
    table.to_csv(out_dir / "per_patient_metrics.csv", index=False)
    dice = table.dice.values
    lo, hi = bootstrap_ci(dice)
    summary = {"n_patients": len(dice), "mean_dice": float(dice.mean()),
               "sd_dice": float(dice.std(ddof=1)) if len(dice) > 1 else 0.0,
               "median_dice": float(np.median(dice)), "min_dice": float(dice.min()), "max_dice": float(dice.max()),
               "bootstrap95_ci": [lo, hi], "threshold": threshold, "postprocess": mode,
               "mean_hd95_mm": float(np.nanmean(table.hd95_mm)), "mean_assd_mm": float(np.nanmean(table.assd_mm)),
               "mean_sensitivity": float(table.sensitivity.mean()), "mean_precision": float(table.precision.mean())}
    save_json(summary, out_dir / "summary.json")
    log.info("mean patient Dice %.4f ± %.4f (min %.4f, max %.4f, 95%% CI %.4f-%.4f)",
             summary["mean_dice"], summary["sd_dice"], summary["min_dice"], summary["max_dice"], lo, hi)
    log.info("\n%s", table[["case_id", "dice", "sensitivity", "precision", "hd95_mm", "assd_mm"]].to_string(index=False))

    if figures:
        plot_dice_distribution({config.get("name", "model"): dice}, out_dir / "dice_distribution.png")
        case_figures(cases, table, config, out_dir)
        summary["voxel_ece"] = calibration(cases, scores, out_dir)
        save_json(summary, out_dir / "summary.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate trained runs")
    parser.add_argument("--run", help="run folder with best.pt (default: all runs in experiments/)")
    parser.add_argument("--min-gain", type=float, default=0.002)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    if args.run:
        runs = [project_path(args.run)]
        if not (runs[0] / "best.pt").exists():
            raise SystemExit(f"{runs[0]} has no best.pt")
    else:
        runs = sorted(p.parent for p in EXPERIMENTS_DIR.glob("*/best.pt"))
        if not runs:
            raise SystemExit(f"no run with best.pt in {EXPERIMENTS_DIR}; train one first")
    for run in runs:
        print(f"=== {run.name} ===")
        validate_run(run, args.min_gain, not args.no_figures)


if __name__ == "__main__":
    main()
