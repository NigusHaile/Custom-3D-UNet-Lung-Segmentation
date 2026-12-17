"""Predict lung masks for the hidden test set.

    python src/inference.py --test-dir <folder> [--run experiments/E4_cr3d_unet] [--axis-order YXZ]
                             [--spacing SZ SY SX] [--out-dir submission]

Each <patient>/ct.npy gets a lung_mask.npy with the same shape and axis order (uint8, 0/1).
Uses the threshold and post-processing frozen by validate.py and refuses to run if the
checkpoint changed since. Spacing comes from <patient>/meta.json or --spacing, never from
the array shape. After writing, every mask is reloaded and checked, and ct.npy is checked
to be unchanged. Reports go to <run>/hidden_test_inference/.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import load_test_ct, sha256
from model import load_checkpoint
from preprocessing import PreprocessingConfig, check_hu, postprocess, preprocess, scores_to_original, to_delivered
from sliding_window import predict_scores
from utils import EXPERIMENTS_DIR, PROJECT_ROOT, get_device, project_path, save_json, setup_logging
from visualization import plot_triplanar

log = logging.getLogger("inference")

DEFAULT_TEST_DIR = PROJECT_ROOT / "dataset" / "hidden_test_prepared"


def find_test_cases(test_dir):
    return sorted(p for p in Path(test_dir).iterdir() if p.is_dir() and (p / "ct.npy").exists())


def verify_submission(test_dir, out_dir, ct_hashes, fname="lung_mask.npy"):
    """Reload every mask and check shape, dtype, values and that ct.npy is unchanged."""
    rows = []
    for case_dir in find_test_cases(test_dir):
        ct = np.load(case_dir / "ct.npy", mmap_mode="r")
        path = Path(out_dir) / case_dir.name / fname
        row = {"case_id": case_dir.name, "exists": path.exists()}
        if path.exists():
            mask = np.load(path)
            row.update(shape_ok=mask.shape == ct.shape, dtype=str(mask.dtype),
                       binary=bool(set(np.unique(mask).tolist()) <= {0, 1}), n_fg=int(mask.sum()))
        row["ct_unchanged"] = sha256(case_dir / "ct.npy") == ct_hashes.get(case_dir.name)
        rows.append(row)
    report = pd.DataFrame(rows)
    ok = (report.exists.all() and report.get("shape_ok", pd.Series([False])).all() and report.binary.all()
          and (report.dtype == "uint8").all() and report.ct_unchanged.all())
    if not ok:
        raise AssertionError(f"submission check failed:\n{report}")
    return report


def best_validated_run():
    """Run with the highest validation mean Dice."""
    runs = []
    for cfg in EXPERIMENTS_DIR.glob("*/inference_config.json"):
        summary = cfg.parent / "validation" / "summary.json"
        if summary.exists():
            runs.append((json.loads(summary.read_text())["mean_dice"], cfg.parent))
    if not runs:
        raise SystemExit(f"no validated run in {EXPERIMENTS_DIR}. Run train.py and validate.py first, "
                         "or pass --run.")
    dice, run = max(runs)
    print(f"using {run.name} (validation Dice {dice:.4f})")
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Hidden-test inference")
    parser.add_argument("--test-dir", default=str(DEFAULT_TEST_DIR))
    parser.add_argument("--run", help="run folder (default: best validated run)")
    parser.add_argument("--out-dir", help="where to write the masks (default: next to ct.npy)")
    parser.add_argument("--axis-order", help="axis order of ct.npy if meta.json lacks it, e.g. YXZ")
    parser.add_argument("--spacing", type=float, nargs=3, metavar=("SZ", "SY", "SX"),
                        help="voxel spacing in mm if meta.json lacks it")
    parser.add_argument("--fname", default="lung_mask.npy")
    parser.add_argument("--qc", type=int, default=5, help="number of QC figures")
    args = parser.parse_args(argv)

    test_dir = project_path(args.test_dir)
    if not test_dir.is_dir():
        raise SystemExit(f"test folder not found: {test_dir}")
    cases = find_test_cases(test_dir)
    if not cases:
        raise SystemExit(f"no <patient>/ct.npy in {test_dir}")
    out_dir = project_path(args.out_dir) if args.out_dir else test_dir
    run = project_path(args.run) if args.run else best_validated_run()
    report_dir = run / "hidden_test_inference"
    setup_logging(report_dir / "inference.log")

    frozen = json.loads((run / "inference_config.json").read_text())
    ckpt_path = run / "best.pt"  # next to inference_config.json; the hash below identifies it
    if sha256(ckpt_path) != frozen["checkpoint_sha256"]:
        raise RuntimeError("checkpoint changed after validation")
    device = get_device()
    model, _ = load_checkpoint(ckpt_path, device)
    prep = PreprocessingConfig.from_config(frozen["preprocessing"])
    patch_shape, overlap = tuple(frozen["patch_size"]), frozen["overlap"]
    threshold, mode = frozen["threshold"], frozen["postprocess"]
    log.info("threshold %.2f, postprocess %s", threshold, mode)

    ct_hashes = {d.name: sha256(d / "ct.npy") for d in cases}
    rows = []
    for i, case_dir in enumerate(cases):
        case = load_test_ct(case_dir, args.axis_order, tuple(args.spacing) if args.spacing else None)
        if args.axis_order and case.source_axes != args.axis_order.upper():
            raise ValueError(f"{case.case_id}: meta.json says {case.source_axes}, --axis-order says {args.axis_order}")
        hu_issues = check_hu(case.ct, case.case_id)
        model_ct, _, geo = preprocess(case, prep)
        scores = scores_to_original(predict_scores(model, model_ct, patch_shape, overlap, device, device == "cuda"),
                                    geo)
        mask = postprocess(scores >= threshold, mode)
        out = to_delivered(mask, geo)

        (out_dir / case.case_id).mkdir(parents=True, exist_ok=True)
        np.save(out_dir / case.case_id / args.fname, out)
        (report_dir / "geometry").mkdir(parents=True, exist_ok=True)
        (report_dir / "geometry" / f"{case.case_id}.json").write_text(geo.to_json())

        n = int(out.sum())
        ml = n * float(np.prod(case.spacing)) / 1000
        flags = (["empty mask"] if n == 0 else []) + ([f"lung volume {ml:.0f} mL"] if not 1000 <= ml <= 10000 else [])
        rows.append({"case_id": case.case_id, "delivered_shape": str(case.source_shape), "axes": case.source_axes,
                     "spacing_zyx": str(case.spacing), "lung_voxels": n, "lung_ml": ml,
                     "hu_issues": "; ".join(hu_issues), "flags": "; ".join(flags), "notes": "; ".join(case.notes)})
        log.info("%s %s: %d lung voxels %s", case.case_id, case.source_shape, n, "; ".join(flags))
        if i < args.qc:
            plot_triplanar(case.ct, case.spacing, report_dir / "qc" / f"{case.case_id}.png", case.case_id,
                           prediction=mask)

    pd.DataFrame(rows).to_csv(report_dir / "inference_report.csv", index=False)
    verify_submission(test_dir, out_dir, ct_hashes, args.fname).to_csv(
        report_dir / "submission_verification.csv", index=False)
    save_json({"n_patients": len(cases), "threshold": threshold, "postprocess": mode},
              report_dir / "submission_summary.json")
    log.info("%d masks written and checked", len(cases))


if __name__ == "__main__":
    main()
