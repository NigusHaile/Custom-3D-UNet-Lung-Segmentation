"""Compare validated runs on the same validation patients.

    python src/compare.py
    python src/compare.py --runs experiments/E1_plain_unet experiments/E4_cr3d_unet --baseline E1_plain_unet

Paired bootstrap and Wilcoxon test of every run against the baseline.
Output: results/experiment_comparison/.
"""
import argparse
import json

import pandas as pd

from metrics import bootstrap_ci, paired_bootstrap_test
from utils import EXPERIMENTS_DIR, project_path
from visualization import plot_dice_distribution

NEEDED = ("validation/per_patient_metrics.csv", "validation/summary.json", "train_summary.json")


def missing(run):
    return [f for f in NEEDED if not (run / f).exists()]


def find_runs(requested):
    if requested:
        runs = [project_path(r) for r in requested]
        bad = [f"{r} (missing {', '.join(missing(r))})" for r in runs if missing(r)]
        if bad:
            raise SystemExit("not trained and validated:\n  " + "\n  ".join(bad))
        return runs
    runs = [p for p in sorted(EXPERIMENTS_DIR.glob("*")) if p.is_dir() and not missing(p)]
    if len(runs) < 2:
        raise SystemExit(f"need at least 2 validated runs in {EXPERIMENTS_DIR}, found "
                         f"{', '.join(p.name for p in runs) or 'none'}")
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare validated runs")
    parser.add_argument("--runs", nargs="+")
    parser.add_argument("--baseline", help="run name (default: E1_plain_unet if present, else the first run)")
    parser.add_argument("--out", default="results/experiment_comparison")
    args = parser.parse_args(argv)

    runs = find_runs(args.runs)
    names = [r.name for r in runs]
    baseline = args.baseline or ("E1_plain_unet" if "E1_plain_unet" in names else names[0])
    if baseline not in names:
        raise SystemExit(f"baseline {baseline!r} not in {names}")
    out_dir = project_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("comparing:", ", ".join(names))

    metrics, rows = {}, []
    for run in runs:
        m = pd.read_csv(run / "validation" / "per_patient_metrics.csv").set_index("case_id").sort_index()
        val = json.loads((run / "validation" / "summary.json").read_text())
        train = json.loads((run / "train_summary.json").read_text())
        metrics[run.name] = m
        lo, hi = bootstrap_ci(m.dice.values)
        rows.append({"experiment": run.name, "params_M": train["parameters"] / 1e6, "best_epoch": train["best_epoch"],
                     "mean_dice": m.dice.mean(), "sd": m.dice.std(ddof=1), "min": m.dice.min(),
                     "ci95": f"{lo:.4f}-{hi:.4f}", "hd95_mm": m.hd95_mm.mean(), "assd_mm": m.assd_mm.mean(),
                     "threshold": val["threshold"], "postprocess": val["postprocess"]})

    patients = [set(m.index) for m in metrics.values()]
    if any(p != patients[0] for p in patients):
        raise SystemExit("runs were validated on different patients")
    base = metrics[baseline].dice
    for row in rows:
        if row["experiment"] != baseline:
            test = paired_bootstrap_test(base.values, metrics[row["experiment"]].dice.loc[base.index].values)
            row.update({f"vs_{baseline}_{k}": v for k, v in test.items()})

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "comparison.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    plot_dice_distribution({n: m.dice.values for n, m in metrics.items()}, out_dir / "dice_by_experiment.png",
                           "Per-patient validation Dice")


if __name__ == "__main__":
    main()
