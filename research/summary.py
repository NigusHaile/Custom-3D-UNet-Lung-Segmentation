"""Summary table of the training experiments -> results/research/summary.md and summary.csv.

Each run is compared, paired on the 24 held-out patients, with its reference: R00 and R01 with E4
(both checkpoints at their final epoch), R02 and R03 with R01.

    python research/summary.py
"""
import json

import pandas as pd

from common import OUT_DIR, ROOT, paired

V = "t0.5_none_ov0.5"
RUNS = [  # run, hypothesis, reference run
    ("E1_plain_unet", "baseline: plain U-Net", None),
    ("E4_cr3d_unet", "baseline: residual + SE + deep supervision (submitted architecture)", None),
    ("R00_baseline_seed43", "E4 with another seed: seed-to-seed variance", "E4_cr3d_unet"),
    ("R01_cosine", "cosine LR decay stabilises training and improves accuracy", "E4_cr3d_unet"),
    ("R03_appearance_aug", "HU/contrast/blur/thick-slice augmentation improves robustness", "R01_cosine"),
    ("R02_grid1mm", "a 1.0 mm in-plane grid improves boundary accuracy", "R01_cosine"),
    ("R04_cosine_60ep", "the model underfits: twice the training budget helps", "R01_cosine"),
    ("ENS3", "ensemble of E4 + R00 + R01 (same 27 patients, probabilities averaged)", "E4_cr3d_unet"),
]


def per_patient(run, ckpt, s):
    f = OUT_DIR / "per_patient" / f"{run}__{ckpt}__{s}__{V}.csv"
    return pd.read_csv(f).set_index("case_id") if f.exists() else None


def main():
    rows = []
    for run, hyp, ref in RUNS:
        for ckpt in ("last", "best"):
            h = per_patient(run, ckpt, "heldout")
            if h is None:
                continue
            d = per_patient(run, ckpt, "dev_val")
            ts = ROOT / "experiments" / run / "train_summary.json"
            ts = json.loads(ts.read_text()) if ts.exists() else {}
            row = {"run": run, "checkpoint": f"{ckpt}.pt", "hypothesis": hyp,
                   "dev_val_dice": d.dice.mean() if d is not None else None,
                   "heldout_dice": h.dice.mean(), "heldout_min": h.dice.min(),
                   **{f"dice_{s}": h[h.site == s].dice.mean() for s in ("S1", "S2", "S3")},
                   "nsd_1mm": h.nsd_1mm.mean(), "hd95_mm": h.hd95_mm.mean(), "assd_mm": h.assd_mm.mean(),
                   "rel_vol_err": h.rel_vol_err.mean(), "train_min": ts.get("train_time_min"),
                   "peak_gpu_gb": ts.get("peak_gpu_gb"), "best_epoch": ts.get("best_epoch")}
            if ref:
                r = per_patient(ref, ckpt, "heldout")
                if r is not None:
                    p = paired(r.dice, h.loc[r.index].dice)
                    q = paired(r.nsd_1mm, h.loc[r.index].nsd_1mm)
                    row.update(reference=f"{ref} {ckpt}.pt", delta_dice=p["delta"], ci_lo=p["ci_lo"],
                               ci_hi=p["ci_hi"], wins_losses=f"{p['wins']}/{p['losses']}",
                               delta_nsd1=q["delta"])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "summary.csv", index=False)
    cols = ["run", "checkpoint", "dev_val_dice", "heldout_dice", "heldout_min", "dice_S1", "dice_S2", "dice_S3",
            "nsd_1mm", "hd95_mm", "delta_dice", "ci_lo", "ci_hi", "wins_losses", "train_min", "peak_gpu_gb"]
    cols = [c for c in cols if c in df]
    md = df[cols].to_markdown(index=False, floatfmt=".4f")
    (OUT_DIR / "summary.md").write_text("# Training experiments, held-out 24 LCTSC-Test patients\n\n" + md + "\n")
    print(md)


if __name__ == "__main__":
    main()
