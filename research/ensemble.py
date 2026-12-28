"""Probability-averaging ensemble of runs trained on the same 27 patients (scores from the cache).

    python research/ensemble.py --runs E4_cr3d_unet R00_baseline_seed43 R01_cosine --checkpoint last.pt --name ENS3
"""
import argparse

import numpy as np

from common import DEV_SPLIT, HELDOUT, OUT_DIR, ROOT, evaluate_scores, model_scores, summarize, track, write_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--checkpoint", default="last.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--body", action="store_true")
    a = ap.parse_args()
    for set_name, ids in (("dev_val", DEV_SPLIT["val"]), ("heldout", HELDOUT)):
        all_scores = [model_scores(ROOT / "experiments" / r, ids, checkpoint=a.checkpoint)[0] for r in a.runs]
        mean = {c: np.mean([s[c] for s in all_scores], axis=0) for c in ids}
        rows = evaluate_scores(mean, ids, body=a.body)
        variant = "t0.5_none" + ("_body" if a.body else "") + "_ov0.5"
        write_rows(rows, OUT_DIR / "per_patient" / f"{a.name}__{a.checkpoint[:-3]}__{set_name}__{variant}.csv")
        s = summarize(rows)
        track({"id": a.name, "run": "+".join(a.runs), "checkpoint": a.checkpoint, "set": set_name, "n": len(ids),
               "variant": variant, "hypothesis": "probability-averaging ensemble", **s})
        print(set_name, round(s["dice_mean"], 4), "min", round(s["dice_min"], 4), "hd95", round(s["hd95_mm_mean"], 2))


if __name__ == "__main__":
    main()
