"""Robustness benchmark: controlled perturbations of the held-out CTs, applied on the model grid.

The cache stores CT windowed to [-1000, 300] HU and scaled to [0, 1], so HU shifts and contrast
changes are applied to the windowed values (an approximation near the window edges).

    python research/robustness.py --runs E4_cr3d_unet R01_cosine --checkpoint last.pt
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from common import (HELDOUT, OUT_DIR, ROOT, evaluate_scores, model_scores, paired, run_cache_dir, summarize, track,
                    write_rows)

HU_RANGE = 1300.0


def noise(sigma_hu):
    def f(case_id, x, geo):
        rng = np.random.default_rng(abs(hash(case_id)) % 2**32)
        return np.clip(x + rng.standard_normal(x.shape, dtype=np.float32) * sigma_hu / HU_RANGE, 0, 1)
    return f


def blur(sigma_mm):
    def f(case_id, x, geo):
        return ndi.gaussian_filter(x, [sigma_mm / s for s in geo.target_spacing]).astype(np.float32)
    return f


def shift(hu):
    return lambda case_id, x, geo: np.clip(x + hu / HU_RANGE, 0, 1).astype(np.float32)


def contrast(factor, centre_hu=-500.0):
    c = (centre_hu + 1000) / HU_RANGE
    return lambda case_id, x, geo: np.clip(c + (x - c) * factor, 0, 1).astype(np.float32)


def thick_slices(factor):
    """Average `factor` neighbouring slices (thicker slices), then interpolate back."""
    def f(case_id, x, geo):
        t = torch.from_numpy(x)[None, None]
        small = F.avg_pool3d(t, (factor, 1, 1), ceil_mode=True)
        return F.interpolate(small, size=x.shape, mode="trilinear", align_corners=False)[0, 0].numpy()
    return f


PERTURBATIONS = {"noise25": noise(25), "noise50": noise(50), "blur1mm": blur(1.0), "blur2mm": blur(2.0),
                 "shift+50": shift(50), "shift-50": shift(-50), "contrast0.85": contrast(0.85),
                 "contrast1.15": contrast(1.15), "thick2x": thick_slices(2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for run in a.runs:
        clean, _ = model_scores(ROOT / "experiments" / run, HELDOUT, checkpoint=a.checkpoint)
        cache_dir = run_cache_dir(ROOT / "experiments" / run, a.checkpoint)
        base = evaluate_scores(clean, HELDOUT, cache_dir=cache_dir)
        for name, fn in PERTURBATIONS.items():
            if a.only and name not in a.only:
                continue
            s, _ = model_scores(ROOT / "experiments" / run, HELDOUT, tag=f"robust_{name}", checkpoint=a.checkpoint,
                                transform=fn)
            rows = evaluate_scores(s, HELDOUT, cache_dir=cache_dir)
            write_rows(rows, OUT_DIR / "robustness" / f"{run}__{a.checkpoint[:-3]}__{name}.csv")
            p = paired([r["dice"] for r in base], [r["dice"] for r in rows])
            entry = {"id": f"ROB_{name}", "run": run, "checkpoint": a.checkpoint, "set": "heldout_perturbed",
                     "variant": name, "n": len(rows), "delta_vs_clean": p["delta"], "delta_ci_lo": p["ci_lo"],
                     "delta_ci_hi": p["ci_hi"], **summarize(rows)}
            track(entry)
            print(run, name, f"dice {entry['dice_mean']:.4f} (delta {p['delta']:+.4f} [{p['ci_lo']:+.4f}, {p['ci_hi']:+.4f}])"
                  f" min {entry['dice_min']:.4f}", flush=True)


if __name__ == "__main__":
    main()
