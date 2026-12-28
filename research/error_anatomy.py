"""Where are the errors? Distance of each FP/FN voxel to the reference surface, and the
cranio-caudal position (apex / middle / base) of the errors.

    python research/error_anatomy.py --run E4_cr3d_unet --set heldout
"""
import argparse

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from common import CACHE_DIR, DEV_SPLIT, HELDOUT, OUT_DIR, model_scores
from dataset import load_cached_cases
from preprocessing import scores_to_original

BINS = [0, 1.01, 2.01, 3.51, 5.01, 10.01, 1e9]
LABELS = ["<=1mm", "1-2mm", "2-3.5mm", "3.5-5mm", "5-10mm", ">10mm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="E4_cr3d_unet")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--set", default="heldout")
    a = ap.parse_args()
    ids = HELDOUT if a.set == "heldout" else DEV_SPLIT["val"]
    scores, _ = model_scores(f"../experiments/{a.run}", ids, checkpoint=a.checkpoint)
    rows = []
    for case_id in ids:
        case = load_cached_cases(CACHE_DIR, [case_id])[case_id]
        geo, ref = case["geometry"], case["original_mask"].astype(bool)
        pred = scores_to_original(scores[case_id], geo) >= 0.5
        # distance (mm) to the reference boundary, for voxels outside (FP) and inside (FN) the reference
        d_out = ndi.distance_transform_edt(~ref, sampling=geo.original_spacing)
        d_in = ndi.distance_transform_edt(ref, sampling=geo.original_spacing)
        fp, fn = pred & ~ref, ~pred & ref
        z = np.nonzero(ref.any((1, 2)))[0]
        z0, z1 = z.min(), z.max() + 1
        zpos = (np.arange(ref.shape[0]) - z0) / max(1, z1 - z0)  # 0 = top of the stack in array order
        total_err = fp.sum() + fn.sum()
        row = {"case_id": case_id, "fp_vox": int(fp.sum()), "fn_vox": int(fn.sum()), "ref_vox": int(ref.sum())}
        for kind, err, dist in (("fp", fp, d_out), ("fn", fn, d_in)):
            hist = np.histogram(dist[err], BINS)[0]
            for lab, h in zip(LABELS, hist):
                row[f"{kind}_{lab}"] = h / max(1, total_err)
        # cranio-caudal thirds (slice order: z index 0 is cranial in LCTSC after transposition? measured below)
        per_z = (fp | fn).sum((1, 2))
        row["err_outside_ref_z"] = per_z[(np.arange(len(per_z)) < z0) | (np.arange(len(per_z)) >= z1)].sum() / max(1, total_err)
        for name, lo, hi in (("err_end_lo_10pct", -1, 0.1), ("err_mid", 0.1, 0.9), ("err_end_hi_10pct", 0.9, 2)):
            sel = (zpos >= lo) & (zpos < hi) & (np.arange(len(per_z)) >= z0) & (np.arange(len(per_z)) < z1)
            row[name] = per_z[sel].sum() / max(1, total_err)
        # the end with the larger lung cross-section is the base (diaphragm side)
        area = ref.sum((1, 2))
        row["low_z_is_base"] = bool(area[z0:z0 + (z1 - z0) // 5].sum() > area[z1 - (z1 - z0) // 5:z1].sum())
        rows.append(row)
        print(case_id, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"error_anatomy_{a.run}_{a.set}.csv", index=False)
    cols = [c for c in df.columns if c.startswith(("fp_<", "fp_1", "fp_2", "fp_3", "fp_5", "fp_>", "fn_<", "fn_1",
                                                   "fn_2", "fn_3", "fn_5", "fn_>", "err_"))]
    print((df[cols].mean() * 100).round(1).to_string())
    print("low z index is the base in", df.low_z_is_base.sum(), "of", len(df))


if __name__ == "__main__":
    main()
