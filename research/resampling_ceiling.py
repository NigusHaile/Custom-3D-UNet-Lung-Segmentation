"""Upper bound set by the working grid: ground truth -> grid -> back to the original grid.

A model that is perfect on the working grid still loses this much. Two ways to put the mask
on the coarse grid are compared: nearest (what the cache does) and trilinear + 0.5 (area-aware).
The return trip is always trilinear on the 0/1 map followed by 0.5, as in inference.

    python research/resampling_ceiling.py
"""
import numpy as np
import torch
import torch.nn.functional as F

from common import CACHE_DIR, HELDOUT, DEV_SPLIT, OUT_DIR, full_metrics, write_rows
from dataset import load_cached_cases
from preprocessing import to_slices

GRIDS = [(2.5, 1.5, 1.5), (2.5, 1.25, 1.25), (2.5, 1.0, 1.0), (2.0, 1.5, 1.5), (3.0, 1.5, 1.5), (3.0, 2.0, 2.0)]


def interp(x, size, mode):
    t = torch.from_numpy(np.ascontiguousarray(x, np.float32))[None, None].cuda()
    t = F.interpolate(t, size=size, mode="trilinear" if mode == "linear" else "nearest-exact",
                      align_corners=False if mode == "linear" else None)
    return t[0, 0].cpu().numpy()


def main():
    rows = []
    for case_id in DEV_SPLIT["val"] + HELDOUT:
        case = load_cached_cases(CACHE_DIR, [case_id])[case_id]
        geo, ref = case["geometry"], case["original_mask"].astype(bool)
        crop = ref[to_slices(geo.crop)]
        sp = geo.original_spacing
        for grid in GRIDS:
            size = [max(1, int(round(n * s / g))) for n, s, g in zip(crop.shape, sp, grid)]
            for down in ("nearest", "linear"):
                small = interp(crop, size, down)
                if down == "linear":
                    small = (small >= 0.5).astype(np.float32)
                back = interp(small, list(crop.shape), "linear") >= 0.5
                full = np.zeros_like(ref)
                full[to_slices(geo.crop)] = back
                m = full_metrics(full, ref, sp)
                rows.append({"case_id": case_id, "orig_spacing": "x".join(f"{s:.3g}" for s in sp),
                             "grid": "x".join(f"{g:g}" for g in grid), "down": down,
                             "voxels_M": float(np.prod(size)) / 1e6, **{k: m[k] for k in
                                                                         ("dice", "hd95_mm", "assd_mm", "nsd_1mm")}})
        print(case_id, "done", flush=True)
    write_rows(rows, OUT_DIR / "resampling_ceiling_per_patient.csv")
    import pandas as pd
    df = pd.DataFrame(rows)
    df["set"] = np.where(df.case_id.str.contains("Test"), "heldout", "dev_val")
    summ = df.groupby(["grid", "down"]).agg(dice_mean=("dice", "mean"), dice_min=("dice", "min"),
                                            nsd1_mean=("nsd_1mm", "mean"), assd_mean=("assd_mm", "mean"),
                                            voxels_M=("voxels_M", "mean")).reset_index()
    summ.to_csv(OUT_DIR / "resampling_ceiling_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
