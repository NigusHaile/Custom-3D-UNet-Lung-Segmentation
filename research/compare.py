"""Paired per-patient comparison of two evaluations (same patients), bootstrap 95 % CI of the mean difference.

    python research/compare.py E4_cr3d_unet__best__heldout__t0.5_none_ov0.5 R01_cosine__last__heldout__t0.5_none_ov0.5
"""
import sys

import pandas as pd

from common import OUT_DIR, paired

METRICS = ["dice", "nsd_1mm", "nsd_2mm", "hd95_mm", "assd_mm", "fp_ml", "fn_ml", "rel_vol_err"]


def compare(base, cand, metrics=METRICS):
    b = pd.read_csv(OUT_DIR / "per_patient" / f"{base}.csv").set_index("case_id")
    c = pd.read_csv(OUT_DIR / "per_patient" / f"{cand}.csv").set_index("case_id").loc[b.index]
    out = []
    for m in metrics:
        p = paired(b[m], c[m])
        out.append({"metric": m, "base": b[m].mean(), "cand": c[m].mean(), **p,
                    "base_min" if m == "dice" else "_": b[m].min() if m == "dice" else None,
                    "cand_min" if m == "dice" else "__": c[m].min() if m == "dice" else None})
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = compare(sys.argv[1], sys.argv[2])
    cols = ["metric", "base", "cand", "delta", "ci_lo", "ci_hi", "wins", "losses"]
    print(f"{sys.argv[1]}  ->  {sys.argv[2]}")
    print(df[cols].round(4).to_string(index=False))
