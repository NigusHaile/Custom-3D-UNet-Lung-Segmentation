"""Measure the anatomical direction of the hidden-test axes from the anatomy itself.

    python scripts/check_orientation.py

The hidden-test release gives the voxel spacing (pixdim.npy) but not the axis directions, and the
headers of its NIfTI copy leave them unset (check_nifti_orientation.py). They are
measured with landmarks, each first checked on the 36 training patients, whose directions are
known from DICOM (LPS; in (Z, Y, X): Y grows toward posterior, Z index 0 is inferior, X grows
toward the patient's left):

  posterior  the vertebral column lies behind the lungs: centroid of bone (HU > 200) between the
             two lungs, compared with the lung centroid along Y.                 training: 36/36
  superior   the trachea is an air column between the lungs in the upper chest: centroid of
             non-lung air (HU < -900) in the central band, compared with the middle of the lung
             extent along Z.                                                       training: 36/36
  left       the heart lies left of the midline: soft tissue (0-150 HU) between the lungs at
             30-55 % of the lung height above the base. Indicative only.          training: 31/36

The left-right direction cannot be fixed reliably this way; see scripts/flip_sensitivity.py for how
much it matters (validation Dice changes by < 0.001 when the input is mirrored left-right).

For the hidden test the lung masks are the predicted ones, read in the release layout (X, Y, Z)
without any flip. Output: results/orientation_check.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_io import list_cases, load_npz_case  # noqa: E402


def directions(ct, lungs):
    """ct, lungs: (Z, Y, X). Which end of Y is posterior, of Z superior, of X the patient's left."""
    zs = np.nonzero(lungs.any(axis=(1, 2)))[0]
    lo, hi = zs.min(), zs.max()
    n = hi - lo
    _, ly, lx = np.nonzero(lungs)
    xc, w = (lx.min() + lx.max()) / 2, lx.max() - lx.min()
    yb = slice(ly.min(), ly.max() + 1)

    # posterior: bone between the lungs (vertebral bodies) in the middle third of the lung height
    mid = slice(lo + n // 3, hi - n // 3 + 1)
    _, my, mx = np.nonzero(lungs[mid])
    x_med = np.median(mx)
    x0, x1 = int(np.median(mx[mx < x_med])), int(np.median(mx[mx >= x_med]))   # centres of the two lungs
    by = np.nonzero(ct[mid][:, yb, x0:x1] > 200)[1] + ly.min()
    post_score = (by.mean() - my.mean()) / (ly.max() - ly.min())
    posterior = "high Y" if post_score > 0 else "low Y"

    # superior: trachea = air outside the lungs in the central band
    band = slice(int(xc - 0.12 * w), int(xc + 0.12 * w))
    air = (ct[lo:hi + 1, yb, band] < -900) & (lungs[lo:hi + 1, yb, band] == 0)
    za = np.nonzero(air)[0] + lo
    sup_score = (za.mean() - (lo + hi) / 2) / n
    superior = "high Z" if sup_score > 0 else "low Z"

    # left (indicative): heart between the lungs, above the liver dome
    a, b = (lo + int(0.30 * n), lo + int(0.55 * n)) if superior == "high Z" else (hi - int(0.55 * n), hi - int(0.30 * n))
    sub, ls = ct[a:b, yb, lx.min():lx.max()], lungs[a:b, yb, lx.min():lx.max()]
    sx = np.nonzero((sub > 0) & (sub < 150) & (ls == 0))[2] + lx.min()
    left_score = (sx.mean() - xc) / w
    left = "high X" if left_score > 0 else "low X"
    return {"posterior_at": posterior, "posterior_score": round(float(post_score), 3),
            "superior_at": superior, "superior_score": round(float(sup_score), 3),
            "left_at_indicative": left, "left_score": round(float(left_score), 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-dir", default=str(ROOT / "dataset" / "lctsc_npz"))
    parser.add_argument("--hidden-dir", default=str(ROOT / "dataset" / "hidden_test_dataset"))
    parser.add_argument("--out", default=str(ROOT / "results" / "orientation_check.csv"))
    args = parser.parse_args()

    rows = []
    for case_id, path in list_cases(args.train_dir):
        if "-Train-" in case_id:
            case = load_npz_case(path)
            rows.append({"set": "train (DICOM, LPS, as (Z,Y,X))", "case_id": case_id,
                         **directions(case.ct, case.mask)})
    for mask_path in sorted(Path(args.hidden_dir).glob("*/lung_mask.npy")):
        ct = np.load(mask_path.parent / "ct.npy", mmap_mode="r")            # release layout (X, Y, Z)
        mask = np.load(mask_path)
        rows.append({"set": "hidden (release read as (Z,Y,X), no flip)", "case_id": mask_path.parent.name,
                     **directions(np.transpose(ct, (2, 1, 0)), np.transpose(mask, (2, 1, 0)))})

    table = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    for name, group in table.groupby("set", sort=False):
        print(f"\n{name}: {len(group)} patients")
        for col in ["posterior_at", "superior_at", "left_at_indicative"]:
            print(f"  {col:20s} {group[col].value_counts().to_dict()}")
    print(f"\nper patient: {args.out}")


if __name__ == "__main__":
    main()
