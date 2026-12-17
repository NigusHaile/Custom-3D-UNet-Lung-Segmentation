"""Do the NIfTI copies of the hidden test (CT.nii.gz) tell the axis directions of ct.npy?

    python scripts/check_nifti_orientation.py

Reads the orientation codes straight from each NIfTI header (qform_code and sform_code; both 0 = directions
unknown) and checks that the voxels equal ct.npy index by index. The header is read directly because libraries
such as SimpleITK and nibabel silently fill in a default orientation when both codes are 0.
Output: results/nifti_orientation.csv.
"""
import argparse
import gzip
import struct
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DTYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}


def read_nifti(path):
    """(array indexed (i, j, k), voxel size, qform_code, sform_code) of a single-file NIfTI-1 image."""
    with gzip.open(path) as f:
        data = f.read()
    end = "<" if struct.unpack("<i", data[:4])[0] == 348 else ">"
    shape = struct.unpack(end + "8h", data[40:56])[1:4]
    datatype = struct.unpack(end + "h", data[70:72])[0]
    pixdim = struct.unpack(end + "8f", data[76:108])[1:4]
    offset, slope, inter = struct.unpack(end + "3f", data[108:120])
    qform, sform = struct.unpack(end + "2h", data[252:256])
    array = np.frombuffer(data, end + DTYPES[datatype], int(np.prod(shape)), int(offset)).reshape(shape, order="F")
    if np.isfinite(slope) and slope != 0:
        array = array * float(slope) + float(inter)
    return array, pixdim, qform, sform


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nifti-dir", default=str(ROOT / "dataset" / "hidden_test_nifti"))
    parser.add_argument("--hidden-dir", default=str(ROOT / "dataset" / "hidden_test_dataset"))
    parser.add_argument("--out", default=str(ROOT / "results" / "nifti_orientation.csv"))
    args = parser.parse_args()
    rows = []
    for path in sorted(Path(args.nifti_dir).glob("*/CT.nii.gz")):
        hidden = Path(args.hidden_dir) / path.parent.name
        array, pixdim, qform, sform = read_nifti(path)
        ct = np.load(hidden / "ct.npy", mmap_mode="r")
        rows.append({"case_id": path.parent.name, "qform_code": qform, "sform_code": sform,
                     "directions_known": qform > 0 or sform > 0,
                     "same_voxels_as_ct_npy": array.shape == ct.shape and bool(np.array_equal(array, ct)),
                     "same_spacing_as_pixdim_npy": bool(np.allclose(pixdim, np.load(hidden / "pixdim.npy"), atol=1e-4))})
    if not rows:
        raise SystemExit(f"no <patient>/CT.nii.gz in {args.nifti_dir}")
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
