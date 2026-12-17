"""Reading cases from disk.

Training cases are the .npz files written by build_npz_from_dicom.py (course format):
`image` in HU with axes (Y, X, Z), `pixel_dim` = (sx, sy, sz) in mm, one uint8 mask per ROI.
Hidden-test cases are <patient>/ct.npy; their axis order and spacing come from a meta.json
in the patient folder or from the command line, never from the array shape.

Inside the package every volume is stored as (Z, Y, X) and spacing as (sz, sy, sx).
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

CANONICAL = "ZYX"


def axes_permutation(source, target=CANONICAL):
    source, target = source.upper(), target.upper()
    if len(source) != 3 or sorted(source) != sorted(target):
        raise ValueError(f"invalid axis order {source!r}")
    return tuple(source.index(axis) for axis in target)


def to_canonical(array, source_axes):
    return np.ascontiguousarray(np.transpose(array, axes_permutation(source_axes)))


def from_canonical(array, target_axes):
    return np.ascontiguousarray(np.transpose(array, axes_permutation(CANONICAL, target_axes)))


def spacing_to_canonical(spacing, source_axes):
    return tuple(float(spacing[i]) for i in axes_permutation(source_axes))


@dataclass
class CaseData:
    case_id: str
    ct: np.ndarray                        # HU, (Z, Y, X)
    spacing: Optional[Tuple[float, ...]]  # (sz, sy, sx) mm
    source_axes: str                      # axis order of the file, e.g. "YXZ"
    source_shape: Tuple[int, ...]         # shape of the array in the file
    mask: Optional[np.ndarray] = None     # lungs, uint8 {0,1}, (Z, Y, X)
    roi_names: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def lung_mask(rois):
    """Union of the left and right lung ROIs."""
    names = {re.sub(r"[\s\-]+", "_", name.lower()): name for name in rois}
    if "lung_l" not in names or "lung_r" not in names:
        raise KeyError(f"Lung_L / Lung_R not found among {sorted(rois)}")
    return ((rois[names["lung_l"]] > 0) | (rois[names["lung_r"]] > 0)).astype(np.uint8)


def load_npz_case(path, need_mask=True):
    path = Path(path)
    with np.load(path) as archive:
        image = archive["image"]
        sx, sy, sz = (float(v) for v in archive["pixel_dim"][:3])
        rois = {key: archive[key] for key in archive.files if key not in ("image", "pixel_dim")}
    mask = to_canonical(lung_mask(rois), "YXZ") if need_mask else None
    return CaseData(path.stem, to_canonical(image.astype(np.float32), "YXZ"), (sz, sy, sx), "YXZ",
                    tuple(image.shape), mask, sorted(rois))


def list_cases(data_dir):
    return [(p.stem, p) for p in sorted(Path(data_dir).glob("*.npz"))]


def read_spacing(meta, axis_order):
    """Spacing (sz, sy, sx) from a meta.json dict. `pixel_dim` is SimpleITK order (sx, sy, sz)."""
    if "pixel_dim" in meta:
        return spacing_to_canonical(meta["pixel_dim"], meta.get("spacing_order", "XYZ"))
    if "spacing" in meta:
        return spacing_to_canonical(meta["spacing"], meta.get("spacing_order", axis_order))
    return None


def load_test_ct(case_dir, axis_order=None, spacing=None):
    """Load <case_dir>/ct.npy (CT only)."""
    case_dir = Path(case_dir)
    ct = np.load(case_dir / "ct.npy")
    if ct.ndim != 3:
        raise ValueError(f"{case_dir.name}: expected a 3-D array, got {ct.shape}")
    meta_path = case_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    axes = (meta.get("axis_order") or axis_order or "").upper()
    if not axes:
        raise ValueError(f"{case_dir.name}: axis order unknown, add it to meta.json or pass --axis-order")
    spacing = spacing or read_spacing(meta, axes)
    notes = [f"metadata: {meta_path.name if meta else 'none'}"]
    return CaseData(case_dir.name, to_canonical(ct.astype(np.float32), axes), spacing, axes, tuple(ct.shape),
                    notes=notes)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ct_fingerprint(ct):
    """Hash of a subsampled, quantised CT, used to spot the same patient stored twice."""
    nz, ny, nx = ct.shape
    small = ct[::max(1, nz // 16), ::max(1, ny // 32), ::max(1, nx // 32)]
    quantised = np.round(np.clip(small, -1024, 3000) / 50).astype(np.int16)
    return hashlib.md5(quantised.tobytes() + str(ct.shape).encode()).hexdigest()
