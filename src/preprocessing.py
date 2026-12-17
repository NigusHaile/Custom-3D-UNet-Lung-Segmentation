"""CT preprocessing and its inverse.

Forward (CT only, so it also runs on the hidden test):
    1. transpose to (Z, Y, X)
    2. crop to the body bounding box in Y/X (HU threshold, never cropped in Z)
    3. resample to the target spacing (trilinear for CT, nearest for masks)
    4. clip to the HU window [L, U] and scale to [0, 1]
    5. zero-pad to a multiple of 16 and at least the patch size

Inverse for a predicted score map: unpad, resample back to the crop, paste into a zero
volume of the original shape, threshold, transpose back. Every step is stored in a
GeometryRecord. Resampling uses align_corners=False in both directions.
"""
import json
import logging
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from data_io import from_canonical

log = logging.getLogger(__name__)


def check_hu(ct, case_id=""):
    """Warn if the values do not look like Hounsfield units."""
    issues = []
    p1, p99 = np.percentile(ct[::2, ::4, ::4], [1, 99])
    if not np.isfinite(ct).all():
        issues.append("non-finite values")
    if ct.min() >= -0.5 and ct.max() <= 1.5:
        issues.append("values in [0, 1], data look already normalised")
    if p1 > -500:
        issues.append(f"1st percentile {p1:.0f} HU > -500 (no air?)")
    if p99 < 0:
        issues.append(f"99th percentile {p99:.0f} HU < 0 (no soft tissue?)")
    for issue in issues:
        log.warning("%s: %s", case_id, issue)
    return issues


def window(ct, lower, upper):
    return ((np.clip(ct, lower, upper) - lower) / (upper - lower)).astype(np.float32)


def body_bbox(ct, spacing, threshold=-500.0, margin_mm=15.0):
    """Y/X bounding box of the largest connected component above `threshold` HU, plus a margin."""
    nz, ny, nx = ct.shape
    full = ((0, nz), (0, ny), (0, nx))
    body = ct[:, ::2, ::2] > threshold  # half resolution in-plane is enough here
    body = ndi.binary_opening(body, structure=np.ones((1, 3, 3), bool), iterations=2)  # detach the table
    labels, n = ndi.label(body)
    if n == 0:
        log.warning("no body found, not cropping")
        return full
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    if sizes[largest] < 0.02 * body.size:
        log.warning("body component too small, not cropping")
        return full
    _, ys, xs = np.nonzero(labels == largest)
    my, mx = int(np.ceil(margin_mm / spacing[1])), int(np.ceil(margin_mm / spacing[2]))
    return ((0, nz),
            (max(0, 2 * int(ys.min()) - my), min(ny, 2 * int(ys.max()) + 2 + my)),
            (max(0, 2 * int(xs.min()) - mx), min(nx, 2 * int(xs.max()) + 2 + mx)))


def to_slices(box):
    return tuple(slice(a, b) for a, b in box)


def resample(volume, shape, mode):
    """Resample to `shape`; mode "linear" for CT and scores, "nearest" for masks."""
    shape = tuple(int(s) for s in shape)
    if volume.shape == shape:
        return volume.copy()
    t = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))[None, None]
    if mode == "linear":
        t = F.interpolate(t, size=shape, mode="trilinear", align_corners=False)
    else:
        t = F.interpolate(t, size=shape, mode="nearest-exact")
    return t[0, 0].numpy()


@dataclass
class GeometryRecord:
    # field names are stored in dataset/cache/<case>/geometry.json
    case_id: str
    source_axes: str
    source_shape: Tuple[int, int, int]
    original_shape: Tuple[int, int, int]      # (Z, Y, X)
    original_spacing: Optional[Tuple[float, float, float]]
    crop: Tuple[Tuple[int, int], ...]         # [start, stop) per axis
    target_spacing: Optional[Tuple[float, float, float]]
    resampled_shape: Tuple[int, int, int]
    pad: Tuple[Tuple[int, int], ...]          # (before, after) per axis
    model_shape: Tuple[int, int, int]
    window: Tuple[float, float]
    notes: List[str] = field(default_factory=list)

    def to_json(self):
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        for key in ("crop", "pad"):
            d[key] = tuple(tuple(pair) for pair in d[key])
        for key in ("source_shape", "original_shape", "resampled_shape", "model_shape", "window"):
            d[key] = tuple(d[key])
        for key in ("original_spacing", "target_spacing"):
            d[key] = tuple(d[key]) if d[key] else None
        return GeometryRecord(**d)


@dataclass
class PreprocessingConfig:
    window: Tuple[float, float] = (-1000.0, 300.0)
    target_spacing: Optional[Tuple[float, float, float]] = (2.5, 1.5, 1.5)
    body_crop: bool = True
    body_threshold_hu: float = -500.0
    crop_margin_mm: float = 15.0
    divisor: Tuple[int, int, int] = (16, 16, 16)
    min_shape: Tuple[int, int, int] = (64, 128, 128)

    @staticmethod
    def from_config(section):
        known = PreprocessingConfig.__dataclass_fields__
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in section.items() if k in known}
        return PreprocessingConfig(**values)


def preprocess(case, config):
    """Returns (CT on the model grid in [0, 1], mask on the model grid or None, GeometryRecord)."""
    if config.target_spacing and case.spacing is None:
        raise ValueError(f"{case.case_id}: voxel spacing unknown; it must come from the metadata, not be guessed")
    spacing = case.spacing or (1.0, 1.0, 1.0)

    if config.body_crop:
        crop = body_bbox(case.ct, spacing, config.body_threshold_hu, config.crop_margin_mm)
    else:
        crop = tuple((0, n) for n in case.ct.shape)
    crop = tuple((int(a), int(b)) for a, b in crop)
    ct = case.ct[to_slices(crop)]
    mask = case.mask[to_slices(crop)] if case.mask is not None else None

    if config.target_spacing:
        shape = tuple(max(1, round(n * s / t)) for n, s, t in zip(ct.shape, spacing, config.target_spacing))
    else:
        shape = ct.shape
    ct = window(resample(ct, shape, "linear"), *config.window)
    if mask is not None:
        mask = resample(mask, shape, "nearest").astype(np.uint8)

    pad = []
    for n, step, minimum in zip(shape, config.divisor, config.min_shape):
        size = max(-(-n // step) * step, -(-minimum // step) * step)
        pad.append(((size - n) // 2, size - n - (size - n) // 2))
    pad = tuple(pad)
    ct = np.pad(ct, pad)
    if mask is not None:
        mask = np.pad(mask, pad)

    record = GeometryRecord(case.case_id, case.source_axes, tuple(case.source_shape), tuple(case.ct.shape),
                            case.spacing, crop, config.target_spacing, tuple(int(s) for s in shape), pad,
                            tuple(ct.shape), tuple(config.window))
    return ct.astype(np.float32), mask, record


def scores_to_original(scores, geo):
    """Map a score map from the model grid back to the original (Z, Y, X) grid; 0 outside the crop."""
    if scores.shape != tuple(geo.model_shape):
        raise ValueError(f"score map {scores.shape} does not match model grid {geo.model_shape}")
    scores = scores[tuple(slice(a, n - b) for (a, b), n in zip(geo.pad, scores.shape))]
    crop_shape = [b - a for a, b in geo.crop]
    out = np.zeros(geo.original_shape, np.float32)
    out[to_slices(geo.crop)] = resample(scores, crop_shape, "linear")
    return np.clip(out, 0, 1)


def to_delivered(mask, geo):
    """(Z, Y, X) mask -> axis order and shape of the delivered array, uint8."""
    out = from_canonical(mask.astype(np.uint8), geo.source_axes)
    if out.shape != tuple(geo.source_shape):
        raise AssertionError(f"restored shape {out.shape} != delivered shape {geo.source_shape}")
    return out


def postprocess(mask, mode="none", min_size=0.1):
    """none | lcc: drop components smaller than 10 % of the largest | lcc_fill: lcc + fill holes per slice."""
    mask = mask.astype(bool)
    if mode == "none" or not mask.any():
        return mask.astype(np.uint8)
    labels, n = ndi.label(mask)
    if n > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        keep = sizes >= min_size * sizes.max()
        keep[0] = False
        mask = keep[labels]
    if mode == "lcc_fill":
        for z in range(mask.shape[0]):
            if mask[z].any():
                mask[z] = ndi.binary_fill_holes(mask[z])
    return mask.astype(np.uint8)
