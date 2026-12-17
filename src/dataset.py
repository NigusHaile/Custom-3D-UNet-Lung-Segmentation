"""Preprocessed-case cache, random patch sampling and the patient split.

Each labelled case is preprocessed once and stored in cache/<case>/:
    x.npy          float16 CT on the model grid, [0, 1]
    y.npy          uint8 lung mask on the model grid
    fg.npy         int32 coordinates of up to 50k lung voxels (for foreground sampling)
    orig_mask.npz  lung mask on the original grid (for validation Dice)
    geometry.json  GeometryRecord

Training patches are read from memory-mapped arrays. The random state of a sample depends
only on (seed, global index), so patches change every epoch and runs are reproducible.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from augmentation import augment
from preprocessing import GeometryRecord, preprocess


def cache_case(case, config, cache_dir, max_fg_points=50000, seed=0):
    case_dir = Path(cache_dir) / case.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    ct, mask, geo = preprocess(case, config)
    np.save(case_dir / "x.npy", ct.astype(np.float16))
    np.save(case_dir / "y.npy", mask.astype(np.uint8))
    fg = np.argwhere(mask > 0).astype(np.int32)
    if len(fg) > max_fg_points:
        fg = fg[np.random.default_rng(seed).choice(len(fg), max_fg_points, replace=False)]
    np.save(case_dir / "fg.npy", fg)
    np.savez_compressed(case_dir / "orig_mask.npz", mask=case.mask.astype(np.uint8))
    (case_dir / "geometry.json").write_text(geo.to_json())
    return geo


def cached_case_ids(cache_dir):
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        return []
    return sorted(p.name for p in cache_dir.iterdir() if (p / "geometry.json").exists())


def load_geometry(cache_dir, case_id):
    return GeometryRecord.from_dict(json.loads((Path(cache_dir) / case_id / "geometry.json").read_text()))


def load_cached_cases(cache_dir, case_ids):
    """Whole volumes for validation: dict case_id -> {model_ct, model_mask, original_mask, geometry}."""
    cases = {}
    for case_id in case_ids:
        d = Path(cache_dir) / case_id
        cases[case_id] = {"model_ct": np.load(d / "x.npy").astype(np.float32),
                          "model_mask": np.load(d / "y.npy"),
                          "original_mask": np.load(d / "orig_mask.npz")["mask"],
                          "geometry": load_geometry(cache_dir, case_id)}
    return cases


def extract_patch(volume, center, shape):
    """Patch of `shape` centred on `center`; zero outside the volume."""
    patch = np.zeros(shape, dtype=np.uint8 if volume.dtype == np.uint8 else np.float32)
    src, dst = [], []
    for c, size, n in zip(center, shape, volume.shape):
        start = int(c) - size // 2
        a, b = max(start, 0), min(start + size, n)
        src.append(slice(a, b))
        dst.append(slice(a - start, b - start))
    patch[tuple(dst)] = volume[tuple(src)]
    return patch


class PatchDataset(Dataset):
    """Random training patches. Patient chosen uniformly; centre on a lung voxel with
    probability fg_prob, otherwise anywhere in the volume."""

    def __init__(self, cache_dir, case_ids, patch_shape, samples_per_epoch, fg_prob, augmentation,
                 hu_window, seed=0):
        self.cache_dir = Path(cache_dir)
        self.case_ids = list(case_ids)
        self.patch_shape = tuple(int(s) for s in patch_shape)
        self.samples_per_epoch = int(samples_per_epoch)
        self.fg_prob = fg_prob
        self.augmentation = augmentation
        self.hu_window = hu_window
        self.seed = seed
        factor = augmentation.context if augmentation.enabled else 1.0
        self.context_shape = tuple(int(np.ceil(s * factor)) for s in self.patch_shape)
        self.cases = {}

    def open(self, case_id):
        # opened lazily so each DataLoader worker has its own memory maps
        if case_id not in self.cases:
            d = self.cache_dir / case_id
            geo = load_geometry(self.cache_dir, case_id)
            spacing = geo.target_spacing or geo.original_spacing or (1.0, 1.0, 1.0)
            self.cases[case_id] = (np.load(d / "x.npy", mmap_mode="r"), np.load(d / "y.npy", mmap_mode="r"),
                                   np.load(d / "fg.npy"), tuple(spacing))
        return self.cases[case_id]

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, int(index)])
        ct, mask, fg, spacing = self.open(self.case_ids[rng.integers(len(self.case_ids))])
        if len(fg) and rng.random() < self.fg_prob:
            center = fg[rng.integers(len(fg))]
        else:
            center = [rng.integers(0, n) for n in ct.shape]
        image, label = augment(extract_patch(ct, center, self.context_shape).astype(np.float32),
                               extract_patch(mask, center, self.context_shape),
                               self.patch_shape, spacing, self.hu_window, self.augmentation, rng)
        return image, label.float()


class EpochSampler(torch.utils.data.Sampler):
    """Yields epoch * n ... epoch * n + n - 1, so persistent workers see new indices each epoch."""

    def __init__(self, samples_per_epoch):
        self.n = int(samples_per_epoch)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n

    def __iter__(self):
        return iter(range(self.epoch * self.n, (self.epoch + 1) * self.n))


def site_of(case_id):
    """LCTSC-Train-S2-007 -> 'S2'."""
    m = re.search(r"-(S\d)-", case_id)
    return m.group(1) if m else "unknown"


def make_split(case_ids, val_per_site, seed):
    """Hold out `val_per_site` random patients from each site."""
    rng = np.random.default_rng(seed)
    by_site = {}
    for case_id in sorted(set(case_ids)):
        by_site.setdefault(site_of(case_id), []).append(case_id)
    val = []
    for site in sorted(by_site):
        ids = list(by_site[site])
        rng.shuffle(ids)
        val += ids[:val_per_site]
    return {"train": sorted(set(case_ids) - set(val)), "val": sorted(val)}
