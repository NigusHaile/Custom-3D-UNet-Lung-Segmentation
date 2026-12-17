"""Data augmentation: random rotation, scaling, translation (in mm) and Gaussian HU noise.

The affine is built in physical coordinates and converted to the normalised grid of
F.affine_grid, so rotations are correct on anisotropic voxels. CT is resampled
trilinearly, the mask with nearest neighbour, both with the same grid. No flips
(the thorax is not left-right symmetric) and no elastic or intensity warps.
A context patch larger than the output is cut first so rotated corners contain anatomy.
"""
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class AugmentationConfig:
    enabled: bool = True
    p_affine: float = 0.8
    rot_axial_deg: float = 10.0    # around z
    rot_other_deg: float = 5.0     # around x and y
    scale: Tuple[float, float] = (0.9, 1.1)
    translate_mm: float = 10.0
    p_noise: float = 0.3
    noise_hu: Tuple[float, float] = (0.0, 25.0)
    context: float = 1.25          # context patch size / output patch size

    @staticmethod
    def from_config(section):
        known = AugmentationConfig.__dataclass_fields__
        return AugmentationConfig(**{k: tuple(v) if isinstance(v, list) else v
                                     for k, v in section.items() if k in known})


def rotation(axis, degrees):
    """3x3 rotation around axis 0, 1 or 2 (x, y, z)."""
    a = math.radians(degrees)
    r = np.eye(3)
    i, j = [k for k in range(3) if k != axis]
    r[i, i], r[i, j], r[j, i], r[j, j] = math.cos(a), -math.sin(a), math.sin(a), math.cos(a)
    return r


def random_affine(rng, cfg):
    """Matrix and translation (mm) in (x, y, z) order, mapping output points to input points."""
    rz = rotation(2, rng.uniform(-cfg.rot_axial_deg, cfg.rot_axial_deg))
    rx = rotation(0, rng.uniform(-cfg.rot_other_deg, cfg.rot_other_deg))
    ry = rotation(1, rng.uniform(-cfg.rot_other_deg, cfg.rot_other_deg))
    matrix = rz @ ry @ rx / rng.uniform(*cfg.scale)
    return matrix, rng.uniform(-cfg.translate_mm, cfg.translate_mm, size=3)


def affine_to_theta(matrix, shift_mm, out_shape, in_shape, spacing):
    """Physical affine -> theta for F.affine_grid (align_corners=False).

    A normalised coordinate u in [-1, 1] covers half the field of view, D = diag(n * spacing / 2),
    so p_in = M p_out + t becomes v = D_in^-1 M D_out u + D_in^-1 t. Shapes and spacing are (z, y, x).
    """
    spacing_xyz = np.array(spacing[::-1], float)
    d_out = np.diag(np.array(out_shape[::-1], float) * spacing_xyz / 2)
    d_in_inv = np.linalg.inv(np.diag(np.array(in_shape[::-1], float) * spacing_xyz / 2))
    theta = np.concatenate([d_in_inv @ matrix @ d_out, (d_in_inv @ shift_mm)[:, None]], axis=1)
    return torch.tensor(theta, dtype=torch.float32)[None]


def apply_affine(image, mask, theta, out_shape):
    """image, mask: (1, D, H, W) tensors."""
    grid = F.affine_grid(theta, size=(1, 1, *out_shape), align_corners=False)
    image = F.grid_sample(image[None], grid, mode="bilinear", align_corners=False)[0]
    mask = F.grid_sample(mask[None].float(), grid, mode="nearest", align_corners=False)[0]
    return image, (mask > 0.5).to(torch.uint8)


def center_crop(t, out_shape):
    starts = [(n - o) // 2 for n, o in zip(t.shape[1:], out_shape)]
    return t[(slice(None), *[slice(s, s + o) for s, o in zip(starts, out_shape)])]


def augment(image, mask, out_shape, spacing, hu_window, cfg, rng):
    """Augment a context patch and return the output patch as (1, D, H, W) tensors."""
    image = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None]
    mask = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.uint8))[None]
    if cfg.enabled and rng.random() < cfg.p_affine:
        theta = affine_to_theta(*random_affine(rng, cfg), out_shape, image.shape[1:], spacing)
        image, mask = apply_affine(image, mask, theta, out_shape)
    else:
        image, mask = center_crop(image, out_shape), center_crop(mask, out_shape)
    if cfg.enabled and rng.random() < cfg.p_noise:
        sigma = rng.uniform(*cfg.noise_hu) / (hu_window[1] - hu_window[0])  # HU -> normalised units
        noise = rng.standard_normal(size=tuple(image.shape), dtype=np.float32)
        image = (image + torch.from_numpy(noise) * float(sigma)).clamp_(0, 1)
    return image.contiguous(), mask.contiguous()
