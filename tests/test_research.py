"""Tests for the research tooling (research/) and the optional training settings."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

common = pytest.importorskip("common")


def cube(shape=(20, 40, 40), lo=(5, 10, 10), hi=(15, 30, 30), shift=(0, 0, 0)):
    m = np.zeros(shape, bool)
    m[tuple(slice(a + s, b + s) for a, b, s in zip(lo, hi, shift))] = True
    return m


def test_full_metrics_identity():
    ref = cube()
    m = common.full_metrics(ref, ref, (2.5, 1.0, 1.0))
    assert m["dice"] == 1.0 and m["iou"] == 1.0
    assert m["hd95_mm"] == 0.0 and m["nsd_1mm"] == 1.0 and m["fp_ml"] == 0.0 and m["rel_vol_err"] == 0.0


def test_dice_iou_relation_and_volumes():
    ref, pred = cube(), cube(shift=(0, 2, 0))
    m = common.full_metrics(pred, ref, (2.5, 1.0, 1.0))
    assert m["iou"] == pytest.approx(m["dice"] / (2 - m["dice"]))
    # a 2-voxel shift along y moves 2 * 10 * 20 voxels of 2.5 mm^3 out of and into the reference
    assert m["fp_ml"] == pytest.approx(2 * 10 * 20 * 2.5 / 1000)
    assert m["fn_ml"] == pytest.approx(m["fp_ml"])


def test_surface_dice_tolerance():
    ref, pred = cube(), cube(shift=(0, 2, 0))  # 2 mm shift along y (1 mm voxels)
    m = common.full_metrics(pred, ref, (2.5, 1.0, 1.0))
    assert m["nsd_1mm"] < m["nsd_2mm"]
    assert common.full_metrics(pred, ref, (2.5, 1.0, 1.0), tolerances=(2.0,))["nsd_2mm"] == 1.0


def test_paired_bootstrap_sign():
    base = np.linspace(0.95, 0.98, 20)
    p = common.paired(base, base + 0.001)
    assert p["delta"] == pytest.approx(0.001) and p["ci_lo"] > 0 and p["wins"] == 20


def test_hidden_cases_are_refused():
    with pytest.raises(RuntimeError):
        common.forbid_hidden(["LCTSC-Test-S1-101", "LUNG1-001"])


def test_heldout_disjoint_from_dev_split():
    dev = set(common.DEV_SPLIT["train"]) | set(common.DEV_SPLIT["val"])
    assert not dev & set(common.HELDOUT)


def test_perturbations_keep_shape_and_range():
    rob = pytest.importorskip("robustness")

    class Geo:
        target_spacing = (2.5, 1.5, 1.5)

    x = np.random.default_rng(0).random((16, 24, 24)).astype(np.float32)
    for name, fn in rob.PERTURBATIONS.items():
        y = fn("LCTSC-Test-S1-101", x, Geo())
        assert y.shape == x.shape, name
        assert y.min() >= -1e-6 and y.max() <= 1 + 1e-6, name
    assert np.allclose(rob.shift(0)("c", x, Geo()), x)
    assert np.allclose(rob.contrast(1.0)("c", x, Geo()), x, atol=1e-6)


def test_train_set_override_parsing():
    """--set a.b=value nests the override; YAML 1.1 reads 3e-4 as a string, so numbers are converted."""
    sys.path.insert(0, str(ROOT / "src"))
    from train import parse_overrides
    o = parse_overrides(["train.lr=3e-4", "seed=43", "preprocessing.target_spacing=[2.5, 1.0, 1.0]",
                         "train.scheduler=cosine"])
    assert o == {"train": {"lr": 3e-4, "scheduler": "cosine"}, "seed": 43,
                 "preprocessing": {"target_spacing": [2.5, 1.0, 1.0]}}


def test_appearance_augmentation_off_keeps_old_stream():
    """With the new probabilities at 0 the augmented patch is identical to the original code path."""
    sys.path.insert(0, str(ROOT / "src"))
    from augmentation import AugmentationConfig, augment
    rng_img = np.random.default_rng(1)
    img = rng_img.random((20, 30, 30)).astype(np.float32)
    msk = (img > 0.5).astype(np.uint8)
    cfg = AugmentationConfig()
    a1, m1 = augment(img, msk, (16, 24, 24), (2.5, 1.5, 1.5), (-1000, 300), cfg, np.random.default_rng(5))
    on = AugmentationConfig(p_intensity=1.0, shift_hu=50, contrast=(0.9, 1.1), p_blur=1.0, p_thick=1.0)
    a2, m2 = augment(img, msk, (16, 24, 24), (2.5, 1.5, 1.5), (-1000, 300), on, np.random.default_rng(5))
    assert a1.shape == a2.shape == (1, 16, 24, 24)
    assert torch_equal(m1, m2)            # appearance changes never move the label
    assert not torch_equal(a1, a2)
    assert float(a2.min()) >= 0 and float(a2.max()) <= 1


def torch_equal(a, b):
    import torch
    return bool(torch.equal(a, b))


def test_gaussian_blur_preserves_mean_and_constant():
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    from augmentation import gaussian_blur
    x = torch.full((1, 8, 12, 12), 0.3)
    assert torch.allclose(gaussian_blur(x, [0.5, 1.0, 1.0]), x, atol=1e-6)
