import numpy as np
import torch

from losses import SegmentationLoss, soft_dice
from metrics import binary_dice, mean_patient_dice, segmentation_metrics


def test_dice_empty_conventions():
    empty = np.zeros((4, 4, 4), np.uint8)
    cube = empty.copy()
    cube[1:3, 1:3, 1:3] = 1
    assert binary_dice(empty, empty) == 1.0
    assert binary_dice(empty, cube) == 0.0
    assert binary_dice(cube, empty) == 0.0
    assert binary_dice(cube, cube) == 1.0


def test_mean_over_patients_differs_from_pooled():
    """Example from the assignment: one perfect large case, one missed small case."""
    large = np.zeros(1000, np.uint8)
    large[:100] = 1
    small = np.zeros(1000, np.uint8)
    small[:10] = 1
    preds, refs = [large.copy(), np.zeros(1000, np.uint8)], [large, small]
    dice = [binary_dice(p, r) for p, r in zip(preds, refs)]
    assert dice == [1.0, 0.0] and mean_patient_dice(dice) == 0.5
    tp = sum(int((p & r).sum()) for p, r in zip(preds, refs))
    pooled = 2 * tp / sum(int(p.sum() + r.sum()) for p, r in zip(preds, refs))
    assert abs(pooled - 200 / 210) < 1e-9


def test_dice_equals_2tp_formula():
    rng = np.random.default_rng(0)
    m = segmentation_metrics(rng.random((8, 8, 8)) > .5, rng.random((8, 8, 8)) > .4, (1, 1, 1))
    assert abs(m["dice"] - 2 * m["tp"] / (2 * m["tp"] + m["fp"] + m["fn"])) < 1e-12


def test_surface_distance_of_shifted_cube():
    ref = np.zeros((20, 20, 20), bool)
    ref[5:15, 5:15, 5:15] = True
    m = segmentation_metrics(np.roll(ref, 2, axis=2), ref, (1.0, 1.0, 2.0))
    assert abs(m["hd95_mm"] - 4.0) < 1e-6


def test_soft_dice_and_loss():
    target = torch.zeros(2, 1, 8, 8, 8)
    target[:, :, 2:6, 2:6, 2:6] = 1
    perfect = (target * 2 - 1) * 20
    assert torch.allclose(soft_dice(perfect, target), torch.ones(2), atol=1e-4)
    loss = SegmentationLoss("dice_bce")
    assert float(loss(perfect, target)) < 1e-3
    assert float(loss(-perfect, target)) > 1.0
    empty = torch.zeros(1, 1, 8, 8, 8)
    assert float(soft_dice(torch.full_like(empty, -20), empty)) > 0.99
    assert float(loss([perfect, perfect[:, :, ::2, ::2, ::2]], target)) < 1e-2
