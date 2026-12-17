"""Preprocessing followed by its inverse must give back the delivered grid."""
import numpy as np
import pytest

from data_io import CaseData, axes_permutation, from_canonical, spacing_to_canonical, to_canonical
from metrics import binary_dice
from preprocessing import (PreprocessingConfig, body_bbox, preprocess, resample, scores_to_original,
                                to_delivered, to_slices)
from phantom import phantom


@pytest.mark.parametrize("axes", ["YXZ", "ZYX", "XYZ", "XZY"])
def test_axis_roundtrip(axes):
    volume = np.random.rand(3, 4, 5)
    assert np.array_equal(from_canonical(to_canonical(volume, axes), axes), volume)
    assert to_canonical(np.zeros((2, 3, 4)), axes).shape == tuple((2, 3, 4)[axes.index(a)] for a in "ZYX")


def test_spacing_reorder():
    assert spacing_to_canonical((0.9, 0.8, 2.5), "XYZ") == (2.5, 0.8, 0.9)
    assert axes_permutation("YXZ") == (2, 0, 1)


def make_case(rng, shape=(40, 120, 130), spacing=(3.0, 2.8, 2.8), axes="YXZ"):
    ct, lungs, _ = phantom(rng, shape, spacing)
    mask = (lungs["Lung_L"] | lungs["Lung_R"]).astype(np.uint8)
    delivered = from_canonical(ct, axes)
    return CaseData("t", ct, spacing, axes, delivered.shape, mask=mask), delivered, from_canonical(mask, axes)


@pytest.mark.parametrize("axes", ["YXZ", "ZYX"])
def test_forward_inverse_restores_delivered_grid(axes):
    case, delivered_ct, delivered_mask = make_case(np.random.default_rng(0), axes=axes)
    ct, mask, geo = preprocess(case, PreprocessingConfig(target_spacing=(2.0, 1.5, 1.5), min_shape=(32, 64, 64)))
    assert ct.shape == geo.model_shape and ct.min() >= 0 and ct.max() <= 1
    restored = to_delivered(scores_to_original(mask.astype(np.float32), geo) >= 0.5, geo)
    assert restored.shape == delivered_ct.shape and restored.dtype == np.uint8
    assert binary_dice(restored, delivered_mask) > 0.95


def test_soft_scores_restore_better_than_nearest():
    case, _, delivered_mask = make_case(np.random.default_rng(1))
    _, _, geo = preprocess(case, PreprocessingConfig(target_spacing=(4.0, 4.0, 4.0), min_shape=(16, 32, 32)))
    crop = to_slices(geo.crop)

    soft = resample(case.mask[crop].astype(np.float32), geo.resampled_shape, "linear")
    dice_soft = binary_dice(to_delivered(scores_to_original(np.pad(soft, geo.pad), geo) >= 0.5, geo), delivered_mask)

    hard = resample(case.mask[crop], geo.resampled_shape, "nearest")
    restored = np.zeros(geo.original_shape, np.uint8)
    restored[crop] = resample(hard, [b - a for a, b in geo.crop], "nearest")
    assert dice_soft >= binary_dice(to_delivered(restored, geo), delivered_mask)


def test_identity_resampling_is_exact():
    volume = np.random.rand(7, 9, 11).astype(np.float32)
    assert np.array_equal(resample(volume, volume.shape, "linear"), volume)


def test_body_crop_keeps_lungs_and_full_z():
    case, _, _ = make_case(np.random.default_rng(2))
    crop = body_bbox(case.ct, case.spacing)
    assert crop[0] == (0, case.ct.shape[0])
    assert case.mask[to_slices(crop)].sum() == case.mask.sum()
    assert crop[1][1] - crop[1][0] < case.ct.shape[1]


def test_background_outside_crop_is_zero():
    case, _, _ = make_case(np.random.default_rng(3))
    _, _, geo = preprocess(case, PreprocessingConfig(target_spacing=(3, 3, 3), min_shape=(16, 32, 32)))
    scores = scores_to_original(np.ones(geo.model_shape, np.float32), geo)
    inside = np.zeros(geo.original_shape, bool)
    inside[to_slices(geo.crop)] = True
    assert scores[~inside].max() == 0 and scores[inside].min() == 1


def test_missing_spacing_is_refused():
    case, _, _ = make_case(np.random.default_rng(4))
    case.spacing = None
    with pytest.raises(ValueError, match="spacing unknown"):
        preprocess(case, PreprocessingConfig())
