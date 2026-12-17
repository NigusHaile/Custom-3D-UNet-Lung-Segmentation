import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from augmentation import AugmentationConfig, affine_to_theta, apply_affine, augment, rotation
from data_io import CaseData
from dataset import EpochSampler, PatchDataset, cache_case, make_split, site_of
from model import ModelConfig, UNet3D, describe_shapes
from preprocessing import PreprocessingConfig
from sliding_window import sliding_window_logits
from train import get_split
from phantom import phantom

VARIANTS = {
    "E1": dict(block="plain", down="maxpool", se=False, attention=False, deep_supervision=False),
    "E2": dict(block="residual", down="strided", se=False, attention=False, deep_supervision=False),
    "E3": dict(block="residual", down="strided", se=False, attention=True, deep_supervision=False),
    "E4": dict(block="residual", down="strided", se=True, attention=False, deep_supervision=True),
}


@pytest.mark.parametrize("name", VARIANTS)
def test_model_shapes(name):
    model = UNet3D(ModelConfig(channels=(4, 8, 16, 32, 64), **VARIANTS[name]))
    x = torch.rand(2, 1, 32, 48, 64)
    out = model.train()(x)
    if VARIANTS[name]["deep_supervision"]:
        assert [o.shape[2:] for o in out] == [(32, 48, 64), (16, 24, 32), (8, 12, 16)]
    else:
        assert out.shape == (2, 1, 32, 48, 64)
    assert model.eval()(x).shape == (2, 1, 32, 48, 64)
    assert any("bottleneck" in line for line in describe_shapes(model, (32, 48, 64)))


def test_sliding_window_covers_volume():
    model = UNet3D(ModelConfig(channels=(4, 8, 16), se=False, deep_supervision=False))
    volume = np.random.rand(20, 40, 36).astype(np.float32)
    logits = sliding_window_logits(model, volume, (16, 32, 32), 0.5)
    assert logits.shape == volume.shape and np.isfinite(logits).all()


def test_identity_affine():
    image = torch.rand(1, 10, 12, 14)
    mask = (torch.rand(1, 10, 12, 14) > .5).to(torch.uint8)
    theta = affine_to_theta(np.eye(3), np.zeros(3), (10, 12, 14), (10, 12, 14), (2.5, 1.5, 1.5))
    out_image, out_mask = apply_affine(image, mask, theta, (10, 12, 14))
    assert torch.allclose(out_image, image, atol=1e-5) and torch.equal(out_mask, mask)


def test_rotation_is_in_mm():
    """On anisotropic voxels a 90 degree rotation of a 20 x 20 mm square maps it onto itself."""
    spacing, shape = (2.0, 1.0, 2.0), (4, 40, 40)
    square = torch.zeros(1, *shape, dtype=torch.uint8)
    square[:, :, 10:30, 15:25] = 1
    theta = affine_to_theta(rotation(2, 90), np.zeros(3), shape, shape, spacing)
    _, rotated = apply_affine(square.float(), square, theta, shape)
    area = square.sum().item()
    assert (rotated & square).sum().item() / area > 0.9 and abs(rotated.sum().item() / area - 1) < 0.15
    # rotating in voxel coordinates instead would not
    naive = torch.tensor([[[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]]])
    _, naive_rotated = apply_affine(square.float(), square, naive, shape)
    assert (naive_rotated & square).sum().item() / area < 0.6


def test_augmented_mask_follows_ct():
    ct = np.random.rand(20, 40, 40).astype(np.float32)
    mask = (ct < 0.3).astype(np.uint8)
    image, label = augment(ct, mask, (16, 32, 32), (2.5, 1.5, 1.5), (-1000, 300),
                           AugmentationConfig(p_affine=1.0, p_noise=0.0), np.random.default_rng(0))
    assert image.shape == (1, 16, 32, 32) and set(np.unique(label.numpy())) <= {0, 1}
    assert float(image[label.bool()].mean()) < float(image[~label.bool()].mean())


def test_split_by_site():
    ids = [f"LCTSC-Train-S{s}-{k:03d}" for s in (1, 2, 3) for k in range(1, 13)]
    split = make_split(ids, 3, seed=42)
    assert len(split["val"]) == 9 and len(split["train"]) == 27
    assert not set(split["val"]) & set(split["train"])
    assert sorted(site_of(c) for c in split["val"]) == ["S1"] * 3 + ["S2"] * 3 + ["S3"] * 3
    assert make_split(ids, 3, seed=42) == split


def test_val_id_regex_split(tmp_path):
    ids = ["LCTSC-Train-S1-001", "LCTSC-Train-S2-001", "LCTSC-Test-S1-101", "LCTSC-Test-S3-204", "other"]
    for c in ids:
        (tmp_path / "cache" / c).mkdir(parents=True)
        (tmp_path / "cache" / c / "geometry.json").write_text("{}")
    config = {"data": {"cache_dir": str(tmp_path / "cache"), "allowed_id_regex": r"^LCTSC-(Train|Test)-S[123]-\d{3}$"},
              "split": {"seed": 42, "val_id_regex": "^LCTSC-Test-", "split_file": str(tmp_path / "split.json")}}
    assert get_split(config, tmp_path) == {"train": ["LCTSC-Train-S1-001", "LCTSC-Train-S2-001"],
                                           "val": ["LCTSC-Test-S1-101", "LCTSC-Test-S3-204"]}


def test_patches_change_between_epochs(tmp_path):
    """The epoch has to reach persistent DataLoader workers."""
    spacing = (5.0, 4.0, 4.0)
    ct, lungs, _ = phantom(np.random.default_rng(0), (30, 100, 100), spacing)
    mask = (lungs["Lung_L"] | lungs["Lung_R"]).astype(np.uint8)
    cache_case(CaseData("LCTSC-Train-S1-001", ct, spacing, "ZYX", ct.shape, mask=mask),
               PreprocessingConfig(target_spacing=spacing, min_shape=(16, 32, 32)), tmp_path)
    dataset = PatchDataset(tmp_path, ["LCTSC-Train-S1-001"], (16, 32, 32), 4, 0.5, AugmentationConfig(), (-1000, 300))
    sampler = EpochSampler(len(dataset))
    loader = DataLoader(dataset, batch_size=4, sampler=sampler, num_workers=1, persistent_workers=True)
    batches = []
    for epoch in (0, 1, 0):
        sampler.set_epoch(epoch)
        batches.append(next(iter(loader))[0])
    assert not torch.equal(batches[0], batches[1]) and torch.equal(batches[0], batches[2])
