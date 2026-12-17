"""Hidden-test output format, using a small untrained model."""
import json

import numpy as np
import pytest
import torch

import inference
from data_io import sha256
from model import build_model
from phantom import phantom, to_course_layout

TINY_MODEL = {"channels": [4, 8, 16], "se": False, "deep_supervision": False}
PREPROCESSING = {"window": [-1000, 300], "target_spacing": [6.0, 6.0, 6.0], "body_crop": True,
                 "body_threshold_hu": -500, "crop_margin_mm": 10, "divisor": [4, 4, 4], "min_shape": [8, 16, 16]}


@pytest.fixture()
def release(tmp_path):
    rng = np.random.default_rng(0)
    test_dir = tmp_path / "hidden_test"
    for i, spacing in enumerate([(5.0, 3.0, 3.0), (2.5, 3.3, 3.3)]):
        ct, _, _ = phantom(rng, (int(200 / spacing[0]), 130, 136), spacing)
        d = test_dir / f"patient_{i}"
        d.mkdir(parents=True)
        np.save(d / "ct.npy", to_course_layout(ct).astype(np.int16))
        (d / "meta.json").write_text(json.dumps({"pixel_dim": spacing[::-1], "axis_order": "YXZ"}))
    run = tmp_path / "run"
    run.mkdir()
    torch.manual_seed(0)
    torch.save({"model": build_model(TINY_MODEL).state_dict(), "cfg": {"model": TINY_MODEL}, "epoch": 0},
               run / "best.pt")
    (run / "inference_config.json").write_text(json.dumps({
        "checkpoint": str(run / "best.pt"), "checkpoint_sha256": sha256(run / "best.pt"), "threshold": 0.5,
        "postprocess": "lcc", "overlap": 0.5, "patch_size": [8, 16, 16], "preprocessing": PREPROCESSING}))
    return test_dir, run


def run_inference(test_dir, run, *extra):
    inference.main(["--test-dir", str(test_dir), "--run", str(run), "--qc", "0", *extra])


def test_masks_match_ct(release):
    test_dir, run = release
    before = {p.name: sha256(p / "ct.npy") for p in test_dir.iterdir()}
    run_inference(test_dir, run)
    for d in test_dir.iterdir():
        ct, mask = np.load(d / "ct.npy"), np.load(d / "lung_mask.npy")
        assert mask.shape == ct.shape and mask.dtype == np.uint8
        assert set(np.unique(mask).tolist()) <= {0, 1}
        assert sha256(d / "ct.npy") == before[d.name]
        assert sorted(p.name for p in d.iterdir()) == ["ct.npy", "lung_mask.npy", "meta.json"]


def test_run_from_another_computer(release):
    """The recorded checkpoint path does not matter, only the file next to the config and its hash."""
    test_dir, run = release
    config = json.loads((run / "inference_config.json").read_text())
    config["checkpoint"] = "/not/on/this/computer/best.pt"
    (run / "inference_config.json").write_text(json.dumps(config))
    run_inference(test_dir, run)
    assert all((d / "lung_mask.npy").exists() for d in test_dir.iterdir())


def test_modified_checkpoint_is_refused(release):
    test_dir, run = release
    with open(run / "best.pt", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="checkpoint changed"):
        run_inference(test_dir, run)


def test_missing_spacing_is_refused(release):
    test_dir, run = release
    for d in test_dir.iterdir():
        (d / "meta.json").write_text(json.dumps({"axis_order": "YXZ"}))
    with pytest.raises(ValueError, match="spacing unknown"):
        run_inference(test_dir, run)
    run_inference(test_dir, run, "--spacing", "5", "3", "3")
