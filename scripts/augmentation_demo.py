"""Figure with one original and a few augmented patches from the cache.

    python scripts/augmentation_demo.py [--case LCTSC-Train-S1-001]

Output: results/augmentation_examples.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from augmentation import AugmentationConfig, augment  # noqa: E402
from dataset import cached_case_ids, extract_patch, load_geometry  # noqa: E402
from utils import DEFAULT_CONFIG, load_config  # noqa: E402
from visualization import plot_augmentation_examples  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--case", help="cached case (default: the first one)")
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()

    config = load_config(args.config)
    cache_dir = Path(config["data"]["cache_dir"])
    case_id = args.case or cached_case_ids(cache_dir)[0]
    ct = np.load(cache_dir / case_id / "x.npy").astype(np.float32)
    mask = np.load(cache_dir / case_id / "y.npy")
    geo = load_geometry(cache_dir, case_id)
    spacing = geo.target_spacing or geo.original_spacing
    patch = tuple(config["train"]["patch_size"])

    aug = AugmentationConfig.from_config(config["augmentation"])
    aug.p_affine = aug.p_noise = 1.0
    context = tuple(int(np.ceil(s * aug.context)) for s in patch)
    center = [int(np.median(i)) for i in np.nonzero(mask)]
    ct_patch, mask_patch = extract_patch(ct, center, context), extract_patch(mask, center, context)

    def sample(cfg, seed):
        image, label = augment(ct_patch, mask_patch, patch, spacing, geo.window, cfg, np.random.default_rng(seed))
        return image[0].numpy(), label[0].numpy()

    examples = [("original", *sample(AugmentationConfig(enabled=False), 0))]
    examples += [(f"augmented {k + 1}", *sample(aug, 100 + k)) for k in range(args.n)]
    out = Path(config["paths"]["results_dir"]) / "augmentation_examples.png"
    plot_augmentation_examples(examples, spacing, out)
    print("saved", out)


if __name__ == "__main__":
    main()
