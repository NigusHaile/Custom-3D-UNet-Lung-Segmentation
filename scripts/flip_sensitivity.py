"""How much does a mirrored input axis change validation Dice?

    python scripts/flip_sensitivity.py [--run experiments/E4_cr3d_unet_full_data]

Each validation patient is predicted as trained and with the model input mirrored along one axis
(the prediction is mirrored back before scoring). It shows which axis directions must be known
exactly for the hidden test. Output: results/flip_sensitivity.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import load_cached_cases  # noqa: E402
from metrics import binary_dice  # noqa: E402
from model import load_checkpoint  # noqa: E402
from preprocessing import postprocess, scores_to_original  # noqa: E402
from sliding_window import predict_scores  # noqa: E402
from utils import FINAL_RUN, get_device, project_path, with_local_paths  # noqa: E402

MIRRORS = {"as trained": None, "left-right (X) mirrored": 2, "front-back (Y) mirrored": 1,
           "head-foot (Z) mirrored": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=f"experiments/{FINAL_RUN}")
    parser.add_argument("--out", default=str(ROOT / "results" / "flip_sensitivity.csv"))
    args = parser.parse_args()
    run = project_path(args.run)
    frozen = json.loads((run / "inference_config.json").read_text())
    device = get_device()
    model, ckpt = load_checkpoint(run / "best.pt", device)
    cases = load_cached_cases(Path(with_local_paths(ckpt["cfg"])["data"]["cache_dir"]), ckpt["split"]["val"])
    rows = []
    for case_id, case in cases.items():
        row = {"case_id": case_id}
        for name, axis in MIRRORS.items():
            x = case["model_ct"] if axis is None else np.flip(case["model_ct"], axis=axis).copy()
            scores = predict_scores(model, x, tuple(frozen["patch_size"]), frozen["overlap"], device,
                                    device == "cuda")
            if axis is not None:
                scores = np.flip(scores, axis=axis).copy()
            pred = postprocess(scores_to_original(scores, case["geometry"]) >= frozen["threshold"],
                               frozen["postprocess"])
            row[name] = binary_dice(pred, case["original_mask"])
        rows.append(row)
        print(case_id, {k: round(v, 4) for k, v in row.items() if k != "case_id"}, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(f"\n{run.name}, mean Dice over {len(table)} validation patients:")
    for name in MIRRORS:
        print(f"  {name:26s} {table[name].mean():.4f}  ({table[name].mean() - table['as trained'].mean():+.4f})")


if __name__ == "__main__":
    main()
