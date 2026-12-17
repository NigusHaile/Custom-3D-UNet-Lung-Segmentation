"""E1, E4 and the final model on the same 24 LCTSC-Test patients (none was used to train any of them).

    python scripts/compare_final.py

The final model chose its checkpoint on these patients, so its result is slightly optimistic.
Output: results/final_model_comparison.csv (Dice per patient).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import load_cached_cases  # noqa: E402
from metrics import binary_dice, paired_bootstrap_test  # noqa: E402
from model import load_checkpoint  # noqa: E402
from preprocessing import postprocess, scores_to_original  # noqa: E402
from sliding_window import predict_scores  # noqa: E402
from utils import EXPERIMENTS_DIR, FINAL_RUN, get_device  # noqa: E402


def main():
    device = get_device()
    ids = json.loads((ROOT / "dataset" / "split_train36_val24.json").read_text())["val"]
    table = pd.DataFrame({"case_id": ids})
    for name in ["E1_plain_unet", "E4_cr3d_unet", FINAL_RUN]:
        run = EXPERIMENTS_DIR / name
        frozen = json.loads((run / "inference_config.json").read_text())
        model, ckpt = load_checkpoint(run / "best.pt", device)
        if set(ckpt["split"]["train"]) & set(ids):
            raise RuntimeError(f"{name} was trained on some of these patients")
        dice = []
        for case_id in ids:
            case = load_cached_cases(ROOT / "dataset" / "cache", [case_id])[case_id]
            scores = predict_scores(model, case["model_ct"], tuple(frozen["patch_size"]), frozen["overlap"], device,
                                    device == "cuda")
            pred = postprocess(scores_to_original(scores, case["geometry"]) >= frozen["threshold"],
                               frozen["postprocess"])
            dice.append(binary_dice(pred, case["original_mask"]))
        table[name] = dice
        print(f"{name:24s} {table[name].mean():.4f} ± {table[name].std():.4f}  min {table[name].min():.4f}")
    table.to_csv(ROOT / "results" / "final_model_comparison.csv", index=False)
    for name in table.columns[1:-1]:
        print(f"{FINAL_RUN} - {name}:", paired_bootstrap_test(table[name], table[FINAL_RUN]))


if __name__ == "__main__":
    main()
