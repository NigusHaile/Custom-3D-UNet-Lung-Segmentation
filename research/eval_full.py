"""Full-metric evaluation of trained runs on the development validation set and the held-out set.

    python research/eval_full.py --runs E1_plain_unet E4_cr3d_unet E4_cr3d_unet_full_data
    python research/eval_full.py --runs R01_x --checkpoint last.pt --id R01 --hypothesis "..."

Per-patient metrics go to results/research/per_patient/<run>__<ckpt>__<variant>.csv and one
summary line per (run, set, variant) to the experiment tracker.
"""
import argparse
import json
from pathlib import Path

import torch

from common import (DEV_SPLIT, HELDOUT, OUT_DIR, ROOT, evaluate_scores, model_scores, run_cache_dir, summarize,
                    track, write_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--sets", nargs="+", default=["dev_val", "heldout"])
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--body", action="store_true", help="remove predictions outside the filled body")
    ap.add_argument("--mode", default="none")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--id", default="")
    ap.add_argument("--hypothesis", default="")
    a = ap.parse_args()

    for run_name in a.runs:
        run = ROOT / "experiments" / run_name
        ckpt = torch.load(run / a.checkpoint, map_location="cpu", weights_only=False)
        train_ids = set(ckpt["split"]["train"])
        for set_name in a.sets:
            ids = DEV_SPLIT["val"] if set_name == "dev_val" else HELDOUT
            if train_ids & set(ids):
                print(f"skip {run_name} on {set_name}: overlaps its training set")
                continue
            selected_on = a.checkpoint == "best.pt" and set(ckpt["split"]["val"]) & set(ids)
            torch.cuda.reset_peak_memory_stats()
            scores, sec = model_scores(run, ids, checkpoint=a.checkpoint, overlap=a.overlap, tta=a.tta)
            mem = torch.cuda.max_memory_allocated() / 2**30
            rows = evaluate_scores(scores, ids, a.threshold, a.mode, body=a.body, cache_dir=run_cache_dir(run, a.checkpoint))
            variant = f"t{a.threshold}_{a.mode}{'_body' if a.body else ''}_ov{a.overlap}{'_tta' if a.tta else ''}"
            write_rows(rows, OUT_DIR / "per_patient" / f"{run_name}__{Path(a.checkpoint).stem}__{set_name}__{variant}.csv")
            s = summarize(rows)
            entry = {"id": a.id or run_name, "run": run_name, "checkpoint": a.checkpoint, "epoch": ckpt["epoch"],
                     "set": set_name, "n": len(ids), "variant": variant, "hypothesis": a.hypothesis,
                     "checkpoint_selected_on_this_set": bool(selected_on),
                     "train_n": len(train_ids), "seed": ckpt["cfg"].get("seed"),
                     "infer_s_per_case": sec, "infer_gpu_gb": round(mem, 2) if sec else None, **s}
            track(entry)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()}))


if __name__ == "__main__":
    main()
