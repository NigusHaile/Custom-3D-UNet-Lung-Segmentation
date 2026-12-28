"""Train a model from scratch.

    python src/train.py --config configs/experiments/E4_cr3d_unet.yaml

The checkpoint is selected on the mean per-patient Dice of the validation set, computed on
the original grid at threshold 0.5. Output goes to experiments/<name>/.
"""
import argparse
import csv
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.special import expit
from torch.utils.data import DataLoader

from augmentation import AugmentationConfig
from dataset import EpochSampler, PatchDataset, cached_case_ids, load_cached_cases, make_split
from losses import SegmentationLoss, soft_dice
from metrics import binary_dice
from model import build_model, count_parameters, describe_shapes
from preprocessing import scores_to_original
from sliding_window import sliding_window_logits
from utils import DEFAULT_CONFIG, environment_info, get_device, load_config, save_json, set_seed, setup_logging
from visualization import plot_training_curves

log = logging.getLogger("train")


@torch.no_grad()
def evaluate(model, cases, loss_fn, patch_shape, overlap, device, amp, threshold=0.5):
    """Returns (mean Dice, mean loss, {case_id: Dice}). Loss on the model grid, Dice on the original grid."""
    dice, losses = {}, []
    for case_id, case in cases.items():
        logits = sliding_window_logits(model, case["model_ct"], patch_shape, overlap, device, amp)
        target = torch.from_numpy(case["model_mask"])[None, None].float()
        losses.append(float(loss_fn(torch.from_numpy(logits)[None, None], target)))
        scores = scores_to_original(expit(logits).astype(np.float32), case["geometry"])
        dice[case_id] = binary_dice(scores >= threshold, case["original_mask"])
    return float(np.mean(list(dice.values()))), float(np.mean(losses)), dice


def get_split(config, run_dir):
    """Read the split file, or create and save it the first time."""
    cache_dir = Path(config["data"]["cache_dir"])
    available = cached_case_ids(cache_dir)
    if not available:
        raise RuntimeError(f"empty cache {cache_dir}: run `python src/data_audit.py --cache` first")
    cfg = config["split"]
    split_file = Path(cfg["split_file"]) if cfg.get("split_file") else None
    if split_file and split_file.exists():
        split = json.loads(split_file.read_text())
        log.info("using split %s", split_file)
    else:
        if cfg.get("val_id_regex"):  # fixed validation set, e.g. all LCTSC-Test-* cases
            allowed = [c for c in available if re.search(config["data"]["allowed_id_regex"], c)]
            val = [c for c in allowed if re.search(cfg["val_id_regex"], c)]
            split = {"train": [c for c in allowed if c not in val], "val": val}
        else:
            split = make_split(available, cfg["val_per_site"], cfg["seed"])
        if split_file:
            save_json(split, split_file)
    missing = set(split["train"] + split["val"]) - set(available)
    if missing:
        raise RuntimeError(f"split contains cases that are not cached: {sorted(missing)}")
    if set(split["train"]) & set(split["val"]):
        raise RuntimeError("the same patient is in train and val")
    save_json({**split, "seed": cfg["seed"]}, run_dir / "split.json")
    log.info("split: %d train / %d val, val=%s", len(split["train"]), len(split["val"]), split["val"])
    return split


def save_history(history, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in history for k in row}))
        writer.writeheader()
        writer.writerows(history)


def parse_overrides(items):
    """["train.lr=3e-4", "seed=43"] -> {"train": {"lr": 0.0003}, "seed": 43}; values parsed as YAML."""
    overrides = {}
    for item in items:
        key, value = item.split("=", 1)
        value = yaml.safe_load(value)
        if isinstance(value, str):
            try:
                value = float(value)  # YAML 1.1 reads 3e-4 as a string
            except ValueError:
                pass
        node = overrides
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a 3D U-Net")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--name", help="run name (default: name in the config)")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. train.lr=3e-4 seed=43 (values parsed as YAML)")
    args = parser.parse_args(argv)

    config = load_config(args.config, parse_overrides(args.set))
    if args.max_epochs:
        config["train"]["epochs"] = args.max_epochs
    run_dir = Path(config["paths"]["experiments_dir"]) / (args.name or config["name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir / "train.log")
    save_json(config, run_dir / "config_resolved.json")
    save_json(environment_info(), run_dir / "environment.json")

    tc = config["train"]
    set_seed(config["seed"], tc.get("deterministic", False))
    device = get_device(tc.get("device", "auto"))
    amp = bool(tc.get("amp", True)) and device == "cuda"
    split = get_split(config, run_dir)

    patch_shape = tuple(tc["patch_size"])
    cache_dir = Path(config["data"]["cache_dir"])
    dataset = PatchDataset(cache_dir, split["train"], patch_shape, tc["iters_per_epoch"] * tc["batch_size"],
                           tc["fg_prob"], AugmentationConfig.from_config(config["augmentation"]),
                           tuple(config["preprocessing"]["window"]), seed=config["seed"])
    sampler = EpochSampler(len(dataset))
    loader = DataLoader(dataset, batch_size=tc["batch_size"], sampler=sampler, num_workers=tc["num_workers"],
                        pin_memory=device == "cuda", drop_last=True, persistent_workers=tc["num_workers"] > 0)
    val_cases = load_cached_cases(cache_dir, split["val"])

    model = build_model(config["model"])
    n_params = count_parameters(model)
    shapes = describe_shapes(model, patch_shape)
    (run_dir / "tensor_shapes.txt").write_text("\n".join(shapes) + f"\nparameters: {n_params}\n")
    log.info("model %s, %.2f M parameters\n%s", config["model"], n_params / 1e6, "\n".join(shapes))
    model.to(device)

    loss_fn = SegmentationLoss.from_config(config["loss"])
    optimizer = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=tc["lr_factor"],
                                                           patience=tc["lr_patience"])
    # optional per-iteration cosine decay with linear warm-up; the default (plateau) is the original setting
    cosine = tc.get("scheduler", "plateau") == "cosine"
    if cosine:
        total, warmup = tc["epochs"] * tc["iters_per_epoch"], int(tc.get("warmup_iters", 0))
        floor = float(tc.get("min_lr_ratio", 0.01))

        def lr_lambda(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * progress))

        iter_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_dice, best_epoch, bad_validations = -1.0, -1, 0
    history = []
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        sampler.set_epoch(epoch)
        start, loss_sum, dice_sum = time.time(), 0.0, 0.0
        for images, masks in loader:
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                outputs = model(images)
            outputs = [o.float() for o in outputs] if isinstance(outputs, list) else outputs.float()
            loss = loss_fn(outputs, masks)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {loss.item()} at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 12.0))
            scaler.step(optimizer)
            scaler.update()
            if cosine:
                iter_scheduler.step()
            main_logits = outputs[0] if isinstance(outputs, list) else outputs
            loss_sum += float(loss.detach())
            dice_sum += float(soft_dice(main_logits.detach(), masks).mean())
        n = len(loader)
        row = {"epoch": epoch, "train_loss": loss_sum / n, "train_soft_dice": dice_sum / n,
               "lr": optimizer.param_groups[0]["lr"], "time_s": round(time.time() - start, 1)}

        if epoch % tc["val_every"] == 0 or epoch == tc["epochs"]:
            val_dice, val_loss, per_patient = evaluate(model, val_cases, loss_fn, patch_shape,
                                                       tc.get("val_overlap", 0.5), device, amp)
            row.update(val_dice=val_dice, val_loss=val_loss, val_min_dice=min(per_patient.values()))
            if not cosine:
                scheduler.step(val_dice)
            if val_dice > best_dice + 1e-5:
                best_dice, best_epoch, bad_validations = val_dice, epoch, 0
                torch.save({"model": model.state_dict(), "cfg": config, "epoch": epoch, "val_dice": val_dice,
                            "val_per_patient": per_patient, "split": split}, run_dir / "best.pt")
            else:
                bad_validations += 1
            log.info("ep %3d loss %.4f | val loss %.4f meanDice %.4f (min %.4f) | best %.4f@%d | lr %.1e | %.0fs",
                     epoch, row["train_loss"], val_loss, val_dice, row["val_min_dice"], best_dice, best_epoch,
                     row["lr"], row["time_s"])
        else:
            log.info("ep %3d loss %.4f softDice %.4f | %.0fs", epoch, row["train_loss"], row["train_soft_dice"],
                     row["time_s"])
        history.append(row)
        torch.save({"model": model.state_dict(), "cfg": config, "epoch": epoch, "split": split}, run_dir / "last.pt")
        if bad_validations >= tc["early_stop_patience"]:
            log.info("early stopping at epoch %d", epoch)
            break

    save_history(history, run_dir / "history.csv")
    plot_training_curves(history, run_dir / "training_curves.png")
    save_json({"best_val_mean_dice@0.5": best_dice, "best_epoch": best_epoch, "parameters": n_params,
               "train_time_min": round(sum(r["time_s"] for r in history) / 60, 1),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None},
              run_dir / "train_summary.json")
    log.info("best validation Dice %.4f at epoch %d", best_dice, best_epoch)


if __name__ == "__main__":
    main()
