# Post-submission research: auditing and improving the CR3D-UNet

This folder is a **separate research experiment, not a revised submission**. The submitted model
(`experiments/E4_cr3d_unet_full_data`), its predictions, checkpoints and evaluation results are
unchanged and tagged `submission-v1` in git. All research work is on the local branch
`research/lung-seg-improvements`.

**Data rule.** Only LCTSC data is used. No hidden-test image, prediction, score, leaderboard
result or hidden-dataset property is used to choose or tune anything. `research/common.py`
refuses any case that is not an LCTSC case (`forbid_hidden`, tested).

## 1. Evaluation protocol

| Set | Patients | Role |
|---|---|---|
| dev-train | 27 LCTSC-Train (9 per site) | training |
| dev-val | 9 LCTSC-Train (3 per site), `dataset/split_holdout_seed42.json` | checkpoint selection, inference-setting selection |
| held-out | 24 LCTSC-Test (8 per site) | reporting only |

* Every research model is trained on the 27 and never sees the 24 held-out patients. Results are
  reported for `last.pt` (fixed final epoch, no selection) and `best.pt` (selected on dev-val).
* The submitted model was trained on all 36 and **selected on the 24**, so its 0.9737 on the 24 is
  optimistic. It is shown for reference only. Fair comparisons use the 27/9 runs (E1–E4).
* Comparisons are paired, on the same patients. A difference is reported as the mean
  per-patient difference with a 95 % bootstrap CI (10 000 resamples) and the count of wins/losses.
* Metrics per patient on the original CT grid: Dice, IoU, recall, precision, HD95, HD100, ASSD,
  surface Dice (NSD) at 1 and 2 mm, FP and FN volume (mL), relative volume error, number of
  connected components.
* The 24 held-out patients have been looked at for every variant below, so they are not a
  pristine test set any more. To limit selection on them, settings are chosen on dev-val
  by a rule fixed in advance (≥ 0.002 mean Dice gain), and every variant is reported, not only the best.

## 2. Hardware and cost

RTX 5070 Ti Laptop (12 GB), 24 CPU threads, 30 GB RAM. One 30-epoch training of the 5.8 M-parameter
model (batch 4, 64×160×160 patches, AMP) takes about 44 min and 6.5 GB of GPU memory. Inference
takes about 0.8 s per patient on the GPU (0.8 GB).

## 3. Audit: verified findings

Numbers are measured with the scripts named; "hypothesis" marks what is not yet tested.

1. **The baseline reproduces.** E1 0.9728, E4 0.9731, submitted 0.9737 on the 24 (`eval_full.py`),
   identical to the earlier `results/final_model_comparison.csv`.
2. **Errors are boundary errors.** 85 % of the misclassified voxels lie within 3.5 mm of the
   reference surface, about two voxels on the 1.5 mm grid. FN within 1 mm alone is 36 % of all errors.
   Errors more than 5 mm from the surface make up 6.4 % (`error_anatomy.py`, E4, held-out).
   Surface Dice at 1 mm is only 0.80 while Dice is 0.973.
3. **The working grid is not the main limit.** Ground truth → 2.5×1.5×1.5 mm → original grid
   gives Dice 0.991 (nearest, as in the cache), 0.993 with area-aware downsampling, and 0.9965
   on a 2.5×1.0×1.0 mm grid (`resampling_ceiling.py`). The model is 0.018 below the ceiling of its own grid.
4. **A large, consistent site effect.** Held-out Dice by site: S1 0.986, S2 0.959, S3 0.974, almost
   the same for E1, E4 and the submitted model. The grid ceiling is the same for S1 and S2 (0.991).
   E4 fits its own **training** patients no better (S1 0.987, S2 0.969, S3 0.973), and under-segments
   S2 by −3.9 % volume on training data. The model is not overfitting. It cannot match the S2 labels.
5. **Why S2 is different** (`results/research/figures/site_boundary_S1_vs_S2.png`). S2 scans have a
   softer reconstruction kernel. S2 reference contours lie about a voxel outside the visible lung edge:
   the median HU just inside the reference boundary is −330 in S2 and −480 in S1. The voxels the
   model misses have a median of −154 HU (pleura, partial volume). The model also includes some hilar
   vessels that the S2 reference excludes. Part of the S2 gap is therefore **annotation convention**,
   not visual failure. Raising LCTSC Dice further may mean learning annotator style. That would not
   help a new site such as the hidden LUNG1 set.
6. **Checkpoint choice under a constant LR is noisy.** The plateau scheduler never reduced the LR.
   The validation Dice of the submitted model swings between 0.940 and 0.974 from one validation to
   the next, and its selected epoch is the maximum of that noisy series. E1's last epoch scores
   0.9702 on the 24 with a worst patient of 0.877, while its selected epoch scores 0.9728.
7. **Robustness** (`robustness.py`, E4, held-out, paired Δ Dice vs clean). Unaffected by Gaussian
   noise of 25–50 HU, 1 mm blur, ±50 HU shift or contrast 0.85 (|Δ| ≤ 0.0005). Sensitive to 2 mm blur
   (−0.0040 [−0.0060, −0.0023], worst patient 0.925), 2× thicker slices (−0.0017 [−0.0034, −0.0005])
   and contrast 1.15 (−0.0019, CI includes 0).
8. **One failure is outside the body.** S2-204's HD95 of 94–117 mm comes from predictions in the
   air beside the arm, outside the patient.

### Ranked weaknesses

| # | Weakness | Evidence | Expected value of fixing |
|---|---|---|---|
| 1 | Boundary placement, mostly a site-dependent contour convention (S2) | findings 2, 4, 5 | high on LCTSC; uncertain for new sites |
| 2 | Unstable optimisation and checkpoint selection under a constant LR | finding 6 | reliability; small mean gain |
| 3 | Sensitivity to blur and thick slices (domain shift) | finding 7 | robustness on new scanners |
| 4 | Predictions outside the body | finding 8 | large HD95 gain, tiny Dice gain |
| 5 | Grid resolution | finding 3 | ≤ 0.005 ceiling gain |

## 4. Experiments

All runs: the E4 architecture (custom residual 3D U-Net, SE, deep supervision, 5.76 M parameters),
seed 42 unless stated, 30 epochs × 250 iterations, batch 4. Tracker:
`results/research/experiment_tracker.csv` (one row per run, set and variant; per-patient CSVs in
`results/research/per_patient/`).

### 4.1 Inference-only variants (no training; E4, chosen on dev-val, reported on held-out)

| Variant | dev-val Δ Dice | held-out Dice | held-out Δ [95 % CI] | held-out HD95 (mm) |
|---|---|---|---|---|
| default (0.5, none) | – | 0.9731 | – | 6.59 |
| threshold 0.4 | +0.0004 | 0.9736 | +0.0005 [−0.0008, +0.0018] | 7.09 |
| threshold 0.6 | −0.0023 | 0.9706 | −0.0025 [−0.0035, −0.0015] | 3.59 |
| largest components (lcc) | **−0.0033** | 0.9739 | +0.0007 [+0.0000, +0.0021] | 2.80 |
| body mask | +0.0000 | 0.9738 | +0.0006 [−0.0000, +0.0018] | **2.83** |
| L–R flip TTA | +0.0003 | 0.9734 | +0.0002 [−0.0001, +0.0007] | 2.89 |
| 75 % window overlap | +0.0004 | 0.9730 | −0.0001 [−0.0010, +0.0006] | 7.14 |

No variant passes the 0.002 rule on dev-val. LCC removes a real lung part on one dev-val patient,
which is why it is unsafe. The **body mask** is safe by construction: it can only delete voxels
outside the patient. It has no effect on dev-val and lowers the held-out HD95 from 6.6 to 2.8 mm. It is
recommended as an anatomical constraint, not as a Dice improvement.

### 4.2 Training experiments

Results are filled in from `results/research/experiment_tracker.csv` as runs finish.
See section 5 for the summary table.

## 5. Results summary

(see the end of this file, regenerated by `python research/summary.py`)

## 6. Reproduce

```bash
python research/eval_full.py --runs E1_plain_unet E4_cr3d_unet E4_cr3d_unet_full_data   # baselines
python research/resampling_ceiling.py
python research/error_anatomy.py --run E4_cr3d_unet --set heldout
python research/robustness.py --runs E4_cr3d_unet
python research/build_cache.py --spacing 2.5 1.0 1.0 --out dataset/cache_2.5x1.0x1.0
bash research/queue.sh configs/research/R01_cosine.yaml configs/research/R00_baseline_seed43.yaml \
                       configs/research/R03_appearance_aug.yaml configs/research/R02_grid1mm.yaml
python research/compare.py E4_cr3d_unet__best__heldout__t0.5_none_ov0.5 R01_cosine__last__heldout__t0.5_none_ov0.5
python research/summary.py
python -m pytest -q tests
```
