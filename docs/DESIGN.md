# Design notes

## Data and split

- E1-E4 use only the 36 `LCTSC-Train-*` patients (`data.allowed_id_regex`), split by patient before
  any resampling or patch extraction: 3 validation patients per site (S1, S2, S3), 27 train / 9 val,
  seed 42, stored in `dataset/split_holdout_seed42.json` so that every experiment uses the same patients.
- E4_cr3d_unet_full_data trains E4 on all 36 `LCTSC-Train-*` patients and validates it on the 24
  `LCTSC-Test-*` patients (`dataset/split_train36_val24.json`). No hidden-test scan (`LUNG1-*`) is a
  copy of one of the 60 LCTSC scans; see "Patient independence" in the README for what this does not prove.
- `data_audit` checks every case before it is cached:
  - A1: mean HU in the lung mask < −500
  - A2: at least 85 % of mask voxels < −300 HU
  - A3: slice order consistent with the CT
  - A4: the body crop keeps all lung voxels
  It also flags identical CT content stored under two IDs.

## Preprocessing

| Step | Forward | Inverse |
|---|---|---|
| 1 | transpose to (Z, Y, X) | transpose back |
| 2 | body crop in Y/X: HU > −500, opening, largest component, 15 mm margin | paste into zeros |
| 3 | resample to 2.5 × 1.5 × 1.5 mm (trilinear CT, nearest mask) | trilinear on the scores |
| 4 | window [−1000, 300] HU → [0, 1] | – |
| 5 | zero-pad (0 = air) to a multiple of 16 and at least the patch size | remove padding |

Spacing always comes from the file metadata. Thresholding happens after the scores are back on the
original grid, which gives better boundaries than resampling a binary mask (`tests/test_geometry.py`).

## Network

Patch 64 × 160 × 160 voxels = 160 × 240 × 240 mm.

| Stage | Output (C, Z, Y, X) |
|---|---|
| enc0 | 16, 64, 160, 160 |
| enc1 | 32, 32, 80, 80 |
| enc2 | 64, 16, 40, 40 |
| enc3 | 128, 8, 20, 20 |
| bottleneck | 256, 4, 10, 10 |
| dec3 … dec0 | back to 16, 64, 160, 160 |
| head | 1, 64, 160, 160 |

- Residual block: `act(norm(conv(act(norm(conv(x))))) * SE + shortcut(x))`, shortcut = identity or
  1×1×1 convolution.
- InstanceNorm, because with 4 patches per batch the batch statistics are noisy.
- Squeeze-excitation adds about 0.5 % parameters.
- E1 plain U-Net → E2 + residual blocks → E3 + attention gates → E4 residual + SE + deep supervision
  (CR3D-UNet). On 9 validation patients E1-E4 lie within 0.002 Dice of each other, so none of the
  added components helped measurably. The final model is E4 trained on all 36 LCTSC-Train patients
  (E4_cr3d_unet_full_data); see "Result" in the README for the comparison on the same 24 patients.
- Deep-supervision heads at 1/2 and 1/4 resolution, loss weights 1, 0.5, 0.25; training only.
- E1-E4 have 5.65-5.76 M parameters, so model size is not what differs between them.

## Loss and optimisation

- Soft Dice per patch, `(2 Σ y p + 1) / (Σ y + Σ p + 1)`, plus BCE. BCE still gives a gradient on
  patches without lung, where soft Dice is almost flat.
- 30 epochs of 250 batches of 4 patches; Adam, lr 1e-4; LR × 0.5 after 5 validations without
  improvement; early stop after 12 (not reached in 30 epochs); gradient clipping at 12; mixed precision.
- Validation every 2 epochs on full volumes; the checkpoint is chosen on mean patient Dice at
  threshold 0.5 on the original grid.

## Sampling and augmentation

- Patient drawn uniformly; patch centre on a lung voxel with probability 0.5, otherwise anywhere, so
  that background (body wall, abdomen, trachea) is also seen.
- Affine transform defined in mm, so rotations are correct on anisotropic voxels: rotation ±10°
  around z and ±5° around x/y, scale 0.9-1.1, translation ±10 mm. Gaussian noise σ 0-25 HU.
- No left-right flips (heart and lobes are not symmetric), no elastic or intensity warps.

## Threshold and post-processing

Grid: threshold 0.3-0.7 × {none, remove components smaller than 10 % of the largest, the same + hole
filling per slice}. Chosen on validation; a non-default setting needs +0.002 Dice. Frozen in
`inference_config.json` together with the checkpoint SHA-256. The reliability diagram shows how well
the sigmoid outputs are calibrated.

## Hidden test: axis directions

Neither `ct.npy` nor its NIfTI copy states the axis directions (`qform_code` = `sform_code` = 0 in all 10 files), so they
are measured from the anatomy with landmarks that were checked on the 36 training patients. Y is reversed with respect to
the training data: the input is flipped before the model and the mask is flipped back. Details and the effect of a wrong
direction are in the README.

## Evaluation

Dice per patient on the original grid, then the mean over patients (both empty → 1, one empty → 0).
Also SD, median, min, max, bootstrap CI over patients, sensitivity, precision, HD95 and ASSD. Dice is
dominated by the large lung volume, so HD95 and the overlay at the slice with the most errors are
reported as well.
