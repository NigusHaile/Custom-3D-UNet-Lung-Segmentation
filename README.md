# CR3D-UNet: Channel-Recalibrated Residual 3D U-Net

3D U-Net for lung segmentation (left + right lung) in thoracic CT, trained from scratch on the
[LCTSC](https://doi.org/10.7937/K9/TCIA.2017.3R3FVZ08) data. Course project for *Physical Sensors and
Systems for Biomedical Imaging*, Università di Milano-Bicocca.

**CR3D** names the full model (experiment E4):

- **C**hannel-recalibrated: squeeze-and-excitation (SE) blocks reweight the feature channels of every block
- **R**esidual: each block adds its input back (identity shortcut), which eases training of the deep encoder
- **3D**: volumetric 3 × 3 × 3 convolutions on whole CT patches, not slice by slice

plus deep supervision (extra losses at 1/2 and 1/4 resolution) and dropout in the bottleneck. The
experiments E1–E4 build up to it one component at a time; E4_cr3d_unet_full_data trains it on all the data.

## Result

Final model, used for the hidden test: `experiments/E4_cr3d_unet_full_data`, the full CR3D-UNet trained on all 36
LCTSC-Train patients and validated on the 24 LCTSC-Test patients. Dice per patient on the original grid:

| | |
|---|---|
| Mean Dice | 0.9737 ± 0.0148 (bootstrap 95 % CI 0.968–0.979) |
| Median / min / max | 0.975 / 0.938 / 0.990 |
| HD95 / ASSD | 7.42 mm / 1.26 mm (HD95 2.66 mm without S2-204, see Limitations) |
| Threshold / post-processing | 0.5 / none |
| Parameters | 5.76 M |

It was chosen because it is trained on all the designated training patients (36 instead of 27) and has the highest mean
Dice when the models are compared on the same 24 patients, none of which was used to train any of them
(`python scripts/compare_final.py`, `results/final_model_comparison.csv`):

| Model | Training patients | Dice on the 24 LCTSC-Test patients |
|---|---|---|
| E1_plain_unet | 27 | 0.9728 ± 0.0162 |
| E4_cr3d_unet | 27 | 0.9731 ± 0.0149 |
| **E4_cr3d_unet_full_data** | 36 | **0.9737 ± 0.0148** |

The differences are within the uncertainty (full data − E1: +0.0009, 95 % CI −0.0006 to +0.0025), and the final model
chose its checkpoint on these patients, which favours it slightly. In the ablation on 9 patients (E1–E4 below) the added
components did not measurably help either (`results/experiment_comparison/comparison.csv`).

## Layout

```
app.py              Streamlit demo
configs/            config.yaml (= E4) and one file per experiment (E1-E4, E4 full data)
src/                the code
  data_audit.py       checks the data and builds the training cache
  train.py            training
  validate.py         validation, threshold choice, figures
  compare.py          paired comparison of runs
  inference.py        hidden-test prediction
  data_io.py, preprocessing.py, dataset.py, augmentation.py, model.py,
  losses.py, metrics.py, sliding_window.py, visualization.py, utils.py
scripts/            DICOM -> npz conversion, figures and checks (orientation, NIfTI headers,
                    mirrored inputs, final-model comparison), run_experiments.sh
tests/              pytest
notebooks/          run_pipeline.ipynb (same steps as the commands below)
docs/DESIGN.md      design choices in more detail
dataset/            data (not versioned)
experiments/        one folder per training run
results/            audit and comparison outputs
```

## Setup

```bash
pip install -r requirements.txt
pip install SimpleITK pydicom rt-utils     # only for the DICOM conversion
```

Data: the TCIA download in `dataset/lctsc/` and its `dataset/metadata/metadata.csv`; the hidden test in
`dataset/hidden_test_dataset/` and, optionally, its NIfTI copy in `dataset/hidden_test_nifti/`.

## Usage

```bash
python scripts/build_npz_from_dicom.py                          # DICOM -> dataset/lctsc_npz/<id>.npz
python src/data_audit.py --cache                               # audit + dataset/cache/
python src/train.py --config configs/experiments/E4_cr3d_unet_full_data.yaml    # final model
python src/validate.py --run experiments/E4_cr3d_unet_full_data
python src/compare.py --runs experiments/E1_plain_unet experiments/E4_cr3d_unet  # runs with the same validation patients
python scripts/compare_final.py                                # final model vs. E1 and E4 on the same 24 patients
python src/inference.py --test-dir dataset/hidden_test_prepared   # uses the final model; see "Hidden test" below
python scripts/check_orientation.py && python scripts/check_nifti_orientation.py && python scripts/flip_sensitivity.py
```

Demo web app (pick a patient or upload a CT, segment it, browse the slices, download the mask):

```bash
streamlit run app.py
```

Start it from the project root: `.streamlit/config.toml` raises the upload limit to 400 MB per file. The
model runs on the GPU; if PyTorch cannot use it, the sidebar shows the reason and the app falls back to the CPU
(same result, but a minute or more per scan). Streamlit Community Cloud has no GPU, so the deployed app always
runs on the CPU, and only offers "Upload" because the data is not in the repository.

`bash scripts/run_experiments.sh` runs audit, training, validation and comparison for E1-E4 and the final model.

## Method

**Preprocessing** (the same for training and test, and invertible):

1. transpose to (Z, Y, X)
2. crop to the body bounding box in Y/X (HU > −500, 15 mm margin); Z is never cropped
3. resample to 2.5 × 1.5 × 1.5 mm
4. window [−1000, 300] HU, scale to [0, 1]
5. zero-pad to a multiple of 16

All steps are saved per case (`geometry.json`). For prediction the soft scores are unpadded,
resampled back to the crop, pasted into a zero volume and then thresholded on the original grid.

**Model:** 5-level 3D U-Net (16-256 channels), residual blocks with squeeze-excitation, InstanceNorm,
LeakyReLU, strided convolutions, deep supervision at 1/2 and 1/4 resolution, Dropout3d 0.1 in the
bottleneck.

**Training:** 30 epochs × 250 batches of 4 patches (64 × 160 × 160), half of them centred on lung
voxels. Dice + BCE loss, Adam (lr 1e-4), LR halved on plateau, mixed precision. Augmentation in mm: rotation
(±10° axial, ±5° other), scale 0.9-1.1, translation ±10 mm, Gaussian noise up to 25 HU. No flips.
The checkpoint with the best mean validation Dice is kept.

**Validation:** Gaussian-weighted sliding window (50 % overlap). Threshold (0.3-0.7) and
post-processing (none / largest components / + hole filling) are searched on the validation
patients; anything other than 0.5 / none must gain at least 0.002 Dice. The choice and the checkpoint
hash are saved in `inference_config.json` and used unchanged for the test.

**Split:** by patient. E1–E4: only `LCTSC-Train-*` patients, 27 train / 9 validation (3 per site),
seed 42, saved in `dataset/split_holdout_seed42.json`. E4_cr3d_unet_full_data: all 36 `LCTSC-Train-*`
patients for training, the 24 `LCTSC-Test-*` patients for validation (`dataset/split_train36_val24.json`).

## Experiments

"E" = experiment. E1–E4 are an ablation ladder: each step adds one component, so a change in
Dice can be traced to that component. All runs: 30 epochs, same split, seed and preprocessing.

| Config | Model | Question it answers | Val. Dice (9 patients) |
|---|---|---|---|
| E1_plain_unet | plain blocks, max-pool | baseline | 0.9741 |
| E2_residual_unet | residual blocks, strided convolutions | do residual blocks help? | 0.9727 |
| E3_residual_attention_unet | E2 + attention gates on the skips | do attention gates help? | 0.9733 |
| E4_cr3d_unet | residual + SE + deep supervision (CR3D-UNet) | does the full model help? | 0.9720 |
| E4_cr3d_unet_full_data | E4 trained on all 36 LCTSC-Train patients, validated on the 24 LCTSC-Test patients | **final model** | 0.9737 on 24 other patients |

E4_cr3d_unet_full_data chooses its checkpoint and threshold on the 24 LCTSC-Test patients. No hidden-test
scan (LUNG1-*) is a copy of an LCTSC scan (see "Patient independence" below). Its validation patients differ from E1–E4, so it is reported
separately and not added to their paired comparison.

## Hidden test

Expected input: `<test-dir>/<patient>/ct.npy`. Output: `lung_mask.npy` in each patient folder (or under
`--out-dir`), same shape and axis order as `ct.npy`, uint8 0/1.

Axis order and spacing are read from `<patient>/meta.json` (`axis_order`, `pixel_dim`). If it is
missing, pass `--axis-order` and `--spacing SZ SY SX`; otherwise the run stops. All masks are reloaded
and checked at the end, and `ct.npy` is verified to be unchanged.

### The delivered release (`dataset/hidden_test_dataset/`)

10 patients (`LUNG1-001` … `LUNG1-010`), each with `ct.npy` (float64, HU, shape 512 × 512 × n) and
`pixdim.npy` = (sx, sy, sz) in mm (0.977 × 0.977 × 3.0). There is no `meta.json`: spacing is given,
**axis directions are not**. The notebook's last cell (section 5) does the following:

1. copies each CT, flipped along Y, to `dataset/hidden_test_prepared/<patient>/` with a `meta.json`
   (`axis_order: XYZ`, `pixel_dim` from `pixdim.npy`);
2. runs `inference.py` there with the final model (E4_cr3d_unet_full_data, threshold 0.5, no post-processing);
3. flips each mask back and saves it as `lung_mask.npy` **next to `ct.npy` in the release folder**;
4. reloads every mask and checks shape = `ct.npy` shape, uint8, values {0, 1}, non-empty, and that
   `ct.npy` / `pixdim.npy` are byte-identical to before (SHA-256).

**How the axis directions were determined.** The hidden test is also available as NIfTI
(`dataset/hidden_test_nifti/<patient>/CT.nii.gz`), but it does not state the directions either: in all 10 files
`qform_code` and `sform_code` are 0, which means "unknown". The voxels and the spacing are identical to `ct.npy` and
`pixdim.npy` (`python scripts/check_nifti_orientation.py`, `results/nifti_orientation.csv`). Viewers and libraries then
fill in a default orientation, which is not information about the patient.

The directions were therefore measured from the anatomy (spine = back, trachea = upper chest), not inferred from the
array shape. The method was first checked on the 36 training patients, whose true directions are stored in their
original DICOM files (`python scripts/check_orientation.py`, `results/orientation_check.csv`):

| Axis | Landmark | Training (DICOM known) | Hidden release |
|---|---|---|---|
| Y (front-back) | vertebral column behind the lungs | 36/36 correct | 10/10: posterior at **low** Y, i.e. reversed vs. training |
| Z (head-foot) | trachea (air between the lungs) in the upper chest | 36/36 correct | 10/10: superior at high Z, same as training |
| X (left-right) | heart left of the midline (indicative only) | 31/36 correct | 7/10: patient left at high X, same as training |

Left-right cannot be fixed reliably from anatomy, but it matters little: on the 24 validation patients,
mirroring the model input along one axis (prediction mirrored back) changes the mean Dice of the final model
as follows (`python scripts/flip_sensitivity.py`, `results/flip_sensitivity.csv`):

| Input | Mean Dice | Change |
|---|---|---|
| as trained | 0.9737 | |
| left-right mirrored | 0.9720 | −0.0016 |
| front-back mirrored | 0.9606 | −0.0131 |
| head-foot mirrored | 0.9608 | −0.0129 |

The two directions that matter are the two that the anatomy determines unambiguously. Whatever the
directions, the masks are always saved on the delivered index grid of `ct.npy`: every flip applied
before the model is undone afterwards. The directions are therefore a measured assumption: the release does not
state them and the instructor has not confirmed them.

### Patient independence

The release has no mapping to its source patients. The patient IDs differ (LUNG1-* vs. LCTSC-*), and comparing the
axial slices of the 10 hidden CTs with those of all 60 LCTSC CTs (correlation of 32 × 32 block means) found no
copied scan: the best match per hidden patient has a median slice correlation of 0.82-0.93, where a copy would
give about 1. This cannot exclude a different scan of the same patient; only the source-case mapping could, and the
instructor has not confirmed it.

## Tests

```bash
python -m pytest -q
```

## Limitations

- The checkpoint and threshold are chosen on the same 24 patients that are reported, so the estimate is slightly optimistic.
- The 1.5 mm in-plane grid is coarser than the original ~1 mm.
- In the worst case (LCTSC-Test-S2-204, Dice 0.938, HD95 117 mm) the model also marks a strip of air outside the body,
  next to the arm. Removing small components raises the mean Dice by 0.0012, less than the 0.002 fixed in advance for
  changing the settings, so it is not used. No such region is visible in the 10 hidden-test masks.
- Errors at the lung bases and hila: in the next hardest cases (S2-203, S3-203) the false-positive voxels have a median
  of about -430 and -370 HU, between lung (about -670) and soft tissue (about 0). At the lung bases this fits breathing
  blur and partial volume, where the position of the border is uncertain.
- Few cases with tumours, effusions or collapsed lung in the training set.
- Possible improvement: cross-validation over the training patients and averaging the resulting models. Averaging E1-E4
  on the 9 ablation patients changed the mean Dice by at most 0.0006.

## References

1. Yang J. et al. (2017). Data from Lung CT Segmentation Challenge. TCIA. doi:10.7937/K9/TCIA.2017.3R3FVZ08
2. Çiçek Ö. et al. (2016). 3D U-Net. MICCAI.
3. He K. et al. (2016). Deep residual learning for image recognition. CVPR.
4. Hu J. et al. (2018). Squeeze-and-excitation networks. CVPR.
5. Oktay O. et al. (2018). Attention U-Net. MIDL.
6. Isensee F. et al. (2021). nnU-Net. Nature Methods 18.
7. Taha A.A., Hanbury A. (2015). Metrics for evaluating 3D medical image segmentation. BMC Med Imaging 15:29.
