"""Convert the LCTSC DICOM download to one <PatientID>.npz per patient (course format).

    image     HU volume, axes (Y, X, Z)
    pixel_dim SimpleITK spacing (sx, sy, sz) in mm
    <ROI>     uint8 mask per RTSTRUCT ROI, axes (Y, X, Z)

Only IDs matching --id-regex are converted (default: training patients only).
Needs SimpleITK, pydicom and rt-utils.

    python scripts/build_npz_from_dicom.py
"""
import argparse
import re
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_download_path(raw_root: Path, manifest_path: str) -> Path:
    """Map a (possibly Windows) path from the TCIA manifest onto the local download folder."""
    parts = PureWindowsPath(manifest_path).parts if "\\" in manifest_path else Path(manifest_path).parts
    lowercase_parts = [part.lower() for part in parts]
    first_part = lowercase_parts.index("lctsc") + 1 if "lctsc" in lowercase_parts else 0
    return raw_root.joinpath(*parts[first_part:])


def first_rtstruct_file(rtstruct_path: Path):
    """The RTSTRUCT file, or the first .dcm in its folder (ignoring macOS ._* files)."""
    if not rtstruct_path.is_dir():
        return rtstruct_path
    candidates = sorted(p for p in rtstruct_path.glob("*.dcm") if not p.name.startswith("._"))
    return candidates[0] if candidates else None


def main():
    import pydicom
    import SimpleITK as sitk
    from rt_utils import RTStructBuilder

    parser = argparse.ArgumentParser(description="DICOM to .npz")
    parser.add_argument("--metadata", default=str(PROJECT_ROOT / "dataset/metadata/metadata.csv"))
    parser.add_argument("--raw-root", default=str(PROJECT_ROOT / "dataset/lctsc"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "dataset/lctsc_npz"))
    parser.add_argument("--id-regex", default=r"^LCTSC-Train-")
    args = parser.parse_args()

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_root = Path(args.raw_root)
    metadata = pd.read_csv(args.metadata)
    for patient_id, series_rows in metadata.groupby("PatientID"):
        if not re.search(args.id_regex, patient_id):
            continue
        output_path = output_dir / f"{patient_id}.npz"
        if output_path.exists():
            print(f"[skip] {patient_id}: already converted")
            continue
        ct_dir = resolve_download_path(raw_root, series_rows[series_rows.Modality == "CT"].S5cmdManifestPath.iloc[0])
        rtstruct_path = resolve_download_path(
            raw_root, series_rows[series_rows.Modality == "RTSTRUCT"].S5cmdManifestPath.iloc[0])
        rtstruct_file = first_rtstruct_file(rtstruct_path)
        if not ct_dir.exists() or rtstruct_file is None:
            print(f"[!] {patient_id}: missing CT ({ct_dir}) or RTSTRUCT ({rtstruct_path})")
            continue

        series_id = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(ct_dir))[0]
        slice_files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(ct_dir), series_id)
        ct_image = sitk.ReadImage(slice_files)  # rescale slope/intercept applied -> HU
        hu_yxz = sitk.GetArrayFromImage(ct_image).astype(np.int16).transpose(1, 2, 0)  # (Z,Y,X) -> (Y,X,Z)

        # pass the slice list, not the folder, so rt-utils skips the ._* files
        dicom_series = [pydicom.dcmread(f) for f in slice_files]
        rtstruct = RTStructBuilder.create_from(dicom_series_path=dicom_series, rt_struct_path=str(rtstruct_file))
        roi_masks = {}
        for roi_name in rtstruct.get_roi_names():
            try:
                roi_masks[roi_name] = rtstruct.get_roi_mask_by_name(roi_name).astype(np.uint8)
            except Exception as error:
                print(f"[!] {patient_id}: ROI {roi_name}: {error}")
        np.savez_compressed(output_path, image=hu_yxz, pixel_dim=np.array(ct_image.GetSpacing()), **roi_masks)
        print(f"[ok] {patient_id} {hu_yxz.shape} spacing={ct_image.GetSpacing()} rois={sorted(roi_masks)}")


if __name__ == "__main__":
    main()
