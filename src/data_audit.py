"""Dataset audit and training cache.

    python src/data_audit.py            # audit only
    python src/data_audit.py --cache    # audit and build dataset/cache/

For each case: shape, spacing, HU percentiles, ROIs, lung volume, and four alignment checks
  A1  mean HU inside the lung mask < -500
  A2  at least 85 % of mask voxels below -300 HU
  A3  per-slice mask area correlates better with the per-slice low-HU body area in the
      stored z order than reversed (catches flipped slice order)
  A4  the body crop keeps every lung voxel
Cases whose ID does not match data.allowed_id_regex are skipped. Identical CT content
under two IDs is reported as a duplicate. Output: results/audit/.
"""
import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from data_io import ct_fingerprint, list_cases, load_npz_case
from dataset import cache_case, site_of
from preprocessing import PreprocessingConfig, body_bbox, check_hu, to_slices
from utils import DEFAULT_CONFIG, environment_info, load_config, save_json, setup_logging
from visualization import plot_triplanar

log = logging.getLogger("audit")


def audit_metadata(csv_path):
    t = pd.read_csv(csv_path)
    ct = t[t.Modality == "CT"].copy()
    ct["role"] = ct.PatientID.str.extract(r"LCTSC-(Train|Test)-")[0]
    ct["site"] = ct.PatientID.map(site_of)
    return {"rows": len(t), "patients": int(t.PatientID.nunique()),
            "modalities_per_patient": t.groupby("PatientID").Modality.apply(lambda m: "+".join(sorted(m)))
                                       .value_counts().to_dict(),
            "duplicated_series_uids": int(t.SeriesInstanceUID.duplicated().sum()),
            "studies_per_patient_max": int(t.groupby("PatientID").StudyInstanceUID.nunique().max()),
            "by_role_site": ct.groupby(["role", "site"]).PatientID.nunique().unstack(fill_value=0).to_dict(),
            "train_ids": sorted(ct[ct.role == "Train"].PatientID),
            "test_ids": sorted(ct[ct.role == "Test"].PatientID),
            "ct_manufacturers": ct.Manufacturer.fillna("unknown").value_counts().to_dict()}


def slice_order_corr(ct, mask):
    """Correlation of per-slice lung area with low-HU body area, as stored and with z reversed."""
    body = np.stack([ndi.binary_fill_holes(s) for s in ct > -500])
    air = ((ct < -400) & body).sum((1, 2)).astype(float)
    lung = mask.sum((1, 2)).astype(float)
    if lung.std() == 0 or air.std() == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(lung, air)[0, 1]), float(np.corrcoef(lung, air[::-1])[0, 1])


def audit_case(case, config):
    ct, mask = case.ct, case.mask
    p_lo, p50, p_hi = np.percentile(ct[::2, ::4, ::4], [0.5, 50, 99.5])
    n = int(mask.sum())
    lung_hu = ct[mask > 0]
    corr, corr_rev = slice_order_corr(ct, mask)
    crop = body_bbox(ct, case.spacing, config.body_threshold_hu, config.crop_margin_mm)
    row = {"case_id": case.case_id, "site": site_of(case.case_id), "source_axes": case.source_axes,
           "delivered_shape": "x".join(map(str, case.source_shape)), "canonical_shape_zyx": "x".join(map(str, ct.shape)),
           "spacing_zyx_mm": ",".join(f"{s:.3f}" for s in case.spacing),
           "hu_p0.5": round(float(p_lo), 1), "hu_p50": round(float(p50), 1), "hu_p99.5": round(float(p_hi), 1),
           "hu_issues": "; ".join(check_hu(ct, case.case_id)), "rois": ",".join(case.roi_names),
           "lung_voxels": n, "lung_ml": round(n * float(np.prod(case.spacing)) / 1000, 1),
           "A1_mean_hu_in_mask": round(float(lung_hu.mean()), 1) if n else None,
           "A2_frac_mask_below_-300": round(float((lung_hu < -300).mean()), 4) if n else None,
           "A3_corr": round(corr, 3), "A3_corr_reversed": round(corr_rev, 3),
           "A4_crop_retention": round(int(mask[to_slices(crop)].sum()) / n, 6) if n else 1.0,
           "crop_zyx": str(crop), "fingerprint": ct_fingerprint(ct)}
    row["alignment_ok"] = bool(n > 0 and row["A1_mean_hu_in_mask"] < -500 and row["A2_frac_mask_below_-300"] >= 0.85
                               and (np.isnan(corr) or corr >= corr_rev) and row["A4_crop_retention"] == 1.0)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit the dataset and build the cache")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--cache", action="store_true", help="build the preprocessed training cache")
    parser.add_argument("--qc-figures", type=int, default=6)
    parser.add_argument("--allow-failed-alignment", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    data = config["data"]
    out_dir = Path(config["paths"]["results_dir"]) / "audit"
    setup_logging(out_dir / "audit.log")
    prep = PreprocessingConfig.from_config(config["preprocessing"])
    save_json(environment_info(), out_dir / "environment.json")

    meta = None
    if Path(data["metadata_csv"]).exists():
        meta = audit_metadata(data["metadata_csv"])
        save_json(meta, out_dir / "metadata_audit.json")
        log.info("metadata: %d patients, role x site: %s", meta["patients"], meta["by_role_site"])

    allowed = re.compile(data["allowed_id_regex"])
    found = list_cases(data["train_dir"])
    log.info("%d cases in %s", len(found), data["train_dir"])
    rows, excluded = [], []
    for case_id, path in found:
        if not allowed.search(case_id):
            excluded.append(case_id)
            log.warning("skipping %s (does not match %s)", case_id, data["allowed_id_regex"])
            continue
        try:
            case = load_npz_case(path)
        except Exception as e:
            log.error("cannot load %s: %s", case_id, e)
            rows.append({"case_id": case_id, "load_error": str(e)})
            continue
        row = audit_case(case, prep)
        rows.append(row)
        log.info("%s %s spacing=%s lung=%s mL ok=%s", case_id, row["canonical_shape_zyx"], row["spacing_zyx_mm"],
                 row["lung_ml"], row["alignment_ok"])
        if len(rows) <= args.qc_figures:
            plot_triplanar(case.ct, case.spacing, out_dir / "qc" / f"{case_id}_ct_mask.png", f"QC {case_id}",
                           reference=case.mask)
        if args.cache:
            if row["alignment_ok"] or args.allow_failed_alignment:
                geo = cache_case(case, prep, data["cache_dir"], seed=config["seed"])
                log.info("  cached, model grid %s", geo.model_shape)
            else:
                log.error("  not cached: alignment checks failed")

    table = pd.DataFrame(rows)
    if "fingerprint" in table:
        dup = table.fingerprint.duplicated(keep=False)
        if dup.any():
            log.error("same CT stored under several IDs: %s", table.case_id[dup].tolist())
        table["duplicate_content"] = dup
    table.to_csv(out_dir / "dataset_audit.csv", index=False)
    summary = {"n_found": len(found), "n_admitted": len(table), "excluded_ids": excluded,
               "n_alignment_ok": int(table.get("alignment_ok", pd.Series(dtype=bool)).fillna(False).sum()),
               "spacing_unique": sorted(table.spacing_zyx_mm.dropna().unique().tolist())
               if "spacing_zyx_mm" in table else []}
    save_json(summary, out_dir / "audit_summary.json")
    log.info("summary: %s", summary)


if __name__ == "__main__":
    main()
