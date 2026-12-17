"""Streamlit demo: segment the lungs in one CT and look at the result.

    streamlit run app.py        (from the project root, so .streamlit/config.toml raises the upload limit)

Inputs: a hidden-test case from dataset/hidden_test_dataset, an LCTSC .npz, or an upload of
ct.npy + pixdim.npy (several hundred MB is fine) or one .npz. The downloaded mask has the same
shape, axis order and direction as the uploaded ct.npy.
"""
import hashlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
from numpy.f2py import main

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data_io import CaseData, from_canonical, load_npz_case, spacing_to_canonical, to_canonical  # noqa: E402
from metrics import segmentation_metrics  # noqa: E402
from model import load_checkpoint  # noqa: E402
from preprocessing import PreprocessingConfig, postprocess, preprocess, scores_to_original  # noqa: E402
from sliding_window import predict_scores  # noqa: E402
from utils import EXPERIMENTS_DIR, PROJECT_ROOT  # noqa: E402

NPZ_DIR = PROJECT_ROOT / "dataset" / "lctsc_npz"
HIDDEN_DIR = PROJECT_ROOT / "dataset" / "hidden_test_dataset"
WINDOW = (-1000, 400)

# Layouts of a ct.npy: axis order of the array and the axes stored reversed with respect to the
# training data (LPS: Y runs anterior -> posterior, table at high Y). The hidden-test release is
# (X, Y, Z) with Y running posterior -> anterior. pixdim.npy is always (sx, sy, sz) in mm.
LAYOUTS = {"Hidden-test release: (X, Y, Z), Y reversed": ("XYZ", "Y"),
           ".npz layout: (Y, X, Z)": ("YXZ", ""),
           "Custom": None}

st.set_page_config(page_title="Lung segmentation demo", layout="wide")


def validated_runs():
    """Runs with a frozen inference config and a validation summary, best validation Dice first."""
    runs = {}
    for cfg in EXPERIMENTS_DIR.glob("*/inference_config.json"):
        summary = cfg.parent / "validation" / "summary.json"
        if summary.exists() and (cfg.parent / "best.pt").exists():
            runs[cfg.parent] = json.loads(summary.read_text())["mean_dice"]
    return sorted(runs, key=runs.get, reverse=True), runs


def make_case(case_id, ct, pixdim, axis_order, flipped=""):
    """CaseData from an array in any axis order; `flipped` lists the source axes to reverse (e.g. "Y")."""
    if ct.ndim != 3:
        raise ValueError(f"expected a 3-D CT array, got shape {ct.shape}")
    pixdim = np.asarray(pixdim, dtype=float).ravel()
    if pixdim.size != 3 or not np.all(pixdim > 0):
        raise ValueError(f"spacing must be three positive numbers (sx, sy, sz), got {pixdim}")
    flip_axes = [axis_order.index(a) for a in flipped]
    ct_std = np.flip(ct, axis=flip_axes) if flip_axes else ct
    return CaseData(case_id, to_canonical(ct_std.astype(np.float32), axis_order),
                    spacing_to_canonical(pixdim, "XYZ"), axis_order, tuple(ct.shape),
                    notes=[f"flipped:{flipped}"])


def to_source_layout(pred, case):
    """Mask back in the exact shape, axis order and direction of the input array."""
    out = from_canonical(pred, case.source_axes)
    flipped = next((n.split(":", 1)[1] for n in case.notes if n.startswith("flipped:")), "")
    if flipped:
        out = np.flip(out, axis=[case.source_axes.index(a) for a in flipped])
    out = np.ascontiguousarray(out).astype(np.uint8)
    assert out.shape == case.source_shape
    return out


@st.cache_resource(max_entries=2)
def load_hidden_case(case_dir):
    case_dir = Path(case_dir)
    axis_order, flipped = LAYOUTS["Hidden-test release: (X, Y, Z), Y reversed"]
    return make_case(case_dir.name, np.load(case_dir / "ct.npy"), np.load(case_dir / "pixdim.npy"),
                     axis_order, flipped)


@st.cache_resource
def load_run(run_dir, device):
    frozen = json.loads((Path(run_dir) / "inference_config.json").read_text())
    model, ckpt = load_checkpoint(Path(run_dir) / "best.pt", device)
    summary_path = Path(run_dir) / "validation" / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return model, frozen, ckpt["split"], summary


@st.cache_resource(max_entries=3)
def load_case_file(path):
    with np.load(path) as f:
        has_lungs = {"Lung_L", "Lung_R"} <= set(f.files)
    return load_npz_case(path, need_mask=has_lungs)


def case_from_npz_upload(upload):
    with tempfile.NamedTemporaryFile(suffix=".npz") as tmp:
        tmp.write(upload.getvalue())
        tmp.flush()
        with np.load(tmp.name) as f:
            has_lungs = {"Lung_L", "Lung_R"} <= set(f.files)
        case = load_npz_case(tmp.name, need_mask=has_lungs)
    case.case_id = Path(upload.name).stem
    return case


def split_npy_uploads(uploads):
    """Sort uploaded .npy files into the CT (3-D) and the spacing (3 numbers, e.g. pixdim.npy)."""
    ct, pixdim, ct_name = None, None, None
    for up in uploads:
        arr = np.load(io.BytesIO(up.getvalue()))
        if arr.ndim == 3:
            if ct is not None:
                raise ValueError("more than one 3-D array uploaded; upload one ct.npy at a time")
            ct, ct_name = arr, up.name
        elif arr.size == 3:
            pixdim = arr
        else:
            raise ValueError(f"{up.name}: shape {arr.shape} is neither a CT (3-D) nor a spacing (3 values)")
    return ct, ct_name, pixdim


def segment(case, run_dir, device):
    model, frozen, _, _ = load_run(run_dir, device)
    model_ct, _, geo = preprocess(case, PreprocessingConfig.from_config(frozen["preprocessing"]))
    scores = predict_scores(model, model_ct, tuple(frozen["patch_size"]), frozen["overlap"], device,
                            amp=device == "cuda")
    scores = scores_to_original(scores, geo)
    return scores, postprocess(scores >= frozen["threshold"], frozen["postprocess"])


def show_slice(ax, img, ref, pred, aspect, flip):
    origin = "lower" if flip else "upper"  # z index 0 is the most inferior slice: put the head on top
    ax.imshow(img, cmap="gray", vmin=WINDOW[0], vmax=WINDOW[1], aspect=aspect, origin=origin,
              interpolation="nearest")
    if ref is not None:
        err = np.zeros(img.shape + (4,))
        err[(pred > 0) & (ref == 0)] = (1, 0, 0, 0.5)
        err[(pred == 0) & (ref > 0)] = (0, 0.4, 1, 0.5)
        ax.imshow(err, aspect=aspect, origin=origin, interpolation="nearest")
        if ref.any():
            ax.contour(ref, levels=[0.5], colors="lime", linewidths=0.8, origin=origin)
    elif pred.any():
        overlay = np.zeros(img.shape + (4,))
        overlay[pred > 0] = (1, 0.8, 0, 0.3)
        ax.imshow(overlay, aspect=aspect, origin=origin, interpolation="nearest")
    if pred.any():
        ax.contour(pred, levels=[0.5], colors="red", linewidths=0.8, origin=origin)
    ax.axis("off")


def views(case, pred, z, y, x):
    sz, sy, sx = case.spacing
    ref = case.mask
    panels = [("Axial", case.ct[z], None if ref is None else ref[z], pred[z], sy / sx, False),
              ("Coronal", case.ct[:, y], None if ref is None else ref[:, y], pred[:, y], sz / sx, True),
              ("Sagittal", case.ct[:, :, x], None if ref is None else ref[:, :, x], pred[:, :, x], sz / sy, True)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (name, img, r, p, aspect, flip) in zip(axes, panels):
        show_slice(ax, img, r, p, aspect, flip)
        ax.set_title(name)
    fig.tight_layout()
    return fig


# Lung segmentation
st.sidebar.title("Lung segmentation")
runs, run_dice = validated_runs()
if not runs:
    st.error("No validated run in experiments/. Train and run validate.py first.")
    st.stop()
run_dir = st.sidebar.selectbox("Model (best validation Dice first)", runs,
                               format_func=lambda p: f"{p.name} · Dice {run_dice[p]:.4f}")
devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
device = st.sidebar.radio("Device", devices, horizontal=True)
model, frozen, split, summary = load_run(str(run_dir), device)
if summary:
    st.sidebar.caption(f"Validation Dice {summary['mean_dice']:.4f} on {summary['n_patients']} patients · "
                       f"threshold {frozen['threshold']} · post-processing {frozen['postprocess']}")

hidden_cases = sorted(p for p in HIDDEN_DIR.glob("*") if (p / "ct.npy").exists() and (p / "pixdim.npy").exists()) \
    if HIDDEN_DIR.is_dir() else []
sources = (["Hidden test case"] if hidden_cases else []) + ["Dataset case", "Upload"]
source = st.sidebar.radio("Input", sources)
case = None
if source == "Hidden test case":
    chosen = st.sidebar.selectbox("Patient", hidden_cases, format_func=lambda p: p.name)
    st.sidebar.caption(f"From {HIDDEN_DIR.relative_to(PROJECT_ROOT)}: ct.npy (X, Y, Z, Y reversed) + pixdim.npy")
    try:
        case = load_hidden_case(str(chosen))
    except Exception as e:
        st.sidebar.error(f"Cannot read {chosen.name}: {e}")
elif source == "Dataset case":
    files = sorted(NPZ_DIR.glob("*.npz"))
    if not files:
        st.sidebar.warning(f"No .npz files in {NPZ_DIR}")
    else:
        val_ids = set(split.get("val", []))
        train_ids = set(split.get("train", []))
        only_val = st.sidebar.checkbox("Only validation patients", value=True,
                                       help="Training patients were seen by the model, so their Dice is optimistic.")
        if only_val:
            files = [f for f in files if f.stem in val_ids]

        def label(p):
            return p.stem + (" (val)" if p.stem in val_ids else " (train)" if p.stem in train_ids else "")

        chosen = st.sidebar.selectbox("Patient", files, format_func=label)
        if chosen is not None:
            case = load_case_file(str(chosen))
else:
    uploads = st.sidebar.file_uploader(
        "CT volume", type=["npz", "npy"], accept_multiple_files=True,
        help="ct.npy (HU) together with pixdim.npy (sx, sy, sz in mm), or one .npz in the course format "
             "(image, pixel_dim, optional Lung_L/Lung_R)")
    npz = [u for u in uploads if u.name.endswith(".npz")]
    npy = [u for u in uploads if u.name.endswith(".npy")]
    try:
        if npz and npy or len(npz) > 1:
            raise ValueError("upload either one .npz, or ct.npy + pixdim.npy")
        if npz:
            case = case_from_npz_upload(npz[0])
        elif npy:
            ct, ct_name, pixdim = split_npy_uploads(npy)
            if ct is None:
                raise ValueError("no 3-D CT among the uploaded .npy files; add ct.npy")
            layout = st.sidebar.selectbox("Layout of ct.npy", list(LAYOUTS))
            if LAYOUTS[layout] is None:
                axis_order = st.sidebar.text_input("Axis order of the array", "XYZ").upper()
                flipped = "".join(a for a in "XYZ" if st.sidebar.checkbox(
                    f"{a} reversed vs. LPS training data", value=False, key=f"flip_{a}"))
            else:
                axis_order, flipped = LAYOUTS[layout]
            if pixdim is None:
                text = st.sidebar.text_input("No pixdim.npy uploaded: spacing sx, sy, sz in mm", "0.977, 0.977, 3.0")
                pixdim = [float(v) for v in text.split(",")]
            else:
                st.sidebar.caption(f"spacing from pixdim.npy: {', '.join(f'{v:.3f}' for v in np.ravel(pixdim))} mm")
            case_id = Path(ct_name).stem if Path(ct_name).stem.lower() != "ct" else "uploaded_ct"
            case = make_case(case_id, ct, pixdim, axis_order, flipped)
    except Exception as e:
        st.sidebar.error(f"Cannot read the upload: {e}")
        case = None

# 3D Custom Lung Segmentation Model
st.title("3D Custom Lung Segmentation Model")
if case is None:
    st.info("Choose a patient or upload a CT in the sidebar.")
    st.stop()

nz, ny, nx = case.ct.shape
st.write(f"**{case.case_id}** · {nz} × {ny} × {nx} voxels (Z, Y, X) · spacing "
         f"{' × '.join(f'{s:.2f}' for s in case.spacing)} mm")

key = (str(run_dir), device, case.case_id, hashlib.md5(case.ct[::4, ::8, ::8].tobytes()).hexdigest())
if st.session_state.get("key") != key:
    st.session_state.pop("result", None)
if st.button("Segment", type="primary") or "result" in st.session_state:
    if "result" not in st.session_state:
        with st.spinner(f"Running the model on {device}..."):
            start = time.time()
            scores, pred = segment(case, str(run_dir), device)
            seconds = time.time() - start
            m = segmentation_metrics(pred, case.mask, case.spacing) if case.mask is not None else None
            st.session_state.update(key=key, result=(scores, pred, seconds, m))
    scores, pred, seconds, m = st.session_state["result"]

    voxel_ml = float(np.prod(case.spacing)) / 1000
    cols = st.columns(5)
    cols[0].metric("Lung volume", f"{pred.sum() * voxel_ml / 1000:.2f} L")
    cols[1].metric("Time", f"{seconds:.1f} s")
    if m is not None:
        cols[2].metric("Dice", f"{m['dice']:.4f}")
        cols[3].metric("HD95", f"{m['hd95_mm']:.1f} mm")
        cols[4].metric("Reference volume", f"{case.mask.sum() * voxel_ml / 1000:.2f} L")

    center = [int(np.median(i)) for i in np.nonzero(pred)] if pred.any() else [nz // 2, ny // 2, nx // 2]
    c1, c2, c3 = st.columns(3)
    z = c1.slider("Axial slice (z)", 0, nz - 1, center[0])
    y = c2.slider("Coronal slice (y)", 0, ny - 1, center[1])
    x = c3.slider("Sagittal slice (x)", 0, nx - 1, center[2])
    fig = views(case, pred, z, y, x)
    st.pyplot(fig)
    plt.close(fig)
    if case.mask is not None:
        st.caption("Green: reference contour · red: prediction contour · red fill: false positive · "
                   "blue fill: false negative")
    else:
        st.caption("Red contour and yellow fill: predicted lung")

    with st.expander("Lung probability (axial slice)"):
        fig, ax = plt.subplots(figsize=(5, 5))
        im = ax.imshow(scores[z], cmap="magma", vmin=0, vmax=1, aspect=case.spacing[1] / case.spacing[2])
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    buffer = io.BytesIO()
    np.save(buffer, to_source_layout(pred, case))
    st.download_button("Download lung_mask.npy (uint8, same shape, axis order and direction as the input)",
                       buffer.getvalue(), file_name=f"{case.case_id}_lung_mask.npy")
