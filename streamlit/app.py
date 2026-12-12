# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""Streamlit interface for the xBD two-stage damage segmentation demo."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
MODEL_CACHE_VERSION = "threshold-metadata-v2"

for path in (PROJECT_ROOT, APP_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from engine import (  # noqa: E402
    CLASS_COLORS,
    CLASS_NAMES,
    colorize_mask,
    load_models,
    mask_distribution,
    png_bytes,
    predict,
    read_image,
)

st.set_page_config(
    page_title="xBD Damage Assessment",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        :root {
            --accent: #2dd4bf;
            --accent-strong: #14b8a6;
            --line: rgba(148, 163, 184, 0.17);
            --surface: rgba(30, 41, 59, 0.24);
            --muted: #94a3b8;
        }
        .block-container {
            max-width: 1320px;
            padding-top: 1.35rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }
        .app-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 2rem;
            padding: 0.25rem 0 1.4rem;
            margin-bottom: 1.8rem;
            border-bottom: 1px solid var(--line);
        }
        .brand-row {
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }
        .brand-mark {
            display: grid;
            place-items: center;
            width: 44px;
            height: 44px;
            border-radius: 12px;
            color: #042f2e;
            background: var(--accent);
            font-size: 0.78rem;
            font-weight: 900;
            letter-spacing: -0.03em;
            box-shadow: 0 8px 28px rgba(45, 212, 191, 0.16);
        }
        .eyebrow {
            color: var(--accent);
            font-size: 0.68rem;
            font-weight: 750;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin-bottom: 0.22rem;
        }
        .app-header h1 {
            margin: 0;
            font-size: clamp(1.55rem, 3vw, 2.2rem);
            font-weight: 720;
            letter-spacing: -0.035em;
            line-height: 1.08;
        }
        .app-header p {
            margin: 0.42rem 0 0;
            color: var(--muted);
            font-size: 0.94rem;
            max-width: 720px;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            white-space: nowrap;
            border: 1px solid var(--line);
            border-radius: 999px;
            padding: 0.48rem 0.78rem;
            color: #cbd5e1;
            background: rgba(15, 23, 42, 0.42);
            font-size: 0.74rem;
            font-weight: 650;
            letter-spacing: 0.025em;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 999px;
            background: var(--accent);
            box-shadow: 0 0 0 4px rgba(45, 212, 191, 0.12);
        }
        .status-dot.offline {
            background: #fb7185;
            box-shadow: 0 0 0 4px rgba(251, 113, 133, 0.12);
        }
        .section-heading {
            display: flex;
            align-items: flex-start;
            gap: 0.8rem;
            margin: 0.2rem 0 1rem;
        }
        .section-index {
            display: grid;
            place-items: center;
            min-width: 29px;
            height: 29px;
            border-radius: 8px;
            color: var(--accent);
            background: rgba(45, 212, 191, 0.1);
            font-size: 0.71rem;
            font-weight: 800;
        }
        .section-heading h2 {
            margin: 0;
            font-size: 1.08rem;
            font-weight: 680;
            letter-spacing: -0.015em;
        }
        .section-heading p {
            margin: 0.17rem 0 0;
            color: var(--muted);
            font-size: 0.82rem;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--line) !important;
            border-radius: 14px !important;
            background: var(--surface);
        }
        [data-testid="stFileUploaderDropzone"] {
            position: relative;
            display: flex;
            align-items: center;
            justify-content: center;
            min-height: 104px;
            border-color: rgba(45, 212, 191, 0.26);
            border-radius: 11px;
            background: rgba(15, 23, 42, 0.18);
            cursor: pointer;
            overflow: hidden;
        }
        [data-testid="stFileUploaderDropzone"]::before {
            content: "Select or drop an image\\A PNG, JPG or TIFF | 1024 x 1024";
            white-space: pre-line;
            color: #cbd5e1;
            text-align: center;
            font-size: 0.82rem;
            font-weight: 650;
            line-height: 1.65;
            pointer-events: none;
        }
        [data-testid="stFileUploaderDropzone"]::after {
            content: "";
            position: absolute;
            inset: 9px;
            border: 1px dashed rgba(45, 212, 191, 0.18);
            border-radius: 8px;
            pointer-events: none;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: rgba(45, 212, 191, 0.55);
            background: rgba(45, 212, 191, 0.045);
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            display: none;
        }
        [data-testid="stFileUploaderDropzone"] button {
            position: absolute;
            inset: 0;
            z-index: 2;
            width: 100%;
            height: 100%;
            padding: 0;
            border: 0;
            opacity: 0;
            cursor: pointer;
        }
        .upload-title {
            font-size: 0.86rem;
            font-weight: 700;
            margin-bottom: -0.3rem;
        }
        .upload-kicker {
            color: var(--muted);
            font-size: 0.75rem;
            margin-bottom: 0.65rem;
        }
        .empty-preview {
            display: grid;
            place-items: center;
            min-height: 190px;
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.2);
            color: var(--muted);
            text-align: center;
            font-size: 0.82rem;
        }
        .empty-preview strong {
            display: block;
            color: #cbd5e1;
            font-size: 0.9rem;
            margin-bottom: 0.2rem;
        }
        .model-card {
            padding: 0.85rem;
            border: 1px solid var(--line);
            border-radius: 12px;
            background: var(--surface);
            margin-bottom: 1rem;
        }
        .model-card .label {
            color: var(--muted);
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }
        .model-card .value {
            margin-top: 0.25rem;
            font-size: 0.9rem;
            font-weight: 650;
        }
        div[data-testid="stButton"] button[kind="primary"] {
            min-height: 2.8rem;
            border: 0;
            border-radius: 10px;
            color: #042f2e;
            background: var(--accent);
            font-weight: 760;
        }
        div[data-testid="stButton"] button[kind="primary"]:hover {
            color: #022c22;
            background: #5eead4;
        }
        .legend {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem 0.7rem;
            padding: 0.2rem 0 0.8rem;
        }
        .legend-item {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.27rem 0.52rem;
            border: 1px solid var(--line);
            border-radius: 999px;
            color: #cbd5e1;
            font-size: 0.74rem;
        }
        .legend-swatch {
            width: 9px;
            height: 9px;
            border-radius: 999px;
            display: inline-block;
        }
        @media (max-width: 760px) {
            .app-header {align-items: flex-start; flex-direction: column; gap: 1rem;}
            .status-pill {align-self: flex-start;}
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained models…")
def cached_models(cache_version: str):
    # Including a version in the cache key prevents stale ModelBundle objects
    # from surviving schema changes during Streamlit hot reloads.
    del cache_version
    return load_models(device_name="auto")


def legend_html() -> str:
    items = []
    for class_id in range(1, len(CLASS_NAMES)):
        red, green, blue = CLASS_COLORS[class_id]
        items.append(
            '<span class="legend-item">'
            f'<span class="legend-swatch" style="background: rgb({red}, {green}, {blue});"></span>'
            f"{CLASS_NAMES[class_id]}"
            "</span>"
        )
    return '<div class="legend">' + "".join(items) + "</div>"


def show_upload_preview(uploaded_file, label: str):
    if uploaded_file is None:
        st.markdown(
            '<div class="empty-preview"><div>'
            '<strong>No image selected</strong>'
            f"Choose the {label.lower()} satellite image above."
            "</div></div>",
            unsafe_allow_html=True,
        )
        return None

    try:
        image = read_image(uploaded_file)
    except Exception as error:
        st.error(f"Could not read {label.lower()}: {error}")
        return None

    st.image(
        image, caption=f"{label} · {image.shape[1]} × {image.shape[0]}", width="stretch"
    )
    return image


def section_heading(index: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="section-heading">
            <span class="section-index">{index}</span>
            <div><h2>{title}</h2><p>{description}</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


try:
    bundle = cached_models(MODEL_CACHE_VERSION)
    default_threshold = bundle.threshold
    threshold_metric = getattr(bundle, "threshold_metric", "f1").upper()
    threshold_score = getattr(bundle, "threshold_score", None)
    image_size = bundle.image_size
    status_text = f"{bundle.model_name.upper()} · {bundle.device.type.upper()}"
    status_class = ""
    model_error = None
except Exception as error:
    bundle = None
    default_threshold = 0.45
    threshold_metric = "F1"
    threshold_score = None
    image_size = 1024
    status_text = "MODEL UNAVAILABLE"
    status_class = "offline"
    model_error = error


st.markdown(
    f"""
    <div class="app-header">
        <div class="brand-row">
            <div class="brand-mark">xBD</div>
            <div>
                <div class="eyebrow">Satellite damage intelligence</div>
                <h1>Building damage assessment</h1>
                <p>Compare aligned pre- and post-disaster imagery and map building damage in a single inference pass.</p>
            </div>
        </div>
        <div class="status-pill">
            <span class="status-dot {status_class}"></span>{status_text}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Controls")
    st.caption("Tune how predictions are generated and displayed.")

    st.markdown(
        f"""
        <div class="model-card">
            <div class="label">Active model</div>
            <div class="value">{status_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "building_threshold" not in st.session_state:
        st.session_state["building_threshold"] = float(default_threshold)

    threshold = st.slider(
        "Building threshold",
        min_value=0.05,
        max_value=0.95,
        step=0.05,
        key="building_threshold",
        help="Minimum localization probability required to keep a pixel as building area.",
    )
    st.button(
        f"Use optimized threshold ({default_threshold:.2f})",
        key="use_optimized_threshold",
        use_container_width=True,
        on_click=lambda: st.session_state.update(
            building_threshold=float(default_threshold)
        ),
        help=(
            f"Restore the threshold selected on validation data using "
            f"{threshold_metric}."
        ),
    )
    if threshold_score is not None:
        st.caption(
            f"Validation-selected by {threshold_metric}: "
            f"score {threshold_score:.4f}."
        )
    opacity = st.slider(
        "Overlay opacity",
        min_value=0.20,
        max_value=0.90,
        value=0.55,
        step=0.05,
    )
    with st.expander("Advanced inference", expanded=False):
        dilation = st.toggle(
            "Expand localized buildings",
            value=True,
            help="Applies the same 5 x 5 dilation used during refined evaluation.",
        )
        inference_mode_label = st.selectbox(
            "Inference mode",
            options=("Full image", "Four tiles"),
            index=0,
            help="Four tiles reduces peak memory but runs the models four times.",
        )
        use_tta = st.toggle(
            "Eight-way TTA",
            value=False,
            help="May improve stability, but is much slower because every model is run eight times.",
        )

    if use_tta:
        st.warning("TTA can make this demo approximately eight times slower.")

    st.divider()
    st.markdown("**Input requirements**")
    st.caption(
        f"Two aligned RGB images, both exactly {image_size} × {image_size} pixels."
    )

if model_error is not None:
    st.error(f"Model loading failed: {model_error}")

section_heading(
    "01",
    "Select an aligned image pair",
    "Use matching pre- and post-disaster captures of the same location.",
)
upload_left, upload_right = st.columns(2, gap="large")

with upload_left:
    with st.container(border=True):
        st.markdown('<div class="upload-title">Pre-disaster</div>', unsafe_allow_html=True)
        st.markdown('<div class="upload-kicker">Reference image</div>', unsafe_allow_html=True)
        pre_file = st.file_uploader(
            "Pre-disaster image",
            type=("png", "jpg", "jpeg", "tif", "tiff"),
            key="pre_image",
            label_visibility="collapsed",
        )
        pre_image = show_upload_preview(pre_file, "Pre-disaster")

with upload_right:
    with st.container(border=True):
        st.markdown('<div class="upload-title">Post-disaster</div>', unsafe_allow_html=True)
        st.markdown('<div class="upload-kicker">Analysis image</div>', unsafe_allow_html=True)
        post_file = st.file_uploader(
            "Post-disaster image",
            type=("png", "jpg", "jpeg", "tif", "tiff"),
            key="post_image",
            label_visibility="collapsed",
        )
        post_image = show_upload_preview(post_file, "Post-disaster")

ready = bundle is not None and pre_image is not None and post_image is not None

action_copy, action_button = st.columns([2.2, 1], vertical_alignment="center")
with action_copy:
    st.caption("Both images stay local to this running application and are used only for inference.")
with action_button:
    analyze = st.button(
        "Analyze damage",
        type="primary",
        use_container_width=True,
        disabled=not ready,
    )

if analyze:
    try:
        with st.spinner("Running localization and damage segmentation…"):
            result = predict(
                bundle=bundle,
                pre_image=pre_image,
                post_image=post_image,
                threshold=threshold,
                dilation=dilation,
                use_tta=use_tta,
                inference_mode=(
                    "full" if inference_mode_label == "Full image" else "quartile"
                ),
                opacity=opacity,
            )
        st.session_state["prediction_result"] = result
        st.session_state["prediction_settings"] = {
            "threshold": threshold,
            "dilation": dilation,
            "use_tta": use_tta,
            "inference_mode": inference_mode_label,
        }
    except Exception as error:
        st.error(f"Inference failed: {error}")

result = st.session_state.get("prediction_result")

if result is None:
    st.markdown(
        '<div class="empty-preview" style="min-height:110px; margin-top:1.5rem;">'
        '<div><strong>Prediction workspace</strong>'
        "Results will appear here after both images are analyzed.</div></div>",
        unsafe_allow_html=True,
    )
    st.stop()

st.divider()
section_heading(
    "02",
    "Review the prediction",
    "Compare model outputs and export the refined damage map.",
)
st.markdown(legend_html(), unsafe_allow_html=True)

overview_tab, masks_tab, details_tab = st.tabs(
    ("Damage overlay", "Model masks", "Prediction summary")
)

with overview_tab:
    original_column, overlay_column = st.columns(2, gap="large")
    with original_column:
        st.image(
            result.post_image,
            caption="Post-disaster image",
            width="stretch",
        )
    with overlay_column:
        st.image(
            result.refined_overlay,
            caption="Refined damage prediction",
            width="stretch",
        )

    raw_column, refined_column = st.columns(2, gap="large")
    with raw_column:
        st.image(
            result.raw_overlay,
            caption="Raw damage overlay",
            width="stretch",
        )
    with refined_column:
        st.image(
            result.refined_overlay,
            caption="Localization-refined overlay",
            width="stretch",
        )

with masks_tab:
    localization_column, raw_column, refined_column = st.columns(3)
    with localization_column:
        st.image(
            result.localization_overlay,
            caption="Localized buildings",
            width="stretch",
        )
    with raw_column:
        st.image(
            colorize_mask(result.raw_mask),
            caption="Raw damage mask",
            width="stretch",
        )
    with refined_column:
        st.image(
            colorize_mask(result.refined_mask),
            caption="Refined damage mask",
            width="stretch",
        )

    st.caption(
        "Refinement removes damage predictions outside the thresholded localization mask."
    )

with details_tab:
    distribution = mask_distribution(result.refined_mask)
    building_pixels = int((result.refined_mask > 0).sum())
    building_share = 100.0 * building_pixels / result.refined_mask.size

    metric_left, metric_middle, metric_right = st.columns(3)
    metric_left.metric("Predicted building pixels", f"{building_pixels:,}")
    metric_middle.metric("Image area classified as building", f"{building_share:.2f}%")
    metric_right.metric("Localization threshold", f"{threshold:.2f}")

    st.markdown("#### Damage composition within predicted building area")
    chart_data = pd.DataFrame(
        distribution,
        columns=("Damage class", "Pixels", "Percentage"),
    ).set_index("Damage class")
    st.bar_chart(chart_data[["Percentage"]], horizontal=True)
    st.caption(
        "Percentages describe predicted pixels inside the refined building mask, not counts of individual buildings."
    )

st.markdown("#### Download results")
download_left, download_middle, download_right = st.columns(3)
with download_left:
    st.download_button(
        "Download refined overlay",
        data=png_bytes(result.refined_overlay),
        file_name="xbd_refined_overlay.png",
        mime="image/png",
        use_container_width=True,
    )
with download_middle:
    st.download_button(
        "Download colored mask",
        data=png_bytes(colorize_mask(result.refined_mask)),
        file_name="xbd_damage_mask_color.png",
        mime="image/png",
        use_container_width=True,
    )
with download_right:
    st.download_button(
        "Download class-ID mask",
        data=png_bytes(result.refined_mask),
        file_name="xbd_damage_mask_ids.png",
        mime="image/png",
        use_container_width=True,
    )

st.caption("Class-ID mask: 0 background, 1 no damage, 2 minor, 3 major, 4 destroyed.")
