"""Reusable multi-crop leaf image upload and held-out test sample selector component."""

from __future__ import annotations

import csv
from pathlib import Path

import streamlit as st

from config.settings import BASE_DIR, CLASS_NAMES, PLANTDOC_MANIFEST_PATH, SPLIT_MANIFEST_PATH


def _load_demo_samples() -> list[dict[str, str]]:
    """Return held-out test images (never from training split) across all 11 classes + PlantDoc."""
    samples: list[dict[str, str]] = []
    if SPLIT_MANIFEST_PATH.exists():
        with SPLIT_MANIFEST_PATH.open("r", encoding="utf-8") as f:
            test_rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
        for label in CLASS_NAMES:
            match = next((r for r in test_rows if r["label"] == label), None)
            if match:
                samples.append(
                    {
                        "label": f"PlantVillage Test — {label}",
                        "path": str(BASE_DIR / match["processed_path"]),
                    }
                )
    if PLANTDOC_MANIFEST_PATH.exists():
        with PLANTDOC_MANIFEST_PATH.open("r", encoding="utf-8") as f:
            pd_rows = list(csv.DictReader(f))
        for label, display in (("Healthy", "Tomato Healthy"), ("Tomato Early Blight", "Tomato Early Blight")):
            match = next((r for r in pd_rows if r["label"] == label), None)
            if match:
                samples.append(
                    {
                        "label": f"PlantDoc Field Eval — {display}",
                        "path": str(BASE_DIR / match["processed_path"]),
                    }
                )
    return samples


def render_image_input_panel() -> tuple[bytes | None, str | None]:
    """Render file upload dropzone + optional multi-crop held-out sample picker."""
    uploaded = st.file_uploader(
        "Upload a crop leaf image (Corn, Pepper Bell, Potato, or Tomato — JPG, PNG, WEBP, BMP; max 15 MB)",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="Capture a single crop leaf in natural daylight against a clean background.",
    )
    if uploaded is not None:
        return uploaded.getvalue(), uploaded.name

    samples = _load_demo_samples()
    if samples:
        with st.expander("Optional: Load a held-out evaluation sample (never used in training)"):
            choice = st.selectbox(
                "Choose held-out sample",
                ["— None —"] + [s["label"] for s in samples],
                index=0,
            )
            if choice != "— None —":
                selected = next(s for s in samples if s["label"] == choice)
                p = Path(selected["path"])
                if p.exists():
                    return p.read_bytes(), p.name

    return None, None
