"""Tests for multi-crop MobileNetV2 loading, preprocessing, valid inference, and OOD rejection."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from config.settings import BASE_DIR, CLASS_NAMES, CROPS, EVAL_RESULTS_PATH, MODEL_PATH, SPLIT_MANIFEST_PATH
from models.predict import get_loaded_model, predict_leaf_image


def test_model_file_and_eval_metrics_exist() -> None:
    assert MODEL_PATH.exists(), "Saved MobileNetV2 model must exist"
    assert EVAL_RESULTS_PATH.exists(), "evaluation_metrics.json must exist"
    model, info = get_loaded_model()
    assert model is not None
    assert info["status"] == "ready"

    eval_data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    assert eval_data["classes"] == CLASS_NAMES
    assert "plantvillage_test" in eval_data
    assert 0.0 <= eval_data["plantvillage_test"]["accuracy"] <= 1.0
    assert len(eval_data["plantvillage_test"]["confusion_matrix"]) == len(CLASS_NAMES)
    assert "plantdoc_external_eval" in eval_data


def test_keras_backend_configured_before_importing_keras() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os; os.environ.pop('KERAS_BACKEND', None); "
                "import models.predict; "
                "from config.settings import ACTIVE_KERAS_BACKEND; "
                "import keras; "
                "assert os.environ.get('KERAS_BACKEND') == ACTIVE_KERAS_BACKEND; "
                "assert keras.backend.backend() == ACTIVE_KERAS_BACKEND"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_valid_held_out_multi_crop_predictions() -> None:
    with SPLIT_MANIFEST_PATH.open("r", encoding="utf-8") as f:
        test_rows = [r for r in csv.DictReader(f) if r["split"] == "test"]

    # Sample one held-out leaf per crop
    target_labels = [
        "Corn Common Rust",
        "Pepper Bell Bacterial Spot",
        "Potato Late Blight",
        "Tomato Early Blight",
    ]
    for lbl in target_labels:
        test_row = next(r for r in test_rows if r["label"] == lbl)
        img_bytes = (BASE_DIR / test_row["processed_path"]).read_bytes()
        res = predict_leaf_image(img_bytes, filename=Path(test_row["processed_path"]).name)
        assert res["status"] == "ok"
        assert res["predicted_class"] in CLASS_NAMES
        assert res["crop"] in CROPS
        assert 0.0 <= res["confidence"] <= 1.0
        assert abs(sum(res["class_probabilities"].values()) - 1.0) < 0.01
        assert res["uncertainty_warning"]
        assert "diagnostic certainty" in res["uncertainty_warning"].lower()
        assert res["next_step"]


def test_invalid_and_unsuitable_inputs_rejected_safely() -> None:
    # 1. Corrupted bytes
    bad = predict_leaf_image(b"not an image", filename="broken.jpg")
    assert bad["status"] == "rejected"

    # 2. Too small image (<64x64)
    tiny_buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(tiny_buf, format="PNG")
    tiny = predict_leaf_image(tiny_buf.getvalue(), filename="tiny.png")
    assert tiny["status"] == "rejected"

    # 3. Solid blank image
    blank_buf = io.BytesIO()
    Image.fromarray(np.full((224, 224, 3), 240, dtype=np.uint8)).save(blank_buf, format="PNG")
    blank = predict_leaf_image(blank_buf.getvalue(), filename="blank.png")
    assert blank["status"] == "rejected"

    # 4. Non-foliar blue image
    blue_arr = np.random.randint(0, 30, (224, 224, 3), dtype=np.uint8) + np.array([20, 60, 180], dtype=np.uint8)
    blue_buf = io.BytesIO()
    Image.fromarray(blue_arr).save(blue_buf, format="PNG")
    non_leaf = predict_leaf_image(blue_buf.getvalue(), filename="sky.png")
    assert non_leaf["status"] == "rejected"
    assert non_leaf["unsuitable"] is True


def test_ood_flat_softmax_image_rejected() -> None:
    # Green noisy texture passes foliar HSV check, but flat softmax must trigger OOD rejection
    green_arr = np.random.randint(0, 40, (224, 224, 3), dtype=np.uint8) + np.array([30, 120, 30], dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(green_arr).save(buf, format="PNG")

    flat_probs = np.full((1, len(CLASS_NAMES)), 1.0 / len(CLASS_NAMES), dtype=np.float32)
    fake_model = MagicMock()
    fake_model.predict.return_value = flat_probs
    fake_info = {"status": "ready", "backend": "torch", "metadata": {"classes": CLASS_NAMES}}

    with patch("models.predict.get_loaded_model", return_value=(fake_model, fake_info)):
        res = predict_leaf_image(buf.getvalue(), filename="grass_ood.png")
    assert res["status"] == "rejected"
    assert res["ood_rejected"] is True
