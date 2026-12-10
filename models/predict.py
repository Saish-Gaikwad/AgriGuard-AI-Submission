"""Multi-crop inference pipeline for AgriGuard AI MobileNetV2 disease detection."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

import numpy as np

from config.settings import (
    ACTIVE_KERAS_BACKEND,
    CLASS_NAMES,
    CLASS_TAXONOMY,
    CONFIDENCE_THRESHOLD,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    STRONG_CONFIDENCE_THRESHOLD,
)
from models.preprocessing import validate_uploaded_image
import keras

OOD_CONFIDENCE_FLOOR = 0.45
OOD_ENTROPY_CEILING = 0.78


@lru_cache(maxsize=1)
def get_loaded_model() -> tuple[keras.Model | None, dict[str, Any]]:
    """Load the saved MobileNetV2 model once and cache it in memory."""
    if not MODEL_PATH.exists():
        return None, {
            "status": "missing_model",
            "error": (
                f"Trained model file not found at '{MODEL_PATH}'. "
                "Train the model using 'python3 models/train.py' before running predictions."
            ),
        }

    try:
        model = keras.saving.load_model(MODEL_PATH)
        meta: dict[str, Any] = {}
        if MODEL_METADATA_PATH.exists():
            meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        return model, {"status": "ready", "backend": ACTIVE_KERAS_BACKEND, "metadata": meta}
    except Exception as exc:  # noqa: BLE001
        return None, {"status": "load_error", "error": f"Failed to load saved model: {exc}"}


def _normalized_shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    entropy = -float(np.sum(p * np.log(p)))
    max_entropy = math.log(max(len(probs), 2))
    return round(min(1.0, max(0.0, entropy / max_entropy)), 4)


def predict_leaf_image(file_bytes: bytes, filename: str = "upload.jpg") -> dict[str, Any]:
    """Validate an uploaded image and run multi-crop MobileNetV2 inference with OOD rejection."""
    validation = validate_uploaded_image(file_bytes, filename=filename)
    if not validation["valid"]:
        return {
            "status": "rejected",
            "unsuitable": validation.get("unsuitable", False),
            "ood_rejected": False,
            "error": validation["error"],
            "image": validation.get("image"),
            "foliar_check": validation.get("foliar_check"),
        }

    model, model_info = get_loaded_model()
    if model is None:
        return {
            "status": "model_unavailable",
            "error": model_info.get("error", "Trained model is unavailable."),
            "image": validation["image"],
        }

    meta = model_info.get("metadata") or {}
    classes = meta.get("classes") or CLASS_NAMES

    probs = model.predict(validation["tensor"], verbose=0)[0]
    probs = np.asarray(probs, dtype=np.float64)
    if probs.sum() > 0:
        probs = probs / probs.sum()

    pred_idx = int(np.argmax(probs))
    predicted_class = classes[pred_idx]
    confidence = float(probs[pred_idx])
    norm_entropy = _normalized_shannon_entropy(probs)

    class_probs = {cls: round(float(probs[i]), 4) for i, cls in enumerate(classes)}
    sorted_preds = sorted(class_probs.items(), key=lambda kv: kv[1], reverse=True)
    top_predictions = [{"class": k, "probability": v} for k, v in sorted_preds[:3]]

    # Out-of-distribution / Unknown foliar object rejection gate
    if confidence < OOD_CONFIDENCE_FLOOR or norm_entropy > OOD_ENTROPY_CEILING:
        return {
            "status": "rejected",
            "unsuitable": True,
            "ood_rejected": True,
            "confidence": round(confidence, 4),
            "normalized_entropy": norm_entropy,
            "top_predictions": top_predictions,
            "class_probabilities": class_probs,
            "error": (
                f"Uncertain / Unsupported Image Pattern (top softmax {confidence:.1%}, normalized entropy {norm_entropy:.2f}). "
                "This image could not be reliably matched to any supported crop class "
                "(Corn, Pepper Bell, Potato, or Tomato). Upload a clear close-up of a single supported crop leaf."
            ),
            "image": validation["image"],
            "foliar_check": validation["foliar_check"],
        }

    tax = CLASS_TAXONOMY.get(
        predicted_class,
        {
            "crop": predicted_class.split()[0] if predicted_class else "Unknown",
            "condition": predicted_class,
            "pathogen": None,
            "pathogen_type": "Unknown",
            "is_healthy": "Healthy" in predicted_class,
        },
    )

    low_confidence = confidence < CONFIDENCE_THRESHOLD
    moderate_confidence = CONFIDENCE_THRESHOLD <= confidence < STRONG_CONFIDENCE_THRESHOLD

    if low_confidence:
        certainty_label = "Low Softmax Score — Uncertain"
        uncertainty_warning = (
            f"Top softmax probability ({confidence:.1%}) is below the {CONFIDENCE_THRESHOLD:.0%} threshold. "
            "Model confidence is NOT diagnostic certainty. Retake the photograph with a single crop leaf "
            "centered against a clean neutral background in diffused daylight, and verify visually in the field."
        )
    elif moderate_confidence:
        certainty_label = "Moderate Softmax Score — Verify Visually"
        uncertainty_warning = (
            f"Softmax score ({confidence:.1%}) is moderate across {len(classes)} multi-crop classes. "
            "Model confidence is NOT guaranteed diagnostic certainty, and cluttered field backgrounds can trigger "
            "domain-shift false positives (observed on PlantDoc field evaluation)."
        )
    else:
        certainty_label = "High Softmax Score — Not Diagnostic Certainty"
        uncertainty_warning = (
            "Important: High softmax confidence is NOT guaranteed diagnostic certainty. Studio-trained PlantVillage "
            "models experience significant domain shift on cluttered outdoor field images (see Model Performance). "
            "Visually confirm crop symptoms in the field before taking management action."
        )

    crop_name = tax["crop"]
    condition_name = tax["condition"]
    pathogen = tax.get("pathogen")
    is_healthy = bool(tax["is_healthy"])

    runner_up_cls, runner_up_p = sorted_preds[1] if len(sorted_preds) > 1 else ("None", 0.0)
    if is_healthy:
        explanation = (
            f"MobileNetV2 extracted uniform foliar texture features scoring {confidence:.1%} toward "
            f"'{predicted_class}' (next closest: '{runner_up_cls}' at {runner_up_p:.1%}, entropy={norm_entropy:.2f})."
        )
        next_step = (
            f"Continue twice-weekly scouting of {crop_name} foliage—especially if the 7-day weather or LSTM "
            "climate risk forecast indicates Moderate, High, or Very High environmental favourability."
        )
    else:
        pathogen_str = f" ({pathogen})" if pathogen else ""
        explanation = (
            f"MobileNetV2 extracted lesion texture and chlorotic/necrotic contrast features scoring {confidence:.1%} "
            f"toward '{predicted_class}'{pathogen_str} (next closest: '{runner_up_cls}' at {runner_up_p:.1%}, "
            f"entropy={norm_entropy:.2f})."
        )
        next_step = (
            f"Inspect surrounding {crop_name} plants for characteristic {condition_name} symptoms, isolate severely "
            "affected foliage away from healthy rows, avoid overhead irrigation during humid windows, and consult "
            "local agricultural extension guidance."
        )

    return {
        "status": "ok",
        "predicted_class": predicted_class,
        "crop": crop_name,
        "condition": condition_name,
        "pathogen": pathogen,
        "pathogen_type": tax.get("pathogen_type"),
        "is_healthy": is_healthy,
        "confidence": round(confidence, 4),
        "normalized_entropy": norm_entropy,
        "top_predictions": top_predictions,
        "class_probabilities": class_probs,
        "low_confidence": low_confidence,
        "moderate_confidence": moderate_confidence,
        "certainty_label": certainty_label,
        "uncertainty_warning": uncertainty_warning,
        "explanation": explanation,
        "next_step": next_step,
        "original_size": validation["original_size"],
        "foliar_check": validation["foliar_check"],
        "image": validation["image"],
        "backend": model_info.get("backend"),
    }
