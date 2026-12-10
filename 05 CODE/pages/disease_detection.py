"""Page 2: Multi-Crop AI Disease Detection using MobileNetV2."""

from __future__ import annotations

import streamlit as st

from components.cards import render_callout, render_kpi_card
from components.styles import render_page_header
from components.upload import render_image_input_panel
from config.settings import CROPS
from models.predict import get_loaded_model, predict_leaf_image


def render_disease_detection_page() -> None:
    _, model_info = get_loaded_model()
    model_ready = model_info.get("status") == "ready"
    meta = model_info.get("metadata") or {}
    num_classes = len(meta.get("classes") or []) or 11
    badge = (f"Model Ready (MobileNetV2 — {num_classes} Classes)", "ag-pill-green") if model_ready else ("Model Missing", "ag-pill-red")

    render_page_header(
        "Multi-Crop AI Disease Detection",
        "Transfer-learning visual screening across Corn, Pepper Bell, Potato, and Tomato leaves with unknown-image rejection.",
        badges=[badge, ("Input: 224×224 RGB", "ag-pill-slate"), ("Experimental Prototype — Not Field-Certified", "ag-pill-amber")],
    )

    render_callout(
        "Diagnostic Safety, Domain-Shift & Scope Warning",
        "This model is NOT reliable for unverified field diagnosis. Trained on PlantVillage studio images across 11 multi-crop classes (Corn, Pepper Bell, Potato, Tomato), zero-shot evaluation on cluttered PlantDoc field images demonstrates strong domain shift. High softmax confidence is NOT guaranteed diagnostic certainty, and unsupported crops or severe abiotic stresses may be rejected as uncertain.",
        variant="warn",
    )

    if not model_ready:
        render_callout(
            "Trained Model Unavailable",
            model_info.get("error", "Run 'python3 models/train.py' to train and save the MobileNetV2 model."),
            variant="danger",
        )
        return

    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        st.markdown('<div class="ag-section-title">1. Multi-Crop Leaf Image Input</div>', unsafe_allow_html=True)
        file_bytes, filename = render_image_input_panel()

        if file_bytes is not None:
            st.image(file_bytes, caption=f"Preview: {filename}", use_container_width=True)
            analyze_clicked = st.button("🔍 Run MobileNetV2 Diagnosis", type="primary", use_container_width=True)
            if analyze_clicked:
                with st.spinner("Validating foliar image and running multi-crop MobileNetV2 inference..."):
                    result = predict_leaf_image(file_bytes, filename=filename or "upload.jpg")
                st.session_state["latest_prediction"] = result
                # Automatically align active crop profile in sidebar/platform when scan succeeds
                if result.get("status") == "ok" and result.get("crop") in CROPS:
                    st.session_state["selected_crop"] = result["crop"]
                    if not result.get("is_healthy") and result.get("condition"):
                        st.session_state["selected_disease_override"] = result["condition"]
                    else:
                        st.session_state.pop("selected_disease_override", None)
        else:
            st.info("Upload a Corn, Pepper Bell, Potato, or Tomato leaf image above, or pick a held-out test sample.")

    with col_right:
        st.markdown('<div class="ag-section-title">2. Screening Result &amp; Uncertainty Guidance</div>', unsafe_allow_html=True)
        result = st.session_state.get("latest_prediction")

        if not result:
            render_callout(
                "Awaiting Image Analysis",
                "Select or upload a crop leaf photograph on the left and click 'Run MobileNetV2 Diagnosis' to inspect crop identification, disease probabilities, and preventive guidance.",
            )
            return

        status = result.get("status")
        if status == "rejected":
            render_callout(
                "Input Rejected / Unknown Image Gate Triggered",
                result.get("error", "The uploaded image did not pass foliar or out-of-distribution validation."),
                variant="warn",
            )
            st.markdown(
                "**Photography Guidance:** Capture a single supported crop leaf (Corn, Pepper Bell, Potato, or Tomato) centered in clear natural light against a plain background."
            )
            return

        if status != "ok":
            render_callout("Inference Error", result.get("error", "Prediction failed."), variant="danger")
            return

        pred_cls = result["predicted_class"]
        crop_name = result.get("crop", "Crop")
        condition_name = result.get("condition", pred_cls)
        pathogen = result.get("pathogen")
        is_healthy = bool(result.get("is_healthy", "Healthy" in pred_cls))
        conf = result["confidence"]
        probs = result["class_probabilities"]

        r1, r2 = st.columns(2)
        with r1:
            pill_cls = "ag-pill-green" if is_healthy else "ag-pill-red"
            sub_txt = f"Crop: {crop_name}"
            if pathogen:
                sub_txt += f" • Pathogen: {pathogen}"
            render_kpi_card(
                label="Predicted Crop & Condition",
                value=pred_cls,
                subtitle=f"{sub_txt} • {result['original_size'][0]}×{result['original_size'][1]} px",
                badge_text="Healthy Pattern" if is_healthy else f"{condition_name} Flagged",
                badge_class=pill_cls,
            )
        with r2:
            render_kpi_card(
                label="Softmax Confidence & Entropy",
                value=f"{conf:.1%}",
                subtitle=f"Normalized Entropy: {result.get('normalized_entropy', 0.0):.2f} • Not diagnostic certainty",
                badge_text="Low Confidence (<65%)" if result["low_confidence"] else "Softmax ≥ 65% (Verify Visually)",
                badge_class="ag-pill-amber" if (result["low_confidence"] or result["moderate_confidence"] or not is_healthy) else "ag-pill-green",
            )

        st.markdown("")
        st.markdown("**Top Class Probabilities (11-Class Softmax Distribution)**")
        top_sorted = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:5]
        for cls_name, p_val in top_sorted:
            st.write(f"**{cls_name}** — {p_val:.1%}")
            st.progress(min(max(float(p_val), 0.0), 1.0))

        variant = "warn" if (result["low_confidence"] or result["moderate_confidence"] or not is_healthy) else "info"
        render_callout("Uncertainty, Domain-Shift & Scope Notice", result["uncertainty_warning"], variant=variant)
        render_callout("Classification Explanation", result["explanation"], variant="info")
        render_callout("Recommended Next Step", result["next_step"], variant="info")
