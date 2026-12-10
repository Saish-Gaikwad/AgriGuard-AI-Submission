"""Page 7: Model Performance, Dataset Integrity & Climate LSTM Evaluation."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from components.cards import render_callout, render_kpi_card
from components.charts import (
    plot_confusion_matrix_plotly,
    plot_lstm_training_curves_plotly,
    plot_prediction_distribution_plotly,
    plot_training_curves_plotly,
)
from components.styles import render_page_header
from config.settings import (
    CLASS_NAMES,
    DATASET_STATS_PATH,
    EVAL_RESULTS_PATH,
    LSTM_METADATA_PATH,
    LSTM_METRICS_PATH,
    MODEL_METADATA_PATH,
    TRAINING_HISTORY_PATH,
)


def _load_json(path: Any) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def render_model_performance_page() -> None:
    meta = _load_json(MODEL_METADATA_PATH)
    eval_res = _load_json(EVAL_RESULTS_PATH)
    hist_res = _load_json(TRAINING_HISTORY_PATH)
    ds_stats = _load_json(DATASET_STATS_PATH)
    lstm_meta = _load_json(LSTM_METADATA_PATH)
    lstm_eval = _load_json(LSTM_METRICS_PATH)

    render_page_header(
        "Model Performance & Empirical Evaluation",
        "Genuine empirical metrics from 11-class Multi-Crop MobileNetV2 transfer learning, PlantDoc domain-shift evaluation, and Climate LSTM time-series testing.",
        badges=[
            (f"Backend: {meta['keras_backend']}" if meta else "Vision Model Pending", "ag-pill-green" if meta else "ag-pill-red"),
            ("Climate LSTM Verified" if lstm_eval else "LSTM Pending", "ag-pill-green" if lstm_eval else "ag-pill-slate"),
            ("No Hardcoded Metrics", "ag-pill-slate"),
        ],
    )

    if not eval_res or not meta:
        render_callout(
            "Vision Model Evaluation Results Not Found",
            "Run 'python3 models/train.py' followed by 'python3 models/evaluate.py' to generate actual multi-crop training and evaluation artifacts.",
            variant="danger",
        )
    else:
        classes = eval_res.get("classes") or CLASS_NAMES
        tr = eval_res["plantvillage_train"]
        va = eval_res["plantvillage_val"]
        te = eval_res["plantvillage_test"]
        pd_eval = eval_res.get("plantdoc_external_eval")

        st.markdown('<div class="ag-section-title">1. Multi-Crop MobileNetV2 Vision Classifier (11 Classes)</div>', unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "PlantVillage Test Accuracy",
                f"{te['accuracy']:.2%}",
                f"n={te['num_samples']} held-out images ({len(classes)} classes) | Macro F1: {te['f1_macro']:.4f}",
                badge_text="In-Domain Studio",
                badge_class="ag-pill-green",
            )
        with k2:
            render_kpi_card(
                "Validation Accuracy",
                f"{va['accuracy']:.2%}",
                f"Train Acc: {tr['accuracy']:.2%} | Balanced Acc (Test): {te.get('balanced_accuracy', te['recall_macro']):.2%}",
                badge_text="Zero Leaf Leakage",
                badge_class="ag-pill-green",
            )
        with k3:
            if pd_eval:
                pd_sub = pd_eval.get("tomato_binary_subset") or {}
                pd_bal = pd_sub.get("balanced_accuracy", pd_eval.get("balanced_accuracy", pd_eval["recall_macro"]))
                pd_spec = pd_sub.get("specificity", pd_eval.get("specificity", 0.0))
                render_kpi_card(
                    "PlantDoc Field Balanced Acc",
                    f"{pd_bal:.2%}",
                    f"Raw Acc: {pd_eval['accuracy']:.2%} (n={pd_eval['num_samples']}) | Healthy Spec: {pd_spec:.2%}",
                    badge_text="Domain Shift Quantified",
                    badge_class="ag-pill-red",
                )
            else:
                render_kpi_card("PlantDoc Field Eval", "Not Available", "External evaluation dataset missing.")
        with k4:
            drop = eval_res.get("domain_shift_accuracy_drop")
            bal_drop = eval_res.get("domain_shift_balanced_accuracy_drop")
            render_kpi_card(
                "Domain-Shift Drop",
                f"-{bal_drop:.2%}" if bal_drop is not None else (f"-{drop:.2%}" if drop is not None else "N/A"),
                f"Balanced Acc drop (Raw Acc drop: -{drop:.2%})" if (drop is not None and bal_drop is not None) else "Studio vs. field drop",
                badge_text="Not Field-Reliable",
                badge_class="ag-pill-red",
            )

        if hist_res:
            st.plotly_chart(plot_training_curves_plotly(hist_res), use_container_width=True)

        cm1, cm2 = st.columns([1.35, 1.0])
        with cm1:
            st.plotly_chart(
                plot_confusion_matrix_plotly(
                    te["confusion_matrix"],
                    f"PlantVillage Held-Out Test Confusion Matrix ({len(classes)} Classes)",
                    labels=classes,
                ),
                use_container_width=True,
            )
        with cm2:
            if pd_eval:
                pd_sub = pd_eval.get("tomato_binary_subset") or {}
                if pd_sub.get("confusion_matrix"):
                    st.plotly_chart(
                        plot_confusion_matrix_plotly(
                            pd_sub["confusion_matrix"],
                            "PlantDoc Tomato Field Eval (Binary Subset)",
                            labels=["Tomato Healthy", "Tomato Early Blight"],
                        ),
                        use_container_width=True,
                    )
                else:
                    st.plotly_chart(
                        plot_prediction_distribution_plotly(
                            pd_eval["prediction_distribution"],
                            "PlantDoc Zero-Shot Prediction Distribution",
                            labels=classes,
                        ),
                        use_container_width=True,
                    )

        st.markdown('<div class="ag-section-title">Per-Class Classification Report (PlantVillage Held-Out Test)</div>', unsafe_allow_html=True)
        rep = te["classification_report"]
        rows = [
            {
                "Class / Summary": key,
                "Precision": round(rep[key]["precision"], 4),
                "Recall": round(rep[key]["recall"], 4),
                "F1-Score": round(rep[key]["f1-score"], 4),
                "Support": int(rep[key]["support"]),
            }
            for key in list(classes) + ["macro avg", "weighted avg"]
            if key in rep
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        a1, a2 = st.columns(2)
        with a1:
            with st.container(border=True):
                st.markdown("**MobileNetV2 Architecture & Training Details**")
                st.markdown(
                    f"""
- **Backbone:** {meta['backbone']}
- **Head:** `GlobalAveragePooling2D` → `Dropout({meta['dropout_rate']})` → `Dense({len(classes)}, softmax)`
- **Total Parameters:** `{meta['total_parameters']:,}` (Stage 2 trainable: `{meta['trainable_parameters_stage2']:,}`)
- **Input & Preprocessing:** `224×224×3` RGB scaled to `[-1, 1]` via `mobilenet_v2.preprocess_input`
- **Framework:** Keras `{meta['keras_version']}` (`{meta['keras_backend']}` backend) | Trained: `{meta['trained_at'][:19]}Z`
"""
                )
        with a2:
            with st.container(border=True):
                st.markdown("**Dataset Verification & Leakage Controls**")
                if ds_stats:
                    pv = ds_stats["plantvillage"]
                    pd_s = ds_stats["plantdoc"]
                    st.markdown(
                        f"""
- **PlantVillage Multi-Crop:** `{pv['valid_unique_total']}` unique images across `{len(classes)}` classes
- **Deduplication:** `{pv['exact_duplicates_removed_count']}` byte-identical duplicates removed; `{pv['corrupted_removed_count']}` corrupted
- **Split Integrity:** `{pv['unique_leaf_groups_total']}` leaf groups → **Train `{pv['splits']['train']['total']}` / Val `{pv['splits']['val']['total']}` / Test `{pv['splits']['test']['total']}`** (zero leaf leakage)
- **PlantDoc External Eval:** `{pd_s['valid_eval_total']}` field photos (never used in training)
"""
                    )

        render_callout(
            "Vision Model Limitations & Domain Shift Notice",
            " | ".join(eval_res.get("limitations", [])),
            variant="warn",
        )

    # Section 2: Climate LSTM Performance
    st.markdown("---")
    st.markdown('<div class="ag-section-title">2. Multivariate Climate LSTM Forecaster (Chronological Test Split)</div>', unsafe_allow_html=True)
    if lstm_eval and lstm_meta:
        tm = lstm_eval.get("target_metrics") or {}
        t_m = tm.get("temperature_2m_mean") or {}
        rh_m = tm.get("relative_humidity_2m_mean") or {}
        pr_m = tm.get("precipitation_sum") or {}

        lk1, lk2, lk3, lk4 = st.columns(4)
        with lk1:
            render_kpi_card(
                "Temperature 7-Day MAE",
                f"{t_m.get('horizon_7day_mae', 'N/A')} °C",
                f"RMSE: {t_m.get('horizon_7day_rmse', 'N/A')} °C | R²: {t_m.get('horizon_7day_r2', 'N/A')}",
                badge_text=f"Persistence: {t_m.get('persistence_baseline_mae', 'N/A')} °C",
                badge_class="ag-pill-green",
            )
        with lk2:
            render_kpi_card(
                "Humidity 7-Day MAE",
                f"{rh_m.get('horizon_7day_mae', 'N/A')} %",
                f"RMSE: {rh_m.get('horizon_7day_rmse', 'N/A')} % | R²: {rh_m.get('horizon_7day_r2', 'N/A')}",
                badge_text=f"Persistence: {rh_m.get('persistence_baseline_mae', 'N/A')} %",
                badge_class="ag-pill-green",
            )
        with lk3:
            render_kpi_card(
                "Precipitation 7-Day MAE",
                f"{pr_m.get('horizon_7day_mae', 'N/A')} mm",
                f"RMSE: {pr_m.get('horizon_7day_rmse', 'N/A')} mm | Day-1 MAE: {pr_m.get('day1_mae', 'N/A')} mm",
                badge_text=f"Persistence: {pr_m.get('persistence_baseline_mae', 'N/A')} mm",
                badge_class="ag-pill-slate",
            )
        with lk4:
            render_kpi_card(
                "Chronological Test Windows",
                f"{lstm_eval.get('test_window_count', 0)}",
                f"Dates: {' to '.join(lstm_eval.get('test_date_range', []))}",
                badge_text=f"Params: {lstm_meta.get('total_parameters', 0):,}",
                badge_class="ag-pill-green",
            )

        if lstm_eval.get("training_history"):
            st.plotly_chart(plot_lstm_training_curves_plotly(lstm_eval["training_history"]), use_container_width=True)

        with st.container(border=True):
            st.markdown("**Climate LSTM Architecture & Leakage-Free Temporal Design**")
            st.markdown(
                f"""
- **Architecture:** `{lstm_meta.get('architecture')}` (`{lstm_meta.get('total_parameters', 0):,}` parameters)
- **Inputs (`30` days × `8` features):** `{', '.join(lstm_meta.get('input_features', []))}`
- **Targets (`7` days × `3` variables):** `{', '.join(lstm_meta.get('target_variables', []))}`
- **Chronological Partitioning:** Data split strictly by time (`Train`: {lstm_meta['splits']['train_dates'][0]}–{lstm_meta['splits']['train_dates'][1]}, `Val`: {lstm_meta['splits']['val_dates'][0]}–{lstm_meta['splits']['val_dates'][1]}, `Test`: {lstm_meta['splits']['test_dates'][0]}–{lstm_meta['splits']['test_dates'][1]}) with feature scalers fit strictly on the training split.
"""
            )
    else:
        render_callout(
            "Climate LSTM Metrics Not Yet Generated",
            "Run 'python3 models/climate_lstm.py' to train and evaluate the LSTM time-series model.",
            variant="info",
        )
