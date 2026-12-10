"""Page 6: Multi-Crop Preventive Farmer Advisory Engine."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.cards import render_advisory_card, render_callout, render_kpi_card, risk_badge_class
from components.styles import render_page_header
from config.settings import CROPS
from services.advisory_service import CROP_SPECIFIC_GUIDANCE, generate_farmer_advisories


def render_advisory_page(
    location: dict[str, Any],
    risk_assessment: dict[str, Any],
    crop: str = "Tomato",
) -> None:
    pred = st.session_state.get("latest_prediction")
    has_scan = bool(pred and pred.get("status") == "ok")
    active_crop = crop if crop in CROPS else "Tomato"
    if has_scan and pred.get("crop") in CROPS:
        active_crop = pred["crop"]

    render_page_header(
        f"Farmer Advisory & Preventive Guidance ({active_crop})",
        f"Actionable cultural and preventive recommendations derived from {location.get('name', 'farm')} weather & multi-crop AI screening.",
        badges=[
            (f"Crop: {active_crop}", "ag-pill-green"),
            ("Non-Chemical Preventive Focus", "ag-pill-slate"),
            ("AI Scan Linked" if has_scan else "Weather-Only Mode", "ag-pill-green" if has_scan else "ag-pill-slate"),
        ],
    )

    c1, c2 = st.columns(2)
    with c1:
        days = risk_assessment.get("days") or []
        if days and days[0].get("score") is not None:
            peak = risk_assessment["peak_day"]
            render_kpi_card(
                f"Current / Peak 7-Day {active_crop} Risk",
                f"{days[0]['score']:.1f} → {peak['score']:.1f}",
                f"Today: {days[0]['category']} | Peak on {peak['date']} ({peak['category']})",
                badge_text=peak["category"],
                badge_class=risk_badge_class(peak["category"]),
            )
        else:
            render_kpi_card("Environmental Risk", "Unavailable", "Forecast weather feed unavailable.", badge_text="Unavailable", badge_class="ag-pill-slate")

    with c2:
        if has_scan:
            is_healthy = bool(pred.get("is_healthy", "Healthy" in pred["predicted_class"]))
            render_kpi_card(
                "Linked AI Leaf Screening",
                pred["predicted_class"],
                f"Softmax: {pred['confidence']:.1%} (not diagnostic certainty) — {pred['certainty_label']}",
                badge_text=pred["predicted_class"],
                badge_class="ag-pill-green" if is_healthy else "ag-pill-red",
            )
        else:
            render_kpi_card(
                "Linked AI Leaf Screening",
                "No Leaf Scan Yet",
                "Scan a Corn, Pepper Bell, Potato, or Tomato leaf in AI Disease Detection to link symptom status.",
                badge_text="Optional Enhancement",
                badge_class="ag-pill-slate",
            )

    st.caption(
        "This is an experimental environmental disease-favourability index, not a validated probability of future infection. "
        "Modelled forecast inputs from Open-Meteo do not directly measure farm-level leaf wetness."
    )

    st.markdown('<div class="ag-section-title">Active Preventive Recommendations</div>', unsafe_allow_html=True)
    advisories = generate_farmer_advisories(
        risk_assessment=risk_assessment,
        latest_prediction=pred,
        crop=active_crop,
    )
    for adv in advisories:
        render_advisory_card(adv)

    guide = CROP_SPECIFIC_GUIDANCE.get(active_crop, CROP_SPECIFIC_GUIDANCE["Tomato"])
    with st.container(border=True):
        st.markdown(f"**Field Scouting Checklist for {active_crop}**")
        st.markdown(
            f"""
1. **Canopy Symptom Check:** {guide['scouting']}
2. **Cultural Hygiene & Sanitation:** {guide['hygiene']}
3. **Irrigation Timing:** {guide['irrigation']}
4. **Post-Rain Follow-Up:** Scout lower and shaded leaves 24–48 hours after rain or heavy morning dew.
"""
        )

    render_callout(
        "Agronomic Safety & Non-Prescription Policy",
        "AgriGuard AI provides educational and preventive crop management guidance only. It does NOT prescribe specific fungicides, bactericides, chemical concentrations, or application rates. Always consult your local Krishi Vigyan Kendra (KVK), state agricultural university, or certified agronomist for locally approved disease management protocols.",
        variant="warn",
    )
