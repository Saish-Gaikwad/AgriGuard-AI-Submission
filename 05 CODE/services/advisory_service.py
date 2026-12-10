"""Preventive, multi-crop weather- and AI-linked Farmer Advisory Engine."""

from __future__ import annotations

from typing import Any

CROP_SPECIFIC_GUIDANCE: dict[str, dict[str, str]] = {
    "Tomato": {
        "scouting": "Inspect lower shaded foliage for concentric target spots (Early Blight) or water-soaked greasy blotches with white undersides (Late Blight).",
        "hygiene": "Prune non-productive lower suckers, stake indeterminate vines for canopy ventilation, and apply clean straw/plastic mulch to block soil splash.",
        "irrigation": "Irrigate at the root zone (drip/furrow) strictly in early morning so leaf surfaces dry rapidly after sunrise.",
    },
    "Potato": {
        "scouting": "Check lower and mid-canopy leaves after cool, misty nights for pale green water-soaked lesions (Late Blight) or concentric brown rings (Early Blight).",
        "hygiene": "Maintain firm soil hilling around tubers to shield against spore wash-down, remove volunteer potato plants, and destroy cull piles.",
        "irrigation": "Avoid late-evening overhead sprinkler runs; schedule irrigation in early morning and ensure furrows drain rapidly.",
    },
    "Pepper Bell": {
        "scouting": "Examine young and mature leaves for small water-soaked spots turning dark brown/black with yellow halos (Bacterial Spot).",
        "hygiene": "Do NOT work in pepper rows while foliage is wet—Xanthomonas bacteria spread rapidly via hands, clothing, and tools. Use certified disease-free transplants.",
        "irrigation": "Switch from overhead sprinklers to drip irrigation and sanitize pruning tools between plant beds.",
    },
    "Corn": {
        "scouting": "Inspect upper and mid-canopy leaves for cinnamon-brown pustules (Common Rust) or long cigar-shaped gray-green lesions (Northern Leaf Blight).",
        "hygiene": "Rotate out of continuous corn and manage infected crop residue post-harvest to reduce overwintering Exserohilum inoculum; prioritize resistant hybrids next season.",
        "irrigation": "Schedule center-pivot or furrow irrigation to minimize prolonged overnight canopy wetness during silking and tasseling.",
    },
}


def generate_farmer_advisories(
    risk_assessment: dict[str, Any] | None,
    latest_prediction: dict[str, Any] | None = None,
    crop: str | None = None,
) -> list[dict[str, str]]:
    """Generate transparent, crop-specific, non-chemical preventive advisories from forecast & AI outputs."""
    advisories: list[dict[str, str]] = []
    active_crop = crop or (risk_assessment or {}).get("crop") or "Tomato"
    active_disease = (risk_assessment or {}).get("disease") or "Early Blight"

    # 1. Link directly to latest AI leaf scan if available
    if latest_prediction and latest_prediction.get("status") == "ok":
        pred_class = latest_prediction.get("predicted_class", "")
        conf = float(latest_prediction.get("confidence", 0.0))
        uncertain = bool(latest_prediction.get("low_confidence", False))
        pred_crop = latest_prediction.get("crop") or (
            "Tomato" if pred_class in {"Healthy", "Tomato Early Blight"} else active_crop
        )
        active_crop = pred_crop
        is_healthy = bool(latest_prediction.get("is_healthy", "Healthy" in pred_class))
        crop_guide = CROP_SPECIFIC_GUIDANCE.get(pred_crop, CROP_SPECIFIC_GUIDANCE["Tomato"])

        if not is_healthy:
            if uncertain:
                advisories.append(
                    {
                        "title": f"Follow-up Field Verification Required ({pred_crop} — Low Confidence)",
                        "priority": "Action Recommended",
                        "risk_level": "Uncertain AI Flag",
                        "relevant_forecast_day": "Immediate",
                        "reason": (
                            f"Latest AI scan returned '{pred_class}' with low confidence ({conf:.1%}). "
                            "Visual overlap with nutrient stress or background clutter is possible."
                        ),
                        "recommended_action": (
                            f"Retake a well-lit close-up photo of a single {pred_crop} leaf against a plain neutral "
                            f"background. {crop_guide['scouting']} Consult a local agricultural officer before acting."
                        ),
                    }
                )
            else:
                advisories.append(
                    {
                        "title": f"Isolate Symptomatic {pred_crop} Foliage & Consult Extension Specialist",
                        "priority": "Urgent",
                        "risk_level": "AI Detection Alert",
                        "relevant_forecast_day": "Immediate (Today)",
                        "reason": (
                            f"Latest AI image analysis identified '{pred_class}' patterns at {conf:.1%} "
                            "model confidence (note: model confidence is not diagnostic certainty)."
                        ),
                        "recommended_action": (
                            f"{crop_guide['scouting']} {crop_guide['hygiene']} Consult your local Krishi Vigyan "
                            "Kendra (KVK) or state agricultural extension specialist for locally approved management options."
                        ),
                    }
                )
        else:
            advisories.append(
                {
                    "title": f"Maintain Preventive {pred_crop} Canopy Hygiene",
                    "priority": "Routine",
                    "risk_level": "Healthy Scan",
                    "relevant_forecast_day": "Ongoing",
                    "reason": f"Latest AI leaf scan was classified as '{pred_class}' ({conf:.1%} confidence).",
                    "recommended_action": (
                        f"Continue twice-weekly scouting of {pred_crop} foliage. {crop_guide['hygiene']} "
                        f"{crop_guide['irrigation']}"
                    ),
                }
            )

    crop_guide = CROP_SPECIFIC_GUIDANCE.get(active_crop, CROP_SPECIFIC_GUIDANCE["Tomato"])

    # 2. Link directly to 7-day weather-driven risk forecast
    days = (risk_assessment or {}).get("days") or []
    if not days or (risk_assessment or {}).get("status") != "ok":
        advisories.append(
            {
                "title": f"Weather Feed Unavailable — Use Direct {active_crop} Field Scouting",
                "priority": "Preventive Monitoring",
                "risk_level": "Unavailable",
                "relevant_forecast_day": "7-Day Window",
                "reason": "Live weather forecast data could not be retrieved for environmental risk scoring.",
                "recommended_action": (
                    f"{crop_guide['scouting']} Ensure rows remain well ventilated and retry weather sync when connected."
                ),
            }
        )
        return advisories

    high_days = [d for d in days if d.get("category") in {"High", "Very High"} or (d.get("score") or 0) >= 60.5]
    mod_days = [d for d in days if d.get("category") == "Moderate" or (30.5 <= (d.get("score") or 0) < 60.5)]
    rainy_days = [d for d in days if (d.get("precipitation_sum") or 0) >= 2.5]
    dew_days = [
        d for d in days
        if (d.get("dew_point_depression_mean") is not None and d["dew_point_depression_mean"] <= 2.5)
        or (d.get("rh_mean") is not None and d["rh_mean"] >= 80.0)
    ]

    if high_days:
        peak = max(high_days, key=lambda d: d["score"])
        advisories.append(
            {
                "title": f"Increase {active_crop} Scouting During High {active_disease} Favourability",
                "priority": "Urgent",
                "risk_level": f"{peak['category']} ({peak['score']:.1f}/100)",
                "relevant_forecast_day": f"Day {peak['day_index']} ({peak['date']}) & {len(high_days)} high-risk day(s)",
                "reason": peak["explanation"],
                "recommended_action": (
                    f"{crop_guide['scouting']} Avoid working inside wet foliage to prevent mechanical spore/bacterial "
                    "spread, and seek locally approved preventive extension guidance if early symptoms emerge."
                ),
            }
        )

    if dew_days:
        first_dew = dew_days[0]
        advisories.append(
            {
                "title": f"Shift {active_crop} Irrigation to Early Morning & Reduce Leaf Wetness",
                "priority": "Action Recommended" if high_days else "Preventive Monitoring",
                "risk_level": f"{first_dew['category']} ({first_dew['score']:.1f}/100)",
                "relevant_forecast_day": ", ".join(f"Day {d['day_index']} ({d['date']})" for d in dew_days[:3]),
                "reason": (
                    f"Elevated humidity (up to {max(d['rh_mean'] or 0 for d in dew_days):.0f}% RH) and/or "
                    f"narrow dew-point depression indicate prolonged leaf moisture favourable to {active_disease}."
                ),
                "recommended_action": crop_guide["irrigation"],
            }
        )

    if rainy_days:
        heaviest = max(rainy_days, key=lambda d: d["precipitation_sum"] or 0)
        advisories.append(
            {
                "title": f"Mitigate Splash Dispersal & Inspect {active_crop} Plots After Rainfall",
                "priority": "Action Recommended",
                "risk_level": f"{heaviest['category']} ({heaviest['score']:.1f}/100)",
                "relevant_forecast_day": f"Day {heaviest['day_index']} ({heaviest['date']})",
                "reason": (
                    f"Forecast precipitation of {heaviest['precipitation_sum']:.1f} mm on {heaviest['date']} "
                    f"can splash soil-borne or foliar inoculum across {active_crop} canopies."
                ),
                "recommended_action": (
                    f"Ensure raised beds and drainage channels are clear prior to rainfall. {crop_guide['hygiene']} "
                    "Scout susceptible foliage 24–48 hours after rain stops."
                ),
            }
        )

    if mod_days and not high_days:
        sample = max(mod_days, key=lambda d: d["score"])
        advisories.append(
            {
                "title": f"Preventive Canopy Airflow & Hygiene ({active_crop} — {active_disease})",
                "priority": "Preventive Monitoring",
                "risk_level": f"{sample['category']} ({sample['score']:.1f}/100)",
                "relevant_forecast_day": f"{len(mod_days)} Moderate-risk forecast day(s)",
                "reason": sample["explanation"],
                "recommended_action": crop_guide["hygiene"],
            }
        )

    if not high_days and not mod_days and not rainy_days and not dew_days:
        first = days[0]
        advisories.append(
            {
                "title": f"Low Environmental Risk for {active_crop} — Standard Field Hygiene",
                "priority": "Routine",
                "risk_level": f"Low ({first['score']:.1f}/100)",
                "relevant_forecast_day": "Days 1–7",
                "reason": (
                    f"All 7 forecast days remain in the Low environmental favourability band (0–30/100) "
                    f"for {active_crop} ({active_disease}) due to low ambient moisture and/or lack of rainfall."
                ),
                "recommended_action": (
                    f"Maintain balanced {active_crop} crop nutrition, inspect drip lines, and continue routine weekly visual checks."
                ),
            }
        )

    return advisories
