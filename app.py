"""AgriGuard AI — Main Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="AgriGuard AI — Multi-Crop Disease & Climate Intelligence DSS",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.sidebar import render_sidebar
from components.styles import inject_custom_css
from config.settings import CROPS, DEFAULT_LOCATION, LSTM_MODEL_PATH
from models.climate_lstm import forecast_climate_lstm
from pages.advisory import render_advisory_page
from pages.climate import render_climate_page
from pages.disease_detection import render_disease_detection_page
from pages.model_performance import render_model_performance_page
from pages.overview import render_overview_page
from pages.research import render_research_page
from pages.risk_forecast import render_risk_forecast_page
from pages.weather import render_weather_page
from services.climate_service import fetch_climate_status
from services.risk_engine import assess_seven_day_forecast, resolve_crop_profile
from services.weather_service import fetch_weather_data


def _load_platform_feeds(
    location: dict,
    crop: str,
    disease: str | None,
    force_refresh: bool,
) -> tuple[dict, dict, dict, dict]:
    """Fetch weather, NOAA ENSO, Climate LSTM forecast, and evaluate crop-specific 7-day disease risk."""
    weather = fetch_weather_data(
        latitude=float(location["latitude"]),
        longitude=float(location["longitude"]),
        location_meta=location,
        force_refresh=force_refresh,
    )
    climate = fetch_climate_status(force_refresh=force_refresh)
    risk = assess_seven_day_forecast(weather.get("daily") or [], crop=crop, disease=disease)

    roni_val = float(climate.get("latest_roni") or 0.0)
    oni_val = float(climate.get("latest_oni") or 0.0)
    lstm_forecast = forecast_climate_lstm(
        latitude=float(location["latitude"]),
        longitude=float(location["longitude"]),
        roni_val=roni_val,
        oni_val=oni_val,
    )
    return weather, climate, risk, lstm_forecast


def main() -> None:
    inject_custom_css()

    if "selected_location" not in st.session_state:
        st.session_state["selected_location"] = dict(DEFAULT_LOCATION)
    if "selected_crop" not in st.session_state or st.session_state["selected_crop"] not in CROPS:
        st.session_state["selected_crop"] = "Tomato"

    location = st.session_state["selected_location"]
    crop = st.session_state["selected_crop"]
    disease_override = st.session_state.get("selected_disease_override")
    clean_crop, active_disease, _ = resolve_crop_profile(crop, disease_override)
    force_refresh = bool(st.session_state.pop("force_api_refresh", False))

    weather, climate, risk_assessment, lstm_forecast = _load_platform_feeds(
        location=location,
        crop=clean_crop,
        disease=active_disease,
        force_refresh=force_refresh,
    )

    lstm_status_lbl = (
        "Live 7-Day Ready"
        if lstm_forecast.get("status") == "ok"
        else ("Model Trained" if LSTM_MODEL_PATH.exists() else "Not Trained")
    )

    active_page = render_sidebar(
        active_location=location,
        weather_status=str(weather.get("status", "unavailable")).replace("_", " ").title(),
        climate_status=str(climate.get("phase", "Unavailable")),
        lstm_status=lstm_status_lbl,
    )

    if active_page == "Overview":
        render_overview_page(
            location=location,
            weather=weather,
            risk_assessment=risk_assessment,
            climate=climate,
            lstm_forecast=lstm_forecast,
            crop=clean_crop,
            disease=active_disease,
        )
    elif active_page == "AI Disease Detection":
        render_disease_detection_page()
    elif active_page == "Weather Intelligence":
        render_weather_page(location=location, weather=weather)
    elif active_page == "Disease Risk Forecast":
        render_risk_forecast_page(
            weather=weather,
            risk_assessment=risk_assessment,
            lstm_forecast=lstm_forecast,
            crop=clean_crop,
            disease=active_disease,
        )
    elif active_page == "Climate Intelligence":
        render_climate_page(location=location, weather=weather, climate=climate, lstm_forecast=lstm_forecast)
    elif active_page == "Farmer Advisory":
        render_advisory_page(location=location, risk_assessment=risk_assessment, crop=clean_crop)
    elif active_page == "Model Performance":
        render_model_performance_page()
    elif active_page == "About the Research":
        render_research_page()


if __name__ == "__main__":
    main()
