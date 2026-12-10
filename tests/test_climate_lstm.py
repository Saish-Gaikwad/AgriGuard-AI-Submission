"""Tests for the Keras 3 Climate LSTM forecasting pipeline and evaluation artifacts."""

from __future__ import annotations

import json

from config.settings import (
    LSTM_FORECAST_HORIZON,
    LSTM_METADATA_PATH,
    LSTM_METRICS_PATH,
    LSTM_MODEL_PATH,
    LSTM_SCALER_PATH,
    LSTM_SEQ_LENGTH,
)
from models.climate_lstm import forecast_climate_lstm, get_loaded_lstm_model


def test_lstm_artifacts_and_evaluation_metrics_exist() -> None:
    assert LSTM_MODEL_PATH.exists(), "Saved Climate LSTM model must exist"
    assert LSTM_SCALER_PATH.exists(), "Climate LSTM scaler JSON must exist"
    assert LSTM_METADATA_PATH.exists(), "Climate LSTM metadata JSON must exist"
    assert LSTM_METRICS_PATH.exists(), "Climate LSTM evaluation metrics JSON must exist"

    model, info = get_loaded_lstm_model()
    assert model is not None
    assert info["status"] == "ready"

    metrics = json.loads(LSTM_METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["test_window_count"] > 100
    tm = metrics["target_metrics"]
    for target in ("temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum"):
        assert target in tm
        assert tm[target]["horizon_7day_mae"] >= 0.0
        assert tm[target]["horizon_7day_rmse"] >= 0.0


def test_lstm_inference_returns_physically_bounded_7day_forecast() -> None:
    sample_window = [
        {
            "date": f"2026-10-{1 + (i % 28):02d}",
            "temperature_2m_mean": 25.0 + (i % 3) * 0.4,
            "temperature_2m_max": 31.0,
            "temperature_2m_min": 19.0,
            "relative_humidity_2m_mean": 72.0,
            "precipitation_sum": 1.5,
            "dew_point_depression": 5.2,
            "roni_anomaly": 1.5,
            "oni_anomaly": 1.8,
        }
        for i in range(LSTM_SEQ_LENGTH)
    ]
    res = forecast_climate_lstm(roni_val=1.97, oni_val=2.46, recent_records=sample_window)
    assert res["status"] == "ok"
    assert len(res["days"]) == LSTM_FORECAST_HORIZON
    for day in res["days"]:
        assert 0.0 <= day["rh_mean"] <= 100.0
        assert day["precipitation_sum"] >= 0.0
        assert -40.0 <= day["temp_mean"] <= 60.0

