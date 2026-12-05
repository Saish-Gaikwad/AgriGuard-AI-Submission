"""Keras 3 LSTM multi-variate climate forecasting model using historical weather and NOAA ENSO indices."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    ACTIVE_KERAS_BACKEND,
    API_TIMEOUT_SECONDS,
    DEFAULT_LOCATION,
    LSTM_BATCH_SIZE,
    LSTM_EPOCHS,
    LSTM_FEATURES,
    LSTM_FORECAST_HORIZON,
    LSTM_HIDDEN_UNITS_1,
    LSTM_HIDDEN_UNITS_2,
    LSTM_HISTORICAL_CACHE_PATH,
    LSTM_LEARNING_RATE,
    LSTM_METADATA_PATH,
    LSTM_METRICS_PATH,
    LSTM_MODEL_PATH,
    LSTM_SCALER_PATH,
    LSTM_SEQ_LENGTH,
    LSTM_TARGETS,
    LSTM_TRAINING_CURVES_PATH,
    NOAA_ONI_URL,
    NOAA_RONI_URL,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
    RANDOM_SEED,
)
from services.climate_service import SEASON_ORDER, parse_noaa_ascii_table
from services.risk_engine import estimate_dew_point_celsius
import keras

# Map calendar month (1..12) to centered 3-month NOAA season code
MONTH_TO_SEASON = {
    1: "DJF",
    2: "JFM",
    3: "FMA",
    4: "MAM",
    5: "AMJ",
    6: "MJJ",
    7: "JJA",
    8: "JAS",
    9: "ASO",
    10: "SON",
    11: "OND",
    12: "NDJ",
}


def _fetch_full_noaa_enso_lookup() -> dict[tuple[int, str], float]:
    """Fetch complete historical NOAA RONI and ONI tables for temporal alignment."""
    roni_map: dict[tuple[int, str], float] = {}
    oni_map: dict[tuple[int, str], float] = {}

    try:
        r_resp = requests.get(NOAA_RONI_URL, timeout=API_TIMEOUT_SECONDS)
        r_resp.raise_for_status()
        for rec in parse_noaa_ascii_table(r_resp.text, has_total_column=False):
            roni_map[(int(rec["year"]), rec["season"])] = float(rec["anomaly"])
    except Exception:  # noqa: BLE001
        pass

    try:
        o_resp = requests.get(NOAA_ONI_URL, timeout=API_TIMEOUT_SECONDS)
        o_resp.raise_for_status()
        for rec in parse_noaa_ascii_table(o_resp.text, has_total_column=True):
            oni_map[(int(rec["year"]), rec["season"])] = float(rec["anomaly"])
    except Exception:  # noqa: BLE001
        pass

    return {"roni": roni_map, "oni": oni_map}


def _lookup_enso_for_date(
    day_str: str,
    enso_maps: dict[str, dict[tuple[int, str], float]],
    fallback_roni: float = 0.0,
    fallback_oni: float = 0.0,
) -> tuple[float, float]:
    dt = date.fromisoformat(day_str[:10])
    seas = MONTH_TO_SEASON[dt.month]
    roni_map = enso_maps.get("roni", {})
    oni_map = enso_maps.get("oni", {})

    r_val = roni_map.get((dt.year, seas))
    if r_val is None and roni_map:
        # Use nearest prior season if latest month isn't published yet
        prior = sorted(k for k in roni_map if k[0] <= dt.year)
        if prior:
            r_val = roni_map[prior[-1]]
    o_val = oni_map.get((dt.year, seas))
    if o_val is None and oni_map:
        prior_o = sorted(k for k in oni_map if k[0] <= dt.year)
        if prior_o:
            o_val = oni_map[prior_o[-1]]

    return (
        float(r_val if r_val is not None else fallback_roni),
        float(o_val if o_val is not None else fallback_oni),
    )


def fetch_historical_climate_records(
    latitude: float = DEFAULT_LOCATION["latitude"],
    longitude: float = DEFAULT_LOCATION["longitude"],
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch multi-year daily weather records aligned with NOAA RONI & ONI indices."""
    if not force_refresh and LSTM_HISTORICAL_CACHE_PATH.exists():
        try:
            cached = json.loads(LSTM_HISTORICAL_CACHE_PATH.read_text(encoding="utf-8"))
            if (
                abs(float(cached.get("latitude", 0)) - latitude) < 0.05
                and abs(float(cached.get("longitude", 0)) - longitude) < 0.05
                and len(cached.get("records") or []) >= 1500
            ):
                return cached["records"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": (
            "temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
            "relative_humidity_2m_mean,precipitation_sum,dew_point_2m_mean"
        ),
        "timezone": "auto",
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=max(API_TIMEOUT_SECONDS, 25))
    resp.raise_for_status()
    daily = resp.json().get("daily") or {}
    dates = daily.get("time") or []
    if len(dates) < 365:
        raise ValueError("Insufficient historical daily archive records returned by Open-Meteo.")

    enso_maps = _fetch_full_noaa_enso_lookup()

    t_means = daily.get("temperature_2m_mean") or []
    t_maxs = daily.get("temperature_2m_max") or []
    t_mins = daily.get("temperature_2m_min") or []
    rhs = daily.get("relative_humidity_2m_mean") or []
    rains = daily.get("precipitation_sum") or []
    dews = daily.get("dew_point_2m_mean") or []

    records: list[dict[str, Any]] = []
    for i, d_str in enumerate(dates):
        tm = t_means[i] if i < len(t_means) else None
        tx = t_maxs[i] if i < len(t_maxs) else None
        tn = t_mins[i] if i < len(t_mins) else None
        rh = rhs[i] if i < len(rhs) else None
        pr = rains[i] if i < len(rains) else None
        dp = dews[i] if i < len(dews) else None

        if any(v is None for v in (tm, tx, tn, rh, pr)):
            continue

        tm_f = float(tm)
        rh_f = float(max(1.0, min(100.0, float(rh))))
        if dp is None:
            dp_f = estimate_dew_point_celsius(tm_f, rh_f)
        else:
            dp_f = float(dp)
        dep = max(0.0, round(tm_f - dp_f, 3))
        roni_v, oni_v = _lookup_enso_for_date(d_str, enso_maps)

        records.append(
            {
                "date": d_str,
                "temperature_2m_mean": round(tm_f, 3),
                "temperature_2m_max": round(float(tx), 3),
                "temperature_2m_min": round(float(tn), 3),
                "relative_humidity_2m_mean": round(rh_f, 3),
                "precipitation_sum": round(max(0.0, float(pr)), 3),
                "dew_point_depression": dep,
                "roni_anomaly": round(roni_v, 3),
                "oni_anomaly": round(oni_v, 3),
            }
        )

    LSTM_HISTORICAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    LSTM_HISTORICAL_CACHE_PATH.write_text(
        json.dumps(
            {
                "latitude": latitude,
                "longitude": longitude,
                "start_date": start_date,
                "end_date": end_date,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return records


def _records_to_arrays(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    x_mat = np.array([[float(r[feat]) for feat in LSTM_FEATURES] for r in records], dtype=np.float32)
    y_mat = np.array([[float(r[tgt]) for tgt in LSTM_TARGETS] for r in records], dtype=np.float32)
    return x_mat, y_mat


def _build_windows(
    x_scaled: np.ndarray,
    y_scaled: np.ndarray,
    seq_len: int = LSTM_SEQ_LENGTH,
    horizon: int = LSTM_FORECAST_HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    total = len(x_scaled)
    for i in range(total - seq_len - horizon + 1):
        xs.append(x_scaled[i : i + seq_len])
        ys.append(y_scaled[i + seq_len : i + seq_len + horizon])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def build_climate_lstm_model(
    seq_len: int = LSTM_SEQ_LENGTH,
    num_features: int = len(LSTM_FEATURES),
    horizon: int = LSTM_FORECAST_HORIZON,
    num_targets: int = len(LSTM_TARGETS),
) -> keras.Model:
    """Build two-layer Keras 3 LSTM architecture for 7-day climate forecasting."""
    inputs = keras.Input(shape=(seq_len, num_features), name="climate_sequence")
    x = keras.layers.LSTM(LSTM_HIDDEN_UNITS_1, return_sequences=True, name="lstm_encoder_1")(inputs)
    x = keras.layers.Dropout(0.20, name="lstm_dropout_1")(x)
    x = keras.layers.LSTM(LSTM_HIDDEN_UNITS_2, return_sequences=False, name="lstm_encoder_2")(x)
    x = keras.layers.Dropout(0.15, name="lstm_dropout_2")(x)
    x = keras.layers.Dense(32, activation="relu", name="climate_dense")(x)
    x = keras.layers.Dense(horizon * num_targets, activation="linear", name="forecast_flat")(x)
    outputs = keras.layers.Reshape((horizon, num_targets), name="forecast_7day")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="AgriGuard_Climate_LSTM")
    return model


def _save_lstm_training_curves(hist: dict[str, list[float]], out_path: Path) -> None:
    epochs = list(range(1, len(hist.get("loss", [])) + 1))
    if not epochs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=140)
    axes[0].plot(epochs, hist["loss"], marker="o", label="Train Loss (Huber)", color="#1B5E20")
    axes[0].plot(epochs, hist["val_loss"], marker="s", label="Val Loss (Huber)", color="#D97706")
    axes[0].set_title("Climate LSTM Loss Progression")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized Huber Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, hist["mae"], marker="o", label="Train MAE (norm)", color="#1B5E20")
    axes[1].plot(epochs, hist["val_mae"], marker="s", label="Val MAE (norm)", color="#0284C7")
    axes[1].set_title("Climate LSTM MAE Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Normalized MAE")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    plt.tight_layout(w_pad=3.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_climate_lstm(
    epochs: int = LSTM_EPOCHS,
    batch_size: int = LSTM_BATCH_SIZE,
    force_refresh_data: bool = False,
) -> dict[str, Any]:
    """Train, validate, and evaluate the climate LSTM on strictly chronological splits."""
    keras.utils.set_random_seed(RANDOM_SEED)
    records = fetch_historical_climate_records(force_refresh=force_refresh_data)
    n_total = len(records)

    # Strictly chronological partition BEFORE window construction to guarantee zero leakage
    train_end = int(n_total * 0.70)
    val_end = int(n_total * 0.85)
    train_recs = records[:train_end]
    val_recs = records[train_end:val_end]
    test_recs = records[val_end:]

    x_tr_raw, y_tr_raw = _records_to_arrays(train_recs)
    x_va_raw, y_va_raw = _records_to_arrays(val_recs)
    x_te_raw, y_te_raw = _records_to_arrays(test_recs)

    # Fit normalization strictly on training partition
    x_mean = x_tr_raw.mean(axis=0)
    x_std = np.where(x_tr_raw.std(axis=0) < 1e-6, 1.0, x_tr_raw.std(axis=0))
    y_mean = y_tr_raw.mean(axis=0)
    y_std = np.where(y_tr_raw.std(axis=0) < 1e-6, 1.0, y_tr_raw.std(axis=0))

    scaler_payload = {
        "features": LSTM_FEATURES,
        "targets": LSTM_TARGETS,
        "x_mean": [round(float(v), 6) for v in x_mean],
        "x_std": [round(float(v), 6) for v in x_std],
        "y_mean": [round(float(v), 6) for v in y_mean],
        "y_std": [round(float(v), 6) for v in y_std],
    }

    x_tr = (x_tr_raw - x_mean) / x_std
    y_tr = (y_tr_raw - y_mean) / y_std
    x_va = (x_va_raw - x_mean) / x_std
    y_va = (y_va_raw - y_mean) / y_std
    x_te = (x_te_raw - x_mean) / x_std
    y_te = (y_te_raw - y_mean) / y_std

    X_train, Y_train = _build_windows(x_tr, y_tr)
    X_val, Y_val = _build_windows(x_va, y_va)
    X_test, Y_test = _build_windows(x_te, y_te)

    model = build_climate_lstm_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LSTM_LEARNING_RATE),
        loss="huber",
        metrics=["mae"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
    ]

    print(
        f"Training AgriGuard Climate LSTM (backend={ACTIVE_KERAS_BACKEND}): "
        f"Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)} windows..."
    )
    history_obj = model.fit(
        X_train,
        Y_train,
        validation_data=(X_val, Y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    # Save model & scaler
    LSTM_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(LSTM_MODEL_PATH)
    LSTM_SCALER_PATH.write_text(json.dumps(scaler_payload, indent=2), encoding="utf-8")

    # Evaluate on held-out chronological test set in real physical units
    pred_scaled = model.predict(X_test, verbose=0)
    pred_phys = pred_scaled * y_std + y_mean
    true_phys = Y_test * y_std + y_mean

    # Clip physically impossible outputs
    pred_phys[:, :, 1] = np.clip(pred_phys[:, :, 1], 0.0, 100.0)
    pred_phys[:, :, 2] = np.clip(pred_phys[:, :, 2], 0.0, None)

    # Persistence baseline: repeat the last day of input window (temp_mean=idx0, rh=idx3, rain=idx4)
    x_te_unscaled = X_test * x_std + x_mean
    last_day_targets = x_te_unscaled[:, -1, [0, 3, 4]]
    pers_phys = np.repeat(last_day_targets[:, None, :], LSTM_FORECAST_HORIZON, axis=1)

    target_metrics: dict[str, Any] = {}
    unit_map = {
        "temperature_2m_mean": "°C",
        "relative_humidity_2m_mean": "%",
        "precipitation_sum": "mm/day",
    }
    for t_idx, t_name in enumerate(LSTM_TARGETS):
        y_t = true_phys[:, :, t_idx].reshape(-1)
        y_p = pred_phys[:, :, t_idx].reshape(-1)
        y_b = pers_phys[:, :, t_idx].reshape(-1)

        day1_t = true_phys[:, 0, t_idx]
        day1_p = pred_phys[:, 0, t_idx]

        mae = float(mean_absolute_error(y_t, y_p))
        rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
        r2 = float(r2_score(y_t, y_p))
        pers_mae = float(mean_absolute_error(y_t, y_b))
        pers_rmse = float(np.sqrt(mean_squared_error(y_t, y_b)))

        target_metrics[t_name] = {
            "unit": unit_map[t_name],
            "horizon_7day_mae": round(mae, 4),
            "horizon_7day_rmse": round(rmse, 4),
            "horizon_7day_r2": round(r2, 4),
            "day1_mae": round(float(mean_absolute_error(day1_t, day1_p)), 4),
            "day1_rmse": round(float(np.sqrt(mean_squared_error(day1_t, day1_p))), 4),
            "persistence_baseline_mae": round(pers_mae, 4),
            "persistence_baseline_rmse": round(pers_rmse, 4),
            "mae_improvement_vs_persistence": round(pers_mae - mae, 4),
        }

    hist_clean = {k: [round(float(v), 6) for v in vals] for k, vals in history_obj.history.items()}
    _save_lstm_training_curves(hist_clean, LSTM_TRAINING_CURVES_PATH)

    metadata = {
        "model_name": "AgriGuard Climate LSTM",
        "architecture": f"LSTM({LSTM_HIDDEN_UNITS_1}) -> Dropout(0.20) -> LSTM({LSTM_HIDDEN_UNITS_2}) -> Dense(32) -> Reshape({LSTM_FORECAST_HORIZON}x{len(LSTM_TARGETS)})",
        "keras_version": keras.__version__,
        "keras_backend": ACTIVE_KERAS_BACKEND,
        "sequence_length_days": LSTM_SEQ_LENGTH,
        "forecast_horizon_days": LSTM_FORECAST_HORIZON,
        "input_features": LSTM_FEATURES,
        "target_variables": LSTM_TARGETS,
        "total_parameters": int(model.count_params()),
        "training_location": DEFAULT_LOCATION["name"],
        "date_range": {"start": records[0]["date"], "end": records[-1]["date"], "total_days": n_total},
        "splits": {
            "train_days": len(train_recs),
            "val_days": len(val_recs),
            "test_days": len(test_recs),
            "train_windows": len(X_train),
            "val_windows": len(X_val),
            "test_windows": len(X_test),
            "train_dates": [train_recs[0]["date"], train_recs[-1]["date"]],
            "val_dates": [val_recs[0]["date"], val_recs[-1]["date"]],
            "test_dates": [test_recs[0]["date"], test_recs[-1]["date"]],
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    LSTM_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "backend": ACTIVE_KERAS_BACKEND,
        "test_window_count": len(X_test),
        "test_date_range": [test_recs[0]["date"], test_recs[-1]["date"]],
        "target_metrics": target_metrics,
        "training_history": hist_clean,
        "epochs_trained": len(hist_clean.get("loss", [])),
    }
    LSTM_METRICS_PATH.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    print("LSTM Training & Evaluation complete!")
    for name, m in target_metrics.items():
        print(
            f"  {name:26s}: MAE={m['horizon_7day_mae']} {m['unit']}, "
            f"RMSE={m['horizon_7day_rmse']} {m['unit']}, R2={m['horizon_7day_r2']} "
            f"(vs persistence MAE={m['persistence_baseline_mae']})"
        )
    return {"metadata": metadata, "evaluation": eval_payload}


@lru_cache(maxsize=1)
def get_loaded_lstm_model() -> tuple[keras.Model | None, dict[str, Any]]:
    """Load the saved Climate LSTM model and scaler once into memory."""
    if not LSTM_MODEL_PATH.exists() or not LSTM_SCALER_PATH.exists():
        return None, {
            "status": "missing_model",
            "error": "Climate LSTM model or scaler not found. Run 'python models/climate_lstm.py' first.",
        }
    try:
        model = keras.saving.load_model(LSTM_MODEL_PATH)
        scaler = json.loads(LSTM_SCALER_PATH.read_text(encoding="utf-8"))
        meta = json.loads(LSTM_METADATA_PATH.read_text(encoding="utf-8")) if LSTM_METADATA_PATH.exists() else {}
        return model, {"status": "ready", "scaler": scaler, "metadata": meta, "backend": ACTIVE_KERAS_BACKEND}
    except Exception as exc:  # noqa: BLE001
        return None, {"status": "load_error", "error": f"Failed to load LSTM model: {exc}"}


def _fetch_recent_30_days(
    latitude: float,
    longitude: float,
    roni_val: float,
    oni_val: float,
) -> list[dict[str, Any]]:
    """Fetch the most recent 30 days of daily weather for live LSTM inference."""
    end_d = date.today() - timedelta(days=1)
    start_d = end_d - timedelta(days=LSTM_SEQ_LENGTH + 4)

    try:
        resp = requests.get(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "past_days": LSTM_SEQ_LENGTH + 2,
                "forecast_days": 1,
                "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum",
                "hourly": "relative_humidity_2m,dew_point_2m",
                "timezone": "auto",
            },
            timeout=API_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        raw = resp.json()
        daily = raw.get("daily") or {}
        hourly = raw.get("hourly") or {}

        dates = daily.get("time") or []
        h_times = hourly.get("time") or []
        h_rh = hourly.get("relative_humidity_2m") or []
        h_dew = hourly.get("dew_point_2m") or []

        rh_by_day: dict[str, list[float]] = {}
        dew_by_day: dict[str, list[float]] = {}
        for idx, ts in enumerate(h_times):
            ds = str(ts)[:10]
            if idx < len(h_rh) and h_rh[idx] is not None:
                rh_by_day.setdefault(ds, []).append(float(h_rh[idx]))
            if idx < len(h_dew) and h_dew[idx] is not None:
                dew_by_day.setdefault(ds, []).append(float(h_dew[idx]))

        t_means = daily.get("temperature_2m_mean") or []
        t_maxs = daily.get("temperature_2m_max") or []
        t_mins = daily.get("temperature_2m_min") or []
        rains = daily.get("precipitation_sum") or []

        recs: list[dict[str, Any]] = []
        for i, d_str in enumerate(dates):
            if d_str > end_d.isoformat():
                continue
            tm = t_means[i] if i < len(t_means) else None
            tx = t_maxs[i] if i < len(t_maxs) else None
            tn = t_mins[i] if i < len(t_mins) else None
            pr = rains[i] if i < len(rains) else 0.0
            if tm is None or tx is None or tn is None:
                continue
            rh_list = rh_by_day.get(d_str, [])
            dew_list = dew_by_day.get(d_str, [])
            rh_mean = sum(rh_list) / len(rh_list) if rh_list else 65.0
            dew_mean = sum(dew_list) / len(dew_list) if dew_list else estimate_dew_point_celsius(float(tm), rh_mean)
            recs.append(
                {
                    "date": d_str,
                    "temperature_2m_mean": float(tm),
                    "temperature_2m_max": float(tx),
                    "temperature_2m_min": float(tn),
                    "relative_humidity_2m_mean": float(max(1.0, min(100.0, rh_mean))),
                    "precipitation_sum": float(max(0.0, pr if pr is not None else 0.0)),
                    "dew_point_depression": max(0.0, float(tm) - dew_mean),
                    "roni_anomaly": float(roni_val),
                    "oni_anomaly": float(oni_val),
                }
            )
        if len(recs) >= LSTM_SEQ_LENGTH:
            return recs[-LSTM_SEQ_LENGTH:]
    except Exception:  # noqa: BLE001
        pass

    # Fallback: use latest records from historical cache if live API is offline
    if LSTM_HISTORICAL_CACHE_PATH.exists():
        try:
            cached = json.loads(LSTM_HISTORICAL_CACHE_PATH.read_text(encoding="utf-8"))
            recs = cached.get("records") or []
            if len(recs) >= LSTM_SEQ_LENGTH:
                return recs[-LSTM_SEQ_LENGTH:]
        except (OSError, json.JSONDecodeError):
            pass
    return []


def forecast_climate_lstm(
    latitude: float = DEFAULT_LOCATION["latitude"],
    longitude: float = DEFAULT_LOCATION["longitude"],
    roni_val: float = 0.0,
    oni_val: float = 0.0,
    recent_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run live 7-day climate forecasting using the trained Keras 3 LSTM model."""
    model, info = get_loaded_lstm_model()
    if model is None:
        return {"status": "unavailable", "error": info.get("error"), "days": []}

    seq_records = recent_records or _fetch_recent_30_days(latitude, longitude, roni_val, oni_val)
    if len(seq_records) < LSTM_SEQ_LENGTH:
        return {
            "status": "unavailable",
            "error": f"Requires {LSTM_SEQ_LENGTH} days of recent weather history for LSTM input.",
            "days": [],
        }

    window = seq_records[-LSTM_SEQ_LENGTH:]
    scaler = info["scaler"]
    x_mean = np.array(scaler["x_mean"], dtype=np.float32)
    x_std = np.array(scaler["x_std"], dtype=np.float32)
    y_mean = np.array(scaler["y_mean"], dtype=np.float32)
    y_std = np.array(scaler["y_std"], dtype=np.float32)

    x_raw = np.array([[float(r[f]) for f in LSTM_FEATURES] for r in window], dtype=np.float32)
    x_scaled = ((x_raw - x_mean) / x_std)[None, :, :]
    pred_scaled = model.predict(x_scaled, verbose=0)[0]
    pred_phys = pred_scaled * y_std + y_mean

    start_forecast_date = date.today()
    days: list[dict[str, Any]] = []
    for i in range(LSTM_FORECAST_HORIZON):
        d_date = (start_forecast_date + timedelta(days=i)).isoformat()
        t_mean = round(float(pred_phys[i, 0]), 2)
        rh_mean = round(float(np.clip(pred_phys[i, 1], 5.0, 100.0)), 1)
        rain_mm = round(float(max(0.0, pred_phys[i, 2])), 2)
        dew_pt = estimate_dew_point_celsius(t_mean, rh_mean)
        dep = round(max(0.0, t_mean - dew_pt), 2)
        days.append(
            {
                "day_index": i + 1,
                "date": d_date,
                "weather_label": "LSTM Climate Forecast",
                "temp_mean": t_mean,
                "temp_min": round(t_mean - 4.0, 2),
                "temp_max": round(t_mean + 4.0, 2),
                "rh_mean": rh_mean,
                "precipitation_sum": rain_mm,
                "dew_point_mean": dew_pt,
                "dew_point_depression_mean": dep,
                "hours_rh_ge_85": round(max(0.0, (rh_mean - 65.0) / 3.0), 1),
            }
        )

    return {
        "status": "ok",
        "source": "AgriGuard Climate LSTM (Open-Meteo History + NOAA RONI/ONI)",
        "input_window_start": window[0]["date"],
        "input_window_end": window[-1]["date"],
        "enso_context_used": {"roni": roni_val, "oni": oni_val},
        "days": days,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgriGuard AI Climate LSTM Forecaster.")
    parser.add_argument("--epochs", type=int, default=LSTM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=LSTM_BATCH_SIZE)
    parser.add_argument("--refresh-data", action="store_true")
    args = parser.parse_args()
    train_climate_lstm(epochs=args.epochs, batch_size=args.batch_size, force_refresh_data=args.refresh_data)


if __name__ == "__main__":
    main()

