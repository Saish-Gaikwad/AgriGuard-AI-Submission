# AgriGuard AI — Complete Project Documentation (Master Reference for Report, Poster, PPT & Final Thesis)

> **Project Title:** *AgriGuard AI: Multi-Crop Transfer Learning, LSTM Climate Forecasting, and Micro-Climate Crop Disease Prediction Platform*  
> **Repository / Workspace:** `TRANSFER-LEARNING-BASED-CROP-DISEASE-FORECASTING-MODE`  
> **System Type:** Software-Only AI/ML Agricultural Decision-Support System (Zero Hardware / IoT Dependencies)

---

## 1. Executive Summary (For 1-Page Report & Poster)

**AgriGuard AI** is an integrated, software-only agricultural intelligence platform that combines:
1. **Multi-Crop Visual Disease Screening (`MobileNetV2` Transfer Learning):** Classifies leaf images across **4 crops and 11 classes** (`Corn`, `Pepper Bell`, `Potato`, `Tomato` — both healthy and diseased foliage) with automated quality screening and out-of-distribution (OOD) unknown-image rejection.
2. **Multivariate Time-Series Climate Forecasting (`Keras 3 LSTM`):** Learns multi-year meteorological dynamics combined with official **NOAA CPC RONI and ONI** El Niño/La Niña climate indices to forecast 7-day Temperature, Relative Humidity, and Precipitation trajectories.
3. **Crop- & Pathogen-Specific Disease-Risk Forecasting:** Translates both Open-Meteo numerical weather forecasts and LSTM climate predictions into explainable `0–100` environmental disease-favourability scores, paired with an interactive **What-If Micro-Climate Simulator**.
4. **Crop-Specific Preventive Farmer Advisories:** Links active leaf scans and forecast risk drivers to non-chemical, culturally grounded field scouting and irrigation guidance.

---

## 2. Problem Statement & Motivation

- **Reactive vs. Proactive Gap:** Traditional CNN leaf classifiers detect disease only *after* visible lesions appear. Conversely, weather-driven forecasting models without visual confirmation lack symptom awareness.
- **Single-Crop Bottleneck:** Most academic prototypes classify a single crop in isolation without unknown-image rejection or pathogen-specific micro-climate differentiation.
- **Hardware Barrier:** Physical in-situ IoT weather stations and leaf-wetness sensors are expensive for smallholder farmers. AgriGuard AI eliminates hardware costs using free public APIs (**Open-Meteo** + **NOAA CPC**).
- **Scientific Rigor & Domain-Shift Transparency:** Many papers report ~99% PlantVillage accuracy without disclosing severe performance drops on cluttered outdoor field images. AgriGuard AI enforces leaf-grouped zero-leakage splits and explicitly benchmarks zero-shot generalization on **PlantDoc**.

---

## 3. System Architecture (4-Layer Modular Design)

```text
AgriGuard-AI/
├── app.py                        # Streamlit entry point, feed orchestrator & 8-page router
├── config/settings.py            # Multi-crop taxonomy, LSTM hyperparameters, API URLs, risk weights
├── data/
│   ├── prepare_datasets.py       # Sparse acquisition, SHA-256 deduplication & leaf-grouped splitting
│   ├── raw/                      # PlantVillage & PlantDoc sparse subsets
│   ├── processed/                # 224x224 RGB train/val/test/plantdoc splits + CSV manifests
│   ├── cache/                    # TTL JSON caches (Open-Meteo, NOAA ENSO, 8-yr archive, embeddings)
│   └── reports/                  # Empirical JSON reports & Matplotlib figures
├── models/
│   ├── preprocessing.py          # Shared MobileNetV2 normalization & foliar HSV validation
│   ├── train.py                  # 2-stage transfer-learning trainer (Stage 1 cached head + Stage 2 fine-tuning)
│   ├── evaluate.py               # Multi-crop PlantVillage & zero-shot PlantDoc evaluator
│   ├── predict.py                # Cached inference loader + Shannon entropy OOD rejection gate
│   ├── climate_lstm.py           # Keras 3 multivariate 2-layer LSTM climate forecaster
│   └── saved/                    # agriguard_mobilenetv2.keras, agriguard_climate_lstm.keras, scalers & metadata
├── services/
│   ├── weather_service.py        # Open-Meteo Forecast, Geocoding & 5-Yr Archive client
│   ├── climate_service.py        # NOAA CPC RONI, ONI & ENSO Diagnostic Discussion parser
│   ├── risk_engine.py            # Crop/pathogen-specific 0-100 risk engine & What-If simulator
│   └── advisory_service.py       # Multi-crop non-chemical preventive advisory engine
├── components/                   # Custom CSS, KPI cards, Plotly charts, sidebar & multi-crop uploader
├── pages/                        # 8 modular Streamlit dashboard views
└── tests/                        # 27 automated pytest unit, integrity, ML & UI smoke tests
```

---

## 4. Module-by-Module Technical Specifications

### 4.1 Multi-Crop Dataset Preparation & Zero-Leakage Controls
- **Primary Training & Held-Out Benchmark:** **PlantVillage** (Hughes & Salathé, 2015; CC-BY-SA-3.0).
- **11 Classes Across 4 Crops (capped at ≤ 350 samples/class for balanced representation):**
  - **Corn (Maize):** `Corn Common Rust` (*Puccinia sorghi*), `Corn Healthy`, `Corn Northern Leaf Blight` (*Exserohilum turcicum*)
  - **Pepper Bell:** `Pepper Bell Bacterial Spot` (*Xanthomonas campestris pv. vesicatoria*), `Pepper Bell Healthy`
  - **Potato:** `Potato Early Blight` (*Alternaria solani*), `Potato Healthy`, `Potato Late Blight` (*Phytophthora infestans*)
  - **Tomato:** `Tomato Early Blight` (*Alternaria solani*), `Tomato Healthy`, `Tomato Late Blight` (*Phytophthora infestans*)
- **Dataset Counts & Integrity:**
  - **Total Valid Unique Images:** `3,651` (`224×224` RGB)
  - **Leaf-Grouped Stratified Split (`70% / 15% / 15%`, `seed=42`):**
    - `Train`: `2,545` images
    - `Validation`: `553` images
    - `Test` (held-out): `553` images
  - **Leakage Verification:** Automated assertions in `prepare_datasets.py` and `tests/test_data_validation.py` guarantee **0 shared physical leaf groups** and **0 shared SHA-256 hashes** across `train`/`val`/`test`.
- **External Field Benchmark:** **PlantDoc** (Singh et al., 2020; CC-BY-4.0) — `151` Tomato field photos (`63` Healthy, `88` Early Blight) strictly isolated from training and used solely for zero-shot domain-shift evaluation.

### 4.2 Multi-Crop MobileNetV2 Transfer Learning (`models/train.py`, `models/predict.py`)
- **Backbone:** `MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))` (`2,272,075` total parameters).
- **Classification Head:** `GlobalAveragePooling2D` → `Dropout(0.30)` → `Dense(11, activation="softmax")`.
- **Two-Stage Training (Keras 3 on PyTorch backend):**
  1. **Stage 1 (Frozen Head, 12 epochs):** Extracts frozen `1280`-dim GAP embeddings with balanced class weights, `Adam(lr=1e-3)`, `EarlyStopping(patience=3)`. Reached **97.11% validation accuracy** (`val_loss = 0.1177`).
  2. **Stage 2 (Fine-Tuning, up to 2 epochs):** Unfreezes top `25` non-BatchNormalization layers, `Adam(lr=5e-5)`, `ReduceLROnPlateau`, `ModelCheckpoint`.
- **Empirical Evaluation Metrics (`data/reports/evaluation_metrics.json`):**
  - **PlantVillage Train Accuracy:** `96.82%` (`2,545` images)
  - **PlantVillage Validation Accuracy:** `95.66%` (`553` images)
  - **PlantVillage Held-Out Test Accuracy:** **`90.42%`** (`Macro F1 = 0.8994`, `Balanced Accuracy = 90.46%`, `Healthy Specificity = 97.25%`, `Diseased Sensitivity = 95.69%`)
  - **Per-Class Test Highlights (F1-Score):** Corn Common Rust `1.000`, Corn Healthy `0.991`, Corn Northern Leaf Blight `0.981`, Potato Early Blight `0.972`, Tomato Healthy `0.946`, Pepper Bell Healthy `0.897`, Potato Late Blight `0.889`, Pepper Bell Bacterial Spot `0.870`, Potato Healthy `0.857`, Tomato Late Blight `0.793`, Tomato Early Blight `0.697`.
  - **PlantDoc Zero-Shot Field Evaluation:** `21.85%` raw accuracy (`19.20%` balanced accuracy), transparently quantifying domain shift between studio and cluttered outdoor photography.
- **Unknown-Image & Quality Rejection Guardrails (`models/preprocessing.py` + `models/predict.py`):**
  - File size (`≤ 15 MB`), format (`JPG`, `PNG`, `WEBP`, `BMP`), Pillow integrity decoding, minimum resolution (`≥ 64×64`), aspect ratio (`≤ 4.5:1`), contrast/exposure checks (`gray_std ≥ 6.0`, `12 ≤ gray_mean ≤ 248`), HSV foliar coloration ratio (`≥ 5%` plant hues), and **OOD Entropy/Confidence Gate** (`confidence < 0.45` or `normalized_shannon_entropy > 0.78` triggers rejection).

### 4.3 Multivariate Climate LSTM Forecaster (`models/climate_lstm.py`)
- **Dataset:** `2018-01-01` to `2025-12-31` daily Open-Meteo Archive records for Nashik (`19.9975°N, 73.7898°E`) aligned chronologically with official **NOAA CPC RONI** (`RONI.ascii.txt`) and **ONI** (`oni.ascii.txt`) 3-month seasonal anomalies.
- **Input Sequence Shape:** `(30 days, 8 features)`:
  1. `temperature_2m_mean` (°C)
  2. `temperature_2m_max` (°C)
  3. `temperature_2m_min` (°C)
  4. `relative_humidity_2m_mean` (%)
  5. `precipitation_sum` (mm/day)
  6. `dew_point_depression` ($T - T_d$, °C)
  7. `roni_anomaly` (NOAA Relative Oceanic Niño Index, °C)
  8. `oni_anomaly` (NOAA Oceanic Niño Index, °C)
- **Output Horizon:** `(7 days, 3 targets)` → `temperature_2m_mean`, `relative_humidity_2m_mean`, `precipitation_sum`.
- **Architecture:** `Input(30, 8)` → `LSTM(64, return_sequences=True)` → `Dropout(0.20)` → `LSTM(32)` → `Dropout(0.15)` → `Dense(32, relu)` → `Dense(21, linear)` → `Reshape((7, 3))`.
- **Leakage-Free Chronological Split:** Raw daily series partitioned strictly by date *before* windowing (`Train`: 2,009 windows; `Val`: 402 windows; `Test`: 403 windows from `2024-10-19` to `2025-12-31`), with z-score scalers fit strictly on training data.
- **Held-Out Chronological Test Metrics (`data/reports/lstm_evaluation_metrics.json`):**
  - **Temperature (`°C`):** `7-Day MAE = 1.1782°C`, `RMSE = 1.5420°C`, `R² = 0.7426` (`Day-1 MAE = 1.0295°C`)
  - **Relative Humidity (`%`):** `7-Day MAE = 7.6021%`, `RMSE = 10.2134%`, `R² = 0.8046` (`Day-1 MAE = 6.5262%`)
  - **Precipitation (`mm/day`):** `7-Day MAE = 2.7005 mm/day` (**outperforms 7-day persistence baseline `3.2454 mm/day` by `0.5449 mm/day`**), `RMSE = 6.3974 mm/day`, `R² = 0.1908`

### 4.4 Crop- & Pathogen-Specific Disease Risk Engine (`services/risk_engine.py`)
- **Formula:**
  $$S = 100 \times \left(0.30 f_{\text{RH}} + 0.25 f_{T} + 0.25 f_{\text{Rain}} + 0.20 f_{\text{Wet}}\right)$$
- **Risk Bands:** `0–30 Low` | `31–60 Moderate` | `61–80 High` | `81–100 Very High`.
- **Pathogen-Specific Thermal & Moisture Profiles:**
  - **Tomato / Potato Early Blight (*Alternaria solani*):** Optimal `24–29°C`, RH ramp `65–92%`
  - **Tomato / Potato Late Blight (*Phytophthora infestans*):** Cool-humid optimal `15–21°C` (Potato `15–20°C`), RH ramp `70–92%`
  - **Pepper Bell Bacterial Spot (*Xanthomonas campestris*):** Warm-humid optimal `24–30°C`, RH ramp `65–90%`
  - **Corn Common Rust (*Puccinia sorghi*):** Optimal `16–25°C`, RH ramp `68–92%`
  - **Corn Northern Leaf Blight (*Exserohilum turcicum*):** Optimal `18–27°C`, RH ramp `65–90%`
- **Dual Forecast Driver & What-If Simulator:** Runs identically on Open-Meteo 7-day NWP forecasts, Climate LSTM 7-day forecasts, and user-controlled Temperature / RH / Rainfall What-If sliders (Magnus-Tetens dew-point estimation).
- **Scientific Separation:** NOAA RONI/ONI serves as macro-climate context and an LSTM input feature; it never artificially multiplies daily local disease-risk scores.

### 4.5 NOAA CPC Climate Monitoring & Farmer Advisories (`services/climate_service.py`, `services/advisory_service.py`)
- **NOAA CPC RONI & ONI:** Live parsing of `RONI.ascii.txt`, `oni.ascii.txt`, and `ensodisc.shtml` enforcing NOAA's `±0.5°C` sustained threshold over `≥ 5` consecutive overlapping 3-month seasons.
- **Crop-Specific Preventive Advisories:** Generates tailored non-chemical cultural advisories (irrigation timing, canopy pruning, hilling, tool sanitation, crop residue management, post-rain scouting) linked to active multi-crop scans and 7-day risk drivers. Never prescribes synthetic fungicides or chemical dosages.

---

## 5. Eight-Page Interactive Streamlit Dashboard (`app.py`, `pages/`)

1. **Overview (`pages/overview.py`):** Crop-aware KPIs (Current Weather, Crop Disease Risk, NOAA ENSO / LSTM, Latest Leaf Scan), 7-day risk & thermal optimum charts, and top priority advisories.
2. **AI Disease Detection (`pages/disease_detection.py`):** Multi-crop leaf upload + held-out sample selector across all 11 classes + PlantDoc, probability bars, entropy/OOD rejection feedback, and automatic crop sync.
3. **Weather Intelligence (`pages/weather.py`):** Global Open-Meteo city geocoding, coordinate selection, preset Indian/global tomato belts, hourly/daily humidity, dew-point, and precipitation charts.
4. **Disease Risk Forecast (`pages/risk_forecast.py`):** Crop & pathogen selector, Open-Meteo NWP vs. Climate LSTM forecast toggle, daily driver attribution table, and interactive What-If Micro-Climate Simulator.
5. **Climate Intelligence (`pages/climate.py`):** Live NOAA RONI/ONI 36-season trajectories, CPC Alert System status, Live 7-day Climate LSTM predictions vs. NWP, and 5-year historical Open-Meteo Archive comparison.
6. **Farmer Advisory (`pages/advisory.py`):** Crop-specific preventive action cards, scouting checklist, and non-prescription policy notice.
7. **Model Performance (`pages/model_performance.py`):** Interactive 11×11 PlantVillage confusion matrix, PlantDoc domain-shift confusion matrix, per-class precision/recall/F1 table, MobileNetV2 training curves, and Climate LSTM MAE/RMSE/R² vs. persistence baseline + LSTM loss curves.
8. **About the Research (`pages/research.py`):** Abstract, problem statement, 5 research objectives, end-to-end architecture, 10 peer-reviewed citations with DOIs, contributions, and limitations.

---

## 6. Verification & Automated Test Results

- **Automated Test Suite (`pytest -v`):** **`27 passed`** across:
  - `tests/test_app_smoke.py` (all 8 Streamlit pages + What-If simulator + multi-crop detection → advisory flow)
  - `tests/test_data_validation.py` (zero leaf-group leakage, zero hash leakage, 11 classes, PlantDoc isolation)
  - `tests/test_prediction.py` (11-class inference across all 4 crops, corrupted/tiny/blank/non-foliar rejection, OOD entropy rejection)
  - `tests/test_climate_lstm.py` (LSTM model/scaler/metrics existence, 7-day bounded physical forecast verification)
  - `tests/test_risk_engine.py` (0–100 bounds, NaN safety, multi-crop pathogen differentiation, What-If parity)
  - `tests/test_climate_and_advisory.py` (NOAA RONI 5-season sustained rules, non-chemical crop-specific advisories)
  - `tests/test_weather_service.py` (Open-Meteo schema parsing, coordinate guards, stale-cache & offline fallbacks)

---

## 7. Presentation & Poster Quick Reference (Slide Outline)

- **Slide 1 (Title):** AgriGuard AI: Multi-Crop Disease Detection, LSTM Climate Forecasting & Micro-Climate Risk Platform.
- **Slide 2 (Problem & Gap):** Reactive image-only models, single-crop limits, high IoT sensor cost, hidden domain shift.
- **Slide 3 (Objectives & Datasets):** 4 crops / 11 classes (3,651 PlantVillage images, zero leaf leakage) + PlantDoc (151 field images) + 8-year Open-Meteo Archive + NOAA RONI/ONI.
- **Slide 4 (System Architecture):** 4-layer software-only pipeline (MobileNetV2 + Keras 3 LSTM + Crop Risk Engine + 8-Page Streamlit UI).
- **Slide 5 (Vision Results):** `90.42%` 11-class held-out test accuracy (`0.8994` Macro F1), OOD entropy rejection, and PlantDoc domain-shift benchmark (`21.85%`).
- **Slide 6 (LSTM & Risk Results):** Climate LSTM (`1.18°C` Temp MAE, `7.60%` RH MAE, `2.70 mm` Rain MAE beating persistence), pathogen-specific 0–100 risk + What-If simulator.
- **Slide 7 (Conclusion & Future Work):** Complete end-to-end platform (`27/27` tests passing); future work on field-domain adaptation and multi-season epidemiological calibration.

---

## 8. Key Verified Citations

1. **Sandler et al. (2018).** *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* IEEE/CVF CVPR. DOI: `10.1109/CVPR.2018.00474`
2. **Hochreiter & Schmidhuber (1997).** *Long Short-Term Memory.* Neural Computation, 9(8). DOI: `10.1162/neco.1997.9.8.1735`
3. **Hughes & Salathé (2015).** *PlantVillage Dataset.* arXiv:1511.08060. DOI: `10.48550/arXiv.1511.08060`
4. **Mohanty et al. (2016).** *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science, 7:1419. DOI: `10.3389/fpls.2016.01419`
5. **Singh et al. (2020).** *PlantDoc: A Dataset for Visual Plant Disease Detection.* ACM CoDS-COMAD. DOI: `10.1145/3371158.3371196`
6. **Madden, Pennypacker, & MacNab (1978).** *FAST, a forecast system for Alternaria solani on tomato.* Phytopathology, 68(9). DOI: `10.1094/Phyto-68-1354`
7. **L'Heureux et al. (2024).** *A Relative Sea Surface Temperature Index for Classifying ENSO Events in a Changing Climate.* Journal of Climate. DOI: `10.1175/JCLI-D-23-0406.1`
8. **Attri et al. (2024).** *Influence of Temperature and Relative Humidity on Spore Germination and Early Blight Disease Development.* Int. J. Econ. Plants. DOI: `10.23910/2/2024.5501a`
9. **Rasmusson & Carpenter (1983).** *Equatorial Pacific SSTs and Rainfall over India and Sri Lanka.* Monthly Weather Review. DOI: `10.1175/1520-0493(1983)111<0517:TRBEEP>2.0.CO;2`
10. **Ahmad, Saraswat, & El Gamal (2023).** *Deep Learning Techniques for Plant Disease Diagnosis.* Smart Agricultural Technology, 3:100083. DOI: `10.1016/j.atech.2022.100083`
