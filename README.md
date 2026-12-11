# 🌱 AgriGuard AI
### Transfer Learning-Based Crop Disease Forecasting Model Linked to El Niño-Induced Micro-climate Variations

<p align="center">
  <strong>An AI-powered agricultural decision-support prototype combining computer vision, climate forecasting, environmental risk analysis, and farmer advisories.</strong>
</p>

<p align="center">
  ![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
  ![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit)
  ![Deep Learning](https://img.shields.io/badge/AI-Deep%20Learning-purple)
  ![MobileNetV2](https://img.shields.io/badge/Model-MobileNetV2-green)
  ![LSTM](https://img.shields.io/badge/Forecasting-LSTM-orange)
  ![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)
</p>

---

## 📌 Overview

**AgriGuard AI** is a research-oriented agricultural decision-support system designed to help users understand potential crop diseases and climate-related agricultural risks.

The platform integrates four major capabilities:

1. **AI-Based Disease Detection** – Uses a transfer-learning-based MobileNetV2 model to classify crop leaf images.
2. **Climate Forecasting** – Uses an LSTM neural network to forecast short-term weather variables.
3. **Environmental Disease Risk Assessment** – Evaluates environmental conditions that may favour specific crop diseases.
4. **Farmer Advisory System** – Provides practical, non-chemical recommendations based on crop and environmental conditions.

The system also incorporates large-scale climate indicators, including El Niño and La Niña context, using NOAA climate data.

> **Project objective:** Explore how computer vision and climate intelligence can work together to support more informed agricultural decisions.

---

## 🎯 Problem Statement

Agricultural productivity is affected by multiple interconnected factors:

- Crop diseases can damage plants and reduce agricultural output.
- Early identification of visible disease symptoms is challenging.
- Temperature, humidity, and rainfall influence disease-favourable conditions.
- Large-scale climate variations can influence regional weather patterns.
- Farmers need understandable and actionable information rather than isolated predictions.

Traditional approaches often evaluate crop symptoms and weather conditions separately.

AgriGuard AI explores an integrated approach that combines visual disease screening, short-term climate forecasting, and environmental risk assessment in one platform.

---

## 💡 Our Solution

AgriGuard AI brings together four intelligent components:

| Component | Technology | Purpose |
|---|---|---|
| Disease Detection | MobileNetV2 | Classifies crop leaf images |
| Climate Forecasting | LSTM | Forecasts the next 7 days of weather variables |
| Disease Risk Engine | Environmental scoring model | Estimates disease-favourable environmental conditions |
| Farmer Advisory | Rule-based recommendation logic | Provides practical crop-management suggestions |

These components work together to provide a broader view of crop health and environmental conditions.

---

## 🚀 Key Features

### 1. AI-Based Crop Disease Detection

- Upload crop leaf images for analysis.
- Image preprocessing and validation.
- MobileNetV2 transfer-learning architecture.
- Classification across 11 crop-health and disease categories.
- Confidence-based warnings.
- Out-of-distribution input rejection using confidence and entropy checks.

### 2. Climate Intelligence

- Weather information through Open-Meteo.
- Historical weather data analysis.
- Temperature, humidity, and rainfall monitoring.
- NOAA CPC climate indicators.
- El Niño and La Niña contextual analysis.

### 3. Seven-Day Climate Forecasting

An LSTM-based model uses the previous 30 days of weather and climate information to forecast:

- Mean temperature
- Relative humidity
- Precipitation

The forecasting model is designed to identify short-term environmental patterns.

### 4. Environmental Disease Risk Assessment

The risk engine evaluates environmental factors associated with selected crop diseases.

The scoring model considers:

- Relative humidity
- Temperature
- Rainfall
- Wetness-related conditions

Risk categories:

| Score | Risk Level |
|---|---|
| 0–30 | Low |
| 31–60 | Moderate |
| 61–80 | High |
| 81–100 | Very High |

**Important:** This score represents environmental favourability for disease development. It is not a calibrated probability of infection.

### 5. Farmer Advisory System

The platform provides non-chemical recommendations, including:

- Irrigation timing
- Canopy management
- Tool sanitation
- Residue management
- Post-rain crop scouting
- Crop-specific management suggestions

### 6. Interactive Dashboard

The Streamlit application contains eight main sections:

1. Overview
2. AI Disease Detection
3. Weather Intelligence
4. Disease Risk Forecast
5. Climate Intelligence
6. Farmer Advisory
7. Model Performance
8. About the Research

---

## 🌾 Supported Crops and Disease Categories

The disease classification model supports four crops and 11 classes.

| Crop | Supported Classes |
|---|---|
| Corn | Common Rust, Healthy, Northern Leaf Blight |
| Pepper Bell | Bacterial Spot, Healthy |
| Potato | Early Blight, Healthy, Late Blight |
| Tomato | Early Blight, Healthy, Late Blight |

---

## 🧠 System Architecture

AgriGuard AI follows a modular, four-layer architecture.

```mermaid
flowchart TD
    A["User / Streamlit Dashboard"] --> B["Presentation Layer"]
    B --> C["Service Layer"]
    C --> D["Model Layer"]
    C --> E["External Data Sources"]

    D --> F["MobileNetV2 Disease Detection"]
    D --> G["LSTM Climate Forecasting"]
    C --> H["Environmental Risk Engine"]
    C --> I["Farmer Advisory Engine"]

    E --> J["Open-Meteo Weather API"]
    E --> K["NOAA CPC Climate Data"]

    F --> L["Integrated Results"]
    G --> L
    H --> L
    I --> L
    L --> A
```

### Architecture Layers

| Layer | Responsibility |
|---|---|
| Presentation | Streamlit dashboard and user interaction |
| Service | Data processing, weather integration, risk calculations and application logic |
| Model | MobileNetV2 and LSTM inference |
| Data | Dataset files, configuration, cached information and model artifacts |

---

## ⚙️ Machine Learning Methodology

### A. MobileNetV2 – Disease Classification

The image classification component uses MobileNetV2 with ImageNet-pretrained weights.

**Model architecture:**

- Input: 224 × 224 × 3 RGB image
- Pretrained MobileNetV2 backbone
- Global Average Pooling
- Dropout: 0.30
- Dense output layer: 11 classes
- Softmax activation

**Training approach:**

1. Freeze the pretrained backbone and train the classification head.
2. Fine-tune the top 25 non-batch-normalization layers.
3. Use class weighting to address class imbalance.
4. Apply early stopping and learning-rate reduction.

### B. LSTM – Climate Forecasting

The climate model uses historical weather and climate observations to forecast seven days of environmental variables.

**Input:**
- Previous 30 days
- Eight input features

**Output:**
- Next seven days
- Mean temperature, relative humidity and precipitation

**Model architecture:**

```text
Input: (30, 8)
       |
LSTM (64)
       |
Dropout (0.20)
       |
LSTM (32)
       |
Dropout (0.15)
       |
Dense (32, ReLU)
       |
Dense (21)
       |
Reshape (7, 3)
       |
7-Day Forecast
```

---

## 📊 Model Performance

The following results are reported in the project's current research documentation.

### MobileNetV2 – PlantVillage Test Set

| Metric | Result |
|---|---:|
| Test Accuracy | 90.42% |
| Balanced Accuracy | 90.46% |
| Macro F1-Score | 0.8994 |
| Healthy Specificity | 97.25% |
| Diseased Sensitivity | 95.69% |

### External Evaluation – PlantDoc

| Metric | Result |
|---|---:|
| Zero-shot Raw Accuracy | 21.85% |
| Balanced Accuracy | 19.20% |

The external evaluation demonstrates a substantial domain-shift challenge between controlled dataset images and field-condition images.

### LSTM – Seven-Day Forecasting

| Variable | Test MAE |
|---|---:|
| Temperature | 1.1782 °C |
| Relative Humidity | 7.6021% |
| Precipitation | 2.7005 mm/day |

Rainfall prediction remains challenging due to its intermittent and variable nature.

> **Research transparency:** Results are dataset-specific and should not be interpreted as guaranteed real-world agricultural performance.

---

## 📚 Dataset and Data Sources

### PlantVillage

Used for the primary crop disease classification dataset.

- 3,651 unique images.
- 11 classification categories.
- Grouped train/validation/test split.
- 70% training, 15% validation and 15% testing.
- Random seed: 42.
- Exact duplicate checking using SHA-256 hashes.

### PlantDoc

Used for external zero-shot evaluation.

- 151 tomato field images.
- 63 healthy images.
- 88 early-blight images.
- Held out from model training.

### Climate and Weather Sources

| Source | Purpose |
|---|---|
| Open-Meteo | Current, forecast and historical weather information |
| NOAA CPC | Oceanic climate indicators, including RONI and ONI |

**Climate indicators:** RONI and ONI provide climate context and are used as LSTM input features. They are not direct multipliers in the environmental disease-risk formula.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Deep Learning | Keras 3 |
| Backend Engine | PyTorch backend in recorded project metadata |
| Image Classification | MobileNetV2 |
| Time-Series Forecasting | LSTM |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow, OpenCV |
| Machine Learning Utilities | Scikit-learn |
| Visualization | Plotly, Matplotlib |
| Weather Integration | Open-Meteo API |
| Climate Data | NOAA CPC |
| Testing | Pytest |
| Caching | JSON-based caching |

---

## 💻 Installation and Setup

Follow these steps to run AgriGuard AI locally.

### Prerequisites

- Python installed on your system.
- Git.
- Internet connection for external weather and climate data.
- Required model and project files.

### 1. Clone the Repository

```bash
git clone https://github.com/Saish-Gaikwad/AgriGuard-AI-Submission.git
```

### 2. Open the Project

```bash
cd AgriGuard-AI-Submission
```

### 3. Navigate to the Code Folder

```bash
cd "05 CODE"
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

On Windows, if `python` is not recognized, use:

```powershell
py -m pip install -r requirements.txt
```

### 5. Run the Application

```bash
python -m streamlit run app.py
```

On Windows, you can also use:

```powershell
py -m streamlit run app.py
```

### 6. Open the Dashboard

Visit:

```text
http://localhost:8501
```

---

## 📁 Repository Structure

```text
AgriGuard-AI-Submission/
│
├── 01 ONEPAGE/
│
├── 02 LOGBOOK/
│
├── 03 REPORT/
│
├── 04 PPTS/
│
├── 05 CODE/
│   ├── assets/
│   ├── components/
│   ├── config/
│   ├── data/
│   ├── docs/
│   ├── models/
│   ├── pages/
│   ├── services/
│   ├── tests/
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
│
├── 06 RESEARCH PAPER/
│
├── 07 POSTER/
│
└── README.md
```

The root-level README introduces the complete submission. The `05 CODE` folder contains the actual application source code and its technical documentation.

---

## 🧪 Testing

The project includes automated tests for important application components.

Test categories include:

- Application smoke tests
- Data validation
- Disease prediction
- Risk engine
- Weather service
- Climate forecasting
- Advisory functionality

Run the tests from the `05 CODE` directory:

```bash
python -m pytest -q
```

Some tests depend on generated datasets, evaluation reports and processed artifacts. Ensure the required artifacts are available before interpreting the test results.

---

## ⚠️ Limitations

AgriGuard AI is a research prototype and has limitations:

1. **Domain Shift:** Performance on field images can differ significantly from controlled training datasets.
2. **Limited External Data:** The PlantDoc evaluation covers only a small tomato image subset.
3. **Geographical Coverage:** Climate experiments use a specific study location and do not establish nationwide accuracy.
4. **Rainfall Forecasting:** Precipitation is difficult to predict because of its intermittent nature.
5. **Risk Calibration:** Environmental risk scores have not been calibrated against observed disease incidence.
6. **Climate Attribution:** The current implementation does not establish causal effects of El Niño or La Niña on individual disease outbreaks.
7. **Weather Data:** API values are gridded or modelled estimates, not direct farm-sensor measurements.

The system should support research and decision-making, not replace expert agricultural diagnosis or field validation.

---

## 🔮 Future Scope

Potential future improvements include:

- More field-condition crop images.
- Improved domain adaptation.
- Multi-location climate modelling.
- Local calibration of environmental risk scores.
- Improved rainfall forecasting.
- Additional crop and disease categories.
- Regional-language farmer advisories.
- Integration with IoT-based farm sensors.
- Field validation with agricultural experts.
- Further evaluation of ENSO-related climate effects.

---

## 🌍 Research Contribution

AgriGuard AI explores an integrated approach to agricultural intelligence by combining:

- Transfer learning for crop disease image classification.
- Time-series deep learning for short-term climate forecasting.
- Large-scale climate indicators for contextual analysis.
- Environmental scoring for disease-favourable conditions.
- Practical non-chemical farmer advisories.

Rather than treating crop disease detection and climate forecasting as independent tasks, the project investigates how these capabilities can be brought together in a unified decision-support platform.

---

## ⚖️ Disclaimer

AgriGuard AI is an academic research and demonstration prototype.

- Disease predictions are model-generated classifications, not confirmed diagnoses.
- Environmental risk scores are indicators of favourable conditions, not infection probabilities.
- Weather and climate forecasts may differ from actual local conditions.
- Recommendations are general informational suggestions.

Always validate important agricultural decisions with field observations and qualified agricultural experts.

---

## 👨‍💻 Project Information

**Project:** AgriGuard AI

**Research Theme:** Transfer Learning-Based Crop Disease Forecasting Model Linked to El Niño-Induced Micro-climate Variations

**Platform:** Python and Streamlit

**Repository:** [AgriGuard-AI-Submission](https://github.com/Saish-Gaikwad/AgriGuard-AI-Submission)

---

<p align="center">
  <strong>🌱 Building a smarter connection between crop health and climate intelligence.</strong>
  <br/>
  <em>AgriGuard AI — From Detection to Climate-Aware Decision Support.</em>
</p>
