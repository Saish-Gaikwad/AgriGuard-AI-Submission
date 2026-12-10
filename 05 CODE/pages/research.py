"""Page 8: About the Research, Methodology, Citations & Limitations."""

from __future__ import annotations

import streamlit as st

from components.cards import render_callout
from components.styles import render_page_header


def render_research_page() -> None:
    render_page_header(
        "About the Research",
        "Multi-Crop Transfer Learning, LSTM Climate Forecasting, and Micro-Climate Disease Prediction Platform.",
        badges=[("Software-Only AI/ML Platform", "ag-pill-green"), ("Zero Hardware / IoT Dependencies", "ag-pill-slate")],
    )

    with st.container(border=True):
        st.markdown("### Abstract")
        st.write(
            "AgriGuard AI is a software-only multi-crop agricultural decision-support platform integrating "
            "(1) 11-class MobileNetV2 transfer learning across Corn, Pepper Bell, Potato, and Tomato leaves with "
            "out-of-distribution/unknown image rejection, (2) a two-layer Keras 3 LSTM climate forecasting model trained "
            "on multi-year daily weather sequences aligned with NOAA CPC RONI and ONI indices, (3) crop- and pathogen-specific "
            "environmental favourability scoring with an interactive What-If simulator, and (4) non-chemical preventive farmer advisories."
        )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("### Problem Statement")
            st.write(
                "Smallholder growers across diverse cropping systems face yield losses from fungal, oomycete, and bacterial "
                "pathogens (such as Alternaria solani, Phytophthora infestans, Puccinia sorghi, Exserohilum turcicum, and "
                "Xanthomonas campestris) that escalate rapidly when host-specific temperature and leaf-wetness thresholds align. "
                "Physical IoT weather stations are expensive, while standalone image classifiers are purely reactive."
            )
    with c2:
        with st.container(border=True):
            st.markdown("### Research Objectives")
            st.markdown(
                """
1. Train an 11-class MobileNetV2 multi-crop disease classifier on deduplicated, leaf-grouped PlantVillage imagery with unknown-image rejection.
2. Quantify field domain shift transparently using isolated external PlantDoc field photography.
3. Build and evaluate a chronological leakage-free LSTM time-series model combining historical weather with NOAA RONI/ONI climate indices.
4. Compute explainable, pathogen-specific 0–100 environmental favourability scores across both Open-Meteo NWP and LSTM forecasts.
5. Deliver crop-specific, non-chemical preventive advisories tied directly to forecast drivers and AI leaf scans.
"""
            )

    with st.container(border=True):
        st.markdown("### End-to-End System Architecture & Methodology")
        st.markdown(
            """
- **Multi-Crop Visual Screening Layer:** Input image validation (resolution, contrast, exposure, foliar HSV screening) → `224×224` normalization (`[-1, 1]`) → ImageNet-pretrained `MobileNetV2` + `GlobalAveragePooling2D` + `Dropout(0.30)` + 11-class Softmax + Shannon entropy & confidence out-of-distribution rejection gate.
- **LSTM Climate Forecasting Layer:** `30`-day multivariate sequences (`Temp Mean/Max/Min`, `RH`, `Rain`, `Dew-Point Depression`, `NOAA RONI`, `NOAA ONI`) → `LSTM(64)` → `Dropout(0.20)` → `LSTM(32)` → `Dense(32)` → `7`-day Temperature, Humidity, and Rainfall trajectory.
- **Weather Telemetry Layer:** Open-Meteo Forecast, Geocoding, and Historical Archive APIs with schema validation, disk TTL caching, and graceful offline fallbacks.
- **Crop-Specific Disease Risk Engine:** Weighted environmental favourability index (`30%` RH, `25%` Pathogen Thermal Curve, `25%` Rainfall Splash, `20%` Dew-Point Wetness Proxy) + interactive What-If Sensitivity Simulator.
- **Macro-Climate Layer:** Live parsing of NOAA CPC `RONI.ascii.txt`, `oni.ascii.txt`, and CPC ENSO Diagnostic Discussion status under NOAA's `±0.5°C` threshold across `>= 5` consecutive overlapping 3-month seasons.
"""
        )

    with st.container(border=True):
        st.markdown("### Key Peer-Reviewed Literature & Official Sources")
        st.markdown(
            """
1. **Hughes, D. P., & Salathé, M. (2015).** *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060. DOI: `10.48550/arXiv.1511.08060`
2. **Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016).** *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science, 7:1419. DOI: `10.3389/fpls.2016.01419`
3. **Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).** *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* IEEE/CVF CVPR, pp. 4510–4520. DOI: `10.1109/CVPR.2018.00474`
4. **Hochreiter, S., & Schmidhuber, J. (1997).** *Long Short-Term Memory.* Neural Computation, 9(8), 1735–1780. DOI: `10.1162/neco.1997.9.8.1735`
5. **Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020).** *PlantDoc: A Dataset for Visual Plant Disease Detection.* ACM CoDS-COMAD 2020, pp. 249–253. DOI: `10.1145/3371158.3371196`
6. **Madden, L., Pennypacker, S. P., & MacNab, A. A. (1978).** *FAST, a forecast system for Alternaria solani on tomato.* Phytopathology, 68(9), 1354–1358. DOI: `10.1094/Phyto-68-1354`
7. **Attri, K., Gupta, P., Kansal, S., Gupta, M., Goswami, M., & Thakur, S. (2024).** *Influence of Temperature and Relative Humidity on Spore Germination and Early Blight Disease Development of Tomato Caused by Alternaria solani.* Int. J. Econ. Plants. DOI: `10.23910/2/2024.5501a`
8. **L'Heureux, M. L., et al. (2024).** *A Relative Sea Surface Temperature Index for Classifying ENSO Events in a Changing Climate.* Journal of Climate. DOI: `10.1175/JCLI-D-23-0406.1`
9. **Rasmusson, E. M., & Carpenter, T. H. (1983).** *The Relationship Between Eastern Equatorial Pacific Sea Surface Temperatures and Rainfall over India and Sri Lanka.* Monthly Weather Review, 111(3), 517–528. DOI: `10.1175/1520-0493(1983)111<0517:TRBEEP>2.0.CO;2`
10. **Ahmad, A., Saraswat, D., & El Gamal, A. (2023).** *A Survey on Using Deep Learning Techniques for Plant Disease Diagnosis and Recommendations for Development of Appropriate Tools.* Smart Agricultural Technology, 3:100083. DOI: `10.1016/j.atech.2022.100083`
"""
        )

    l1, l2 = st.columns(2)
    with l1:
        render_callout(
            "Key Research Contributions",
            "Integrates zero-leakage 11-class multi-crop PlantVillage vision screening, chronological leakage-free Climate LSTM forecasting with NOAA RONI/ONI features, and pathogen-specific micro-climate risk scoring.",
            variant="info",
        )
    with l2:
        render_callout(
            "Scope Limitations & Future Work",
            "Studio-trained vision weights still exhibit domain shift on cluttered PlantDoc outdoor imagery; field-domain adaptation and multi-season in-situ disease incidence calibration remain essential next steps prior to autonomous deployment.",
            variant="warn",
        )
