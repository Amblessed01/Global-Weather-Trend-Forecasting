
# Global Weather Trend Forecasting & Climate Analysis

**Author:** ThankGod Israel  
**Assessment:** PM Accelerator — AI / Data Science Technical Assessment  
**Project Focus:** Weather Forecasting | Time-Series Analysis | Machine Learning | Climate Analytics | Explainable AI

---

## About PM Accelerator

**Mission:** *"I'm on a mission to help launch 1,000+ AI products and empower professionals like you to become the next generation of AI product leaders — impacting millions of lives through real-world innovation."* — Dr. Nancy Li, Founder of [PM Accelerator](https://pmaccelerator.io)

PM Accelerator empowers professionals and organizations to build, lead, and scale AI-driven products through hands-on mentorship and real-world execution. Through its nonprofit arm, **PMA Kids**, the organization also provides free product management education to underserved youth worldwide.

---

## 1. Project Overview

This project analyzes the **Global Weather Repository** dataset, comprising **170,928 daily records** across **41 meteorological and environmental features**, spanning May 2024 to October 2026.

The primary objective is to forecast temperature trends and uncover global climate patterns, weather anomalies, air-quality relationships, and geographical variations.

I implemented both the **Basic and Advanced assessment tracks**, comparing classical statistical time-series forecasting techniques against multiple machine learning models, ensemble learning, and Explainable AI (XAI).


### Project Visualizations

### a. Global Temperature Trends
![Global Temperature Trends](images/global_temperature_trends.png)

### b. Model Performance Comparison
![Model Performance](images/time_series_forecasting_arima_vs_sarimax.png")

### c. SHAP Explainability
![SHAP Explainability](images/shap_feature_impact_summary.png")

### d. Global Weather Distribution
![Global Weather Map](images/global_weather_map.png")

### e. Weather Anomaly Detection
![Anomaly Detection](images/anomaly_detection_extreme_temperature_and_wind_speed_outliers.png")



### Project Objectives

- Analyze global weather patterns and temperature trends.
- Perform data cleaning, preprocessing, and exploratory data analysis.
- Develop statistical forecasting models using ARIMA and SARIMAX.
- Compare multiple machine learning algorithms for temperature prediction.
- Improve predictive performance through ensemble learning.
- Apply SHAP and Permutation Importance for model interpretability.
- Detect unusual weather events using Isolation Forest.
- Investigate climate patterns, air quality, and geographical variations.

---

## 2. Dataset Source

The dataset used in this project was obtained from Kaggle.

| Dataset Information | Details |
|---|---|
| Dataset Name | Global Weather Repository |
| Original Source | Kaggle |
| Dataset Creator | nelgiriyewithana |
| File Format | CSV |
| Records Analyzed | 170,928 |
| Features | 41 |
| Coverage | May 2024 – October 2026 |

**Dataset Link:** [Global Weather Repository – Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)

The dataset was used for educational, analytical, and research purposes. Credit is attributed to the original dataset creator.

---

## 3. Repository Contents

```text
Global-Weather-Trend-Forecasting/
│
├── Weather_Trend_Forecasting.ipynb
│   # Executed Jupyter Notebook with charts, tables and interactive map
│
├── requirements.txt
│   # Python libraries required to reproduce the analysis
│
└── README.md
    # Project documentation, methodology and evaluation results
```

---

## 4. Technologies and Libraries

- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn, Plotly
- **Statistical Analysis:** SciPy, Statsmodels
- **Machine Learning:** Scikit-learn
- **Gradient Boosting:** XGBoost, LightGBM, AdaBoost
- **Time-Series Forecasting:** ARIMA, SARIMAX
- **Explainable AI:** SHAP
- **Anomaly Detection:** Isolation Forest
- **Development Environment:** Jupyter Notebook

---

## 5. How to Run the Project

### Step 1: Clone the repository

```bash
git clone <your-repository-url>
```

### Step 2: Navigate into the repository folder

```bash
cd Global-Weather-Trend-Forecasting
```

Replace the folder name with your actual repository folder name if different.

### Step 3: Create a virtual environment (recommended)

```bash
python -m venv weather_env
```

Activate it on Windows:

```bash
weather_env\Scripts\activate
```

### Step 4: Install the required packages

```bash
pip install -r requirements.txt
```

### Step 5: Download the dataset

Download the Global Weather Repository CSV file from:

https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository


### Step 6: Run the notebook

```bash
jupyter notebook
```

Open `Weather_Trend_Forecasting.ipynb` and execute the cells sequentially.

---

## 6. Methodology & Key Results

### 6.1 Data Cleaning & Preprocessing (Basic Track)

**Missing Value Imputation:** I audited all 41 columns and imputed missing numerical features using column medians to minimize the influence of extreme weather observations. Categorical columns were imputed using their respective modes.

**Outlier Treatment:** I applied Interquartile Range (IQR) capping to `temperature_celsius`, `precip_mm`, `wind_kph`, `pressure_mb`, and `humidity` to reduce the influence of extreme sensor values on baseline models. An unclipped copy (`df_unclipped`) was retained for anomaly detection.

**Feature Scaling:** I generated standardized (`StandardScaler`) and normalized (`MinMaxScaler`) datasets for downstream modeling.

### 6.2 Exploratory Data Analysis (Basic Track)

**Core Weather Correlations:** The correlation matrix across core meteorological parameters revealed strong positive relationships between `temperature_celsius`, `feels_like_celsius`, and `uv_index`, alongside inverse relationships between atmospheric pressure (`pressure_mb`) and precipitation/cloud cover.

**Temperature & Precipitation Trends:** Aggregating global daily averages using `last_updated` revealed multi-year seasonal temperature patterns alongside localized precipitation fluctuations.

---

## 7. Statistical Time-Series Forecasting: ARIMA vs. SARIMAX

**Location:** Riyadh, Saudi Arabia

To benchmark statistical forecasting in an arid, high-temperature climate, I extracted 881 continuous daily observations for Riyadh, Saudi Arabia.

I performed an Augmented Dickey-Fuller (ADF) stationarity test, obtaining a p-value of 0.5030. Based on the stationarity assessment, first-order differencing (d = 1) was applied.

Both models were evaluated using a chronological 80/20 train-test split.

### Model Performance

| Model | MAE (°C) | RMSE (°C) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| Basic ARIMA(5,1,1) | 7.0632 | 7.7052 | 20.55 | -2.9869 |
| Advanced SARIMAX(2,1,1) × (1,0,1,7) | 2.5756 | 3.1013 | 7.53 | 0.3541 |

**Key Takeaway:** Upgrading from univariate ARIMA to seasonal SARIMAX with exogenous weather predictors (humidity, atmospheric pressure, and wind speed) reduced MAE by approximately **63.5%**, from 7.06°C to 2.58°C.

---

## 8. Multi-Model Comparison, Ensemble Learning & SHAP Explainability (Advanced Track)

I engineered leak-free, city-level autoregressive features to improve predictive performance.

### Feature Engineering

- `temp_lag_1`: Previous day's temperature.
- `temp_lag_2`: Temperature from two days earlier.
- `temp_lag_3`: Temperature from three days earlier.
- `temp_rolling_3`: Shifted three-day rolling temperature average.
- `day_of_year`: Calendar-based seasonal feature.

I evaluated five machine learning models alongside a blended ensemble using a chronological 80/20 train-test split.

### Model Performance Comparison

| Model | MAE (°C) | RMSE (°C) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 1.5220 | 2.2643 | 14.20 | 0.9044 |
| AdaBoost | 1.7235 | 2.5057 | 14.80 | 0.8829 |
| Random Forest | 1.3737 | 2.1148 | 12.80 | 0.9166 |
| LightGBM | 1.3459 | 2.0201 | 12.82 | 0.9239 |
| XGBoost | 1.3407 | 2.0127 | 12.66 | 0.9245 |
| **Blended Ensemble (All 5 Models)** | **1.3320** | **2.0225** | **12.72** | **0.9237** |

### Key Findings

**Best Overall MAE:** The Blended Ensemble achieved the lowest MAE of **1.3320°C**, outperforming all individual models.

**Best RMSE and R²:** XGBoost achieved an RMSE of 2.0127°C and an R² of 0.9245, indicating strong predictive performance.

### Explainable AI (SHAP & Permutation Importance)

I applied `shap.TreeExplainer` to the XGBoost model, generating SHAP beeswarm and global feature-importance plots.

I also used Permutation Importance with LightGBM to investigate the contribution of individual features.

Both interpretability approaches highlighted short-term temperature momentum (`temp_lag_1` and `temp_rolling_3`) and geographic latitude as important drivers of temperature predictions.

---

## 9. Unique Advanced Analyses

### 9.1 Anomaly Detection – Isolation Forest

I implemented Isolation Forest with a contamination parameter of 0.02 on the unclipped dataset to identify unusual weather observations.

**Results:**

- Total observations: 170,928
- Detected anomalies: 3,419

### Normal vs. Anomaly Profile

| Weather Parameter | Normal Observations | Anomalous Observations |
|---|---:|---:|
| Wind Speed (kph) | 12.51 | 20.68 |
| Precipitation (mm) | 0.09 | 2.14 |
| Humidity (%) | 66.85 | 77.38 |
| Atmospheric Pressure (mb) | 1014.17 | 1007.75 |

**Key Finding:** The detected anomalies were associated with higher average wind speeds, heavier precipitation, higher humidity, and lower atmospheric pressure.

These patterns suggest that the identified observations captured unusual combinations of meteorological conditions.

### 9.2 Climate Analysis

I analyzed monthly mean temperature trajectories across the Northern and Southern Hemispheres.

The results highlighted opposing seasonal temperature patterns, reflecting differences in seasonal cycles between the two hemispheres.

### 9.3 Environmental Impact – Air Quality Analysis

I investigated relationships between air-quality pollutants and meteorological variables.

The pollutants analyzed included:

- Carbon Monoxide (CO)
- Ozone (O₃)
- Nitrogen Dioxide (NO₂)
- Sulfur Dioxide (SO₂)
- Particulate Matter (PM2.5)
- Particulate Matter (PM10)

Cross-correlation analysis explored how wind speed, atmospheric pressure, and other weather conditions relate to pollutant concentrations.

The analysis highlighted relationships between wind-driven dispersion, atmospheric conditions, and particulate matter concentrations.

### 9.4 Geographical Patterns & Spatial Analysis

I conducted geographical analysis using continental boxplots and country-level summaries to quantify regional temperature differences.

The results highlighted higher average temperatures across several arid Middle Eastern and North African countries.

I also developed an interactive Plotly `scatter_geo` map to visualize global mean temperature and precipitation patterns simultaneously.

---

## 10. Overall Project Outcomes

The project demonstrates the application of statistical forecasting, machine learning, ensemble learning, anomaly detection, spatial analysis, and Explainable AI to a large-scale weather dataset.

Key outcomes include:

1. Processed and analyzed 170,928 weather observations across 41 features.
2. Improved statistical forecasting performance through seasonal SARIMAX and exogenous weather predictors.
3. Evaluated five machine learning models and a blended ensemble.
4. Achieved a minimum MAE of 1.3320°C using the blended ensemble.
5. Applied SHAP and Permutation Importance to interpret model predictions.
6. Identified 3,419 anomalous weather observations using Isolation Forest.
7. Investigated hemispheric climate patterns and weather-related air-quality relationships.
8. Developed interactive geographical visualizations of global weather patterns.

---

## 11. Conclusion

This project provided an opportunity to explore how statistical methods and machine learning techniques can be applied to global weather data for predictive analysis and climate-related insights.

By implementing both Basic and Advanced assessment tracks, I demonstrated the importance of data preprocessing, feature engineering, model evaluation, ensemble learning, and interpretability in developing reliable forecasting workflows.

The findings illustrate how data-driven approaches can support weather trend analysis, anomaly identification, environmental monitoring, and informed climate-related decision-making.

**The project represents my practical application of Data Science and Machine Learning to real-world environmental data challenges.**

---

## 12. Acknowledgements

- **PM Accelerator:** For the opportunity to undertake this AI/Data Science technical assessment.
- **Dr. Nancy Li:** Founder of PM Accelerator, for the organization's commitment to developing AI product leaders.
- **Kaggle:** For providing access to the Global Weather Repository dataset.
- **Original Dataset Creator:** nelgiriyewithana, for making the dataset available.

---

**Author:** ThankGod Israel  
**Project:** Global Weather Trend Forecasting & Climate Analysis  
**Assessment:** PM Accelerator — AI / Data Science Technical Assessment
