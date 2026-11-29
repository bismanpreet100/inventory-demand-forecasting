# StockSense: Inventory Demand Forecasting & Optimization

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Streamlit-1.42+-red.svg)](https://streamlit.io/)
[![ML](https://img.shields.io/badge/Scikit--Learn-1.4+-green.svg)](https://scikit-learn.org/)
[![Model](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen.svg)]()

> **A Third-Year B.Tech CSE (AIML) Capstone Project**  
> **Course:** Machine Learning & Artificial Intelligence (Semester 5)  
> **Evaluator:** Dr. Mohd Anas  

---

## 📌 1. Project Overview & Problem Statement

Retail inventory management requires balancing two competing operational challenges:
1. **Stockouts**: Underestimating demand leads to missed sales, customer churn, and lost revenue.
2. **Overstocking**: Overestimating demand ties up working capital and inflates warehousing/holding costs.

**StockSense** solves this problem through an end-to-end, reproducible Machine Learning pipeline that forecasts future multi-step demand at the individual **Store–Item level** and translates these predictions into automated, risk-managed **Inventory Replenishment Recommendations** (Safety Stock, Reorder Point, and Recommended Purchase Order Quantity).

---

## 🔬 2. Objectives & Methodology

In alignment with `StockSense_M2_Report.docx`, the project implements:
1. **Dataset Ingestion & Quality Profiling**: Verifies schema integrity across 913,000 records, 10 retail stores, and 50 unique items spanning 5 continuous years (2013-01-01 to 2017-12-31).
2. **Leakage-Safe Feature Engineering**:
   - **Calendar features**: Year, Month, Day, Day of Week, Is Weekend, Quarter, Day of Year, Week of Year.
   - **Historical Lags**: Lags at 1, 7, 14, and 28 days to capture autocorrelation and weekly seasonality.
   - **Shifted Rolling Window Statistics**: 7-day and 30-day moving averages and 7-day volatility standard deviations, strictly shifted by 1 day (`shift(1)`) so the prediction row never accesses its own or future targets.
   - **Out-of-Fold Target Encoding**: Historical store-level and item-level average sales computed **strictly on the training split**.
3. **Strict Chronological Train/Test Partitioning**:
   - **Training Set (2013–2016)**: 715,500 observations used for model fitting.
   - **Testing Set (2017)**: 182,500 observations of untouched future data for out-of-sample evaluation.
4. **Benchmarked Candidate Models**:
   - **Seasonal Naive Baseline**: Benchmarks predictions against the same weekday of the previous week (`lag_7`).
   - **Linear Regression**: Transparent parametric model establishing baseline linear feature relationships.
   - **Random Forest Regressor**: Captures non-linear feature interactions and feature splits.
   - **XGBoost Regressor**: Gradient-boosted decision trees delivering state-of-the-art tabular accuracy.
5. **Inventory Optimization Framework**:
   - **Lead Time Demand ($LTD$)**: Sum of daily forecast over supplier lead time $L$.
   - **Safety Stock ($SS$)**: $SS = z \times \sigma_d \times \sqrt{L}$ where $z$ represents the critical factor for 90%, 95%, 98%, or 99% cycle service levels.
   - **Reorder Point ($ROP$)**: $ROP = LTD + SS$.
   - **Replenishment Suggestion**: Dynamic alerts indicating whether current stock position requires immediate ordering.
   - **Order-Up-To Target Stock**: $S_{\text{target}} = \text{Forecast}(L + R) + SS$, with suggested order $Q = \max(0, \lceil S_{\text{target}} - S_{\text{current}} \rceil)$.
   - **Economic Order Quantity ($EOQ$)**: $EOQ = \sqrt{\frac{2 \cdot D_{\text{annual}} \cdot S}{H}}$.

---

## 📊 3. Model Performance Benchmark

Models were trained and evaluated on the untouched chronological 2017 test partition (182,500 samples):

| Model Architecture | MAE (Units) | RMSE (Units) | $R^2$ Score | WAPE (%) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Seasonal Naive (Lag-7)** | 8.841 | 11.597 | 0.8649 | 15.03% | Baseline Reference |
| **Linear Regression** | 6.892 | 9.002 | 0.9186 | 11.72% | Strong Baseline |
| **Random Forest** | 6.430 | 8.402 | 0.9291 | 10.93% | High Accuracy |
| **XGBoost (Champion)** | **6.194** | **8.062** | **0.9347** | **10.53%** | 🏆 **Best Performer** |

### Key Observations:
- **XGBoost** achieved the highest variance explained ($R^2 = 93.47\%$) and lowest error ($\text{RMSE} = 8.062$), outperforming the seasonal naive baseline by **30.5% RMSE reduction**.
- Feature importance analysis reveals that **`lag_7`** (weekly periodicity), **`item_avg`** (product popularity baseline), and **`rolling_mean_7`** (recent volume velocity) carry the highest predictive importance.

---

## 📁 4. Project Structure

```text
StockSense/
├── .streamlit/
│   └── config.toml               # Streamlit dark-mode configuration
├── models/
│   ├── best_model.joblib         # Serialized champion XGBoost model
│   ├── linear_regression.joblib  # Serialized Linear Regression model
│   ├── random_forest.joblib      # Serialized Random Forest model
│   ├── xgboost.joblib            # Serialized XGBoost model
│   ├── model_metrics.json        # Evaluation metrics across all models
│   ├── feature_metadata.json     # Feature columns, importance weights & encodings
│   ├── test_predictions_sample.csv # 2017 test set actual vs predicted values
│   └── eda_cache.joblib          # Precomputed aggregations for instant dashboard load
├── src/
│   ├── __init__.py               # Package marker
│   ├── data_loader.py            # Ingestion, validation checks, and EDA aggregations
│   ├── feature_engineering.py    # Temporal, lag, rolling features & chronological split
│   ├── model_training.py         # Multi-model training, scoring, and persistence
│   ├── forecasting_engine.py     # Recursive multi-step forecasting engine
│   └── inventory_optimizer.py    # Safety stock, ROP, target stock & EOQ logic
├── app.py                        # Streamlit 4-section interactive dashboard
├── train_pipeline.py             # End-to-end model training execution script
├── requirements.txt              # Project Python dependencies
├── README.md                     # Comprehensive documentation
├── train.csv                     # Historical dataset (913,000 rows)
├── test.csv                      # Test dataset
├── sample_submission.csv         # Kaggle benchmark submission template
└── StockSense_M2_Report.docx     # Academic Milestone 2 Project Report
```

---

## 🚀 5. Installation & Execution Guide

### Prerequisites
- Python 3.10 or 3.11
- Windows, macOS, or Linux

### Step 1: Clone or Navigate to the Project Folder
```powershell
cd "c:\Users\verma\OneDrive\Documents\SEM 5\AIML\StockSense"
```

### Step 2: Install Required Dependencies
```powershell
python -m pip install -r requirements.txt
```

### Step 3: Train the Models (Optional - Already Pre-Trained)
To re-run the entire data ingestion, feature engineering, and model training pipeline:
```powershell
python train_pipeline.py
```
*Execution takes ~25-30 seconds and automatically updates all serialized models in `models/`.*

### Step 4: Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```
The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## 🖥️ 6. Dashboard Sections Overview

The Streamlit dashboard features a clean, high-contrast dark theme divided into four dedicated sections:

### 1. 📊 Overview & Sales Analysis
- **Executive KPIs**: Total records (913,000), date coverage (5 years), 10 stores, 50 items, overall average daily sales.
- **Interactive Visualizations**:
  - 5-year aggregated daily sales trend.
  - Monthly sales volume showcasing annual summer peaks (June–July).
  - Store-level sales comparisons and rankings.
  - Top 10 best-selling items vs. bottom 10 low-volume items.
  - Day-of-week sales patterns demonstrating significant weekend surges.
  - Sales frequency distribution histogram.

### 2. 🧠 Model Performance & Benchmarking
- **Side-by-Side Model Comparison**: Tabular breakdown of MAE, RMSE, $R^2$, and WAPE on the untouched 2017 test set.
- **Visual Error Comparisons**: Comparative bar charts for RMSE and $R^2$.
- **Feature Importance Breakdown**: Grouped bar chart comparing XGBoost and Random Forest feature weights.
- **Actual vs. Predicted Plot**: 90-day out-of-sample visual tracking of predicted sales against ground truth.

### 3. 🔮 Demand Forecasting Engine
- **Interactive Selectors**: Choose any **Store (1–10)** and **Item (1–50)**.
- **Horizon Configuration**: Select between a **7-Day** or **30-Day** future forecast.
- **Recursive Forecasting**: Day-by-day auto-regressive prediction feeding previous outputs into rolling buffers without target leakage.
- **Interactive Forecast Chart**: Recent historical sales connected to future predicted points with a 95% confidence band.
- **Data Export**: One-click download of forecast results to CSV.

### 4. 📋 Inventory Optimization & Decision Support
- **Dynamic Scenario Inputs**: Enter current on-hand inventory, supplier lead time (1–21 days), target cycle service level (90% to 99%), and review period.
- **Actionable Status Alerts**:
  - 🚨 **REORDER REQUIRED**: Displayed when on-hand stock $\le$ Reorder Point, showing exact units to purchase.
  - 🟢 **STOCK SUFFICIENT**: Displayed when inventory is healthy, calculating remaining days of supply.
- **Core Replenishment Metrics**: Lead Time Demand ($LTD$), Safety Stock ($SS$), Reorder Point ($ROP$), and Target Stock.
- **30-Day Inventory Simulation Chart**: Visualizes projected inventory depletion against the safety floor and reorder point threshold.
- **Economic Order Quantity (EOQ)**: Built-in Wilson lot-size formula calculation.

---

## 💡 7. Viva / Academic Presentation FAQ

**Q1: How did you ensure there is no future-data leakage in your pipeline?**  
*Answer:* We implemented strict chronological partitioning: the models are trained only on 2013–2016 data and evaluated on 2017. All rolling statistics use `shift(1)` so the current day's target is never visible during feature extraction. Target encodings (store/item averages) are computed exclusively from training data.

**Q2: How does the model forecast 30 days ahead if lag features require yesterday's sales?**  
*Answer:* We use a **recursive multi-step forecasting strategy**. The model predicts day $t$, appends the predicted value $\hat{y}_t$ to an active history buffer, recalculates the calendar and lag features for day $t+1$, and repeats iteratively for all 30 days.

**Q3: How is Safety Stock calculated?**  
*Answer:* Using the standard stochastic inventory formula:  
$$SS = z \times \sigma_d \times \sqrt{L}$$  
Where $z$ is the standard normal critical value for the chosen service level (e.g., $z=1.645$ for 95%), $\sigma_d$ is the standard deviation of forecast demand error, and $L$ is supplier lead time in days.

---

## 👥 Contributors & Work Division

| Team Member | Primary Role | Code & System Modules | Documentation & Viva Focus |
| :--- | :--- | :--- | :--- |
| **Shwet Verma**<br>*(S24CSEU2636)* | **Data Engineering & EDA** | • `src/data_loader.py`<br>• `src/feature_engineering.py`<br>• `app.py` (Section 1: Overview & EDA) | • Dataset validation & schema profiling<br>• Leakage-safe lag/rolling feature extraction<br>• Seasonality & trend analysis |
| **Vasur Kanungo**<br>*(S24CSEU0147)* | **Machine Learning & Modeling** | • `src/model_training.py`<br>• `train_pipeline.py`<br>• `app.py` (Section 2: Model Performance) | • Chronological train/test split<br>• LR, RF, XGBoost training & tuning<br>• Evaluation metrics (MAE, RMSE, R², WAPE) |
| **Kushagra Agnihotri**<br>*(S24CSEU)* | **Forecasting, Inventory & UI** | • `src/forecasting_engine.py`<br>• `src/inventory_optimizer.py`<br>• `app.py` (Sections 3 & 4: Forecast & Inventory) | • Recursive multi-step 7/30-day forecasting<br>• Safety stock, ROP, EOQ replenishment logic<br>• Streamlit UI design & deployment |

**Course Evaluator:** Dr. Mohd Anas

