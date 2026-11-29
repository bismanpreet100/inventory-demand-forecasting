"""
StockSense - Model Training & Evaluation Pipeline
Orchestrates data loading, feature engineering, chronological train/test splitting,
model training (Linear Regression, Random Forest, XGBoost), evaluation, and artifact saving.
"""

import sys
import os
import time
import json
import joblib

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_raw_data, get_dataset_summary, get_aggregated_trends
from src.feature_engineering import prepare_modeling_dataset
from src.model_training import train_and_evaluate_all_models


def run_pipeline():
    print("=" * 70)
    print("   STOCKSENSE: INVENTORY DEMAND FORECASTING & OPTIMIZATION PIPELINE")
    print("=" * 70)
    
    # -------------------------------------------------------------
    # Step 1: Data Ingestion & Quality Validation
    # -------------------------------------------------------------
    print("\n[Step 1/5] Ingesting and Validating Dataset...")
    t0 = time.time()
    df = load_raw_data("train.csv")
    summary = get_dataset_summary(df)
    print(f"-> Successfully loaded {summary['total_records']:,} records across {summary['total_days']} days.")
    print(f"-> Date coverage: {summary['start_date']} to {summary['end_date']}")
    print(f"-> Stores: {summary['total_stores']} | Items: {summary['total_items']} | Series: {summary['total_series']}")
    print(f"-> Missing values: {summary['missing_values']} | Duplicate records: {summary['duplicate_rows']}")
    print(f"-> Ingestion completed in {time.time() - t0:.2f}s.")
    
    # Precompute and cache EDA aggregations for fast Streamlit loading
    print("\n[Step 2/5] Precomputing Aggregated Trends for Dashboard...")
    eda_cache = get_aggregated_trends(df)
    eda_cache["dataset_summary"] = summary
    os.makedirs("models", exist_ok=True)
    joblib.dump(eda_cache, os.path.join("models", "eda_cache.joblib"))
    print("-> Aggregated trends saved to models/eda_cache.joblib.")
    
    # -------------------------------------------------------------
    # Step 3: Feature Engineering with Chronological Splitting
    # -------------------------------------------------------------
    print("\n[Step 3/5] Engineering Temporal & Historical Lag Features...")
    t_feat = time.time()
    # Split chronologically: Train on 2013-2016, Test on 2017 (strict future evaluation)
    split_date = "2017-01-01"
    X_train, y_train, X_test, y_test, metadata, df_clean = prepare_modeling_dataset(df, split_date=split_date)
    print(f"-> Chronological Split Date: {split_date}")
    print(f"-> Training Matrix: {X_train.shape[0]:,} rows x {X_train.shape[1]} features")
    print(f"-> Testing Matrix:  {X_test.shape[0]:,} rows x {X_test.shape[1]} features")
    print(f"-> Features engineered in {time.time() - t_feat:.2f}s.")
    
    # -------------------------------------------------------------
    # Step 4: Model Training & Evaluation
    # -------------------------------------------------------------
    print("\n[Step 4/5] Training Forecasting Models & Evaluating Performance...")
    t_train = time.time()
    results, champion = train_and_evaluate_all_models(
        X_train, y_train, X_test, y_test, metadata, output_dir="models"
    )
    print(f"-> All models trained and evaluated in {time.time() - t_train:.2f}s.")
    
    # -------------------------------------------------------------
    # Step 5: Summary & Champion Model Selection
    # -------------------------------------------------------------
    print("\n[Step 5/5] Final Model Performance Benchmark:")
    print("-" * 70)
    print(f"{'Model':<25} | {'MAE':<8} | {'RMSE':<8} | {'R2 Score':<10} | {'WAPE (%)':<8}")
    print("-" * 70)
    for model_name, metrics in results.items():
        print(f"{model_name:<25} | {metrics['mae']:<8.3f} | {metrics['rmse']:<8.3f} | {metrics['r2']:<10.4f} | {metrics['wape_pct']:<8.2f}%")
    print("-" * 70)
    print(f"\n>>> CHAMPION MODEL SELECTED: {champion} <<<")
    print("Artifacts generated and saved:")
    print("  - models/best_model.joblib (Champion Model)")
    print("  - models/linear_regression.joblib")
    print("  - models/random_forest.joblib")
    print("  - models/xgboost.joblib")
    print("  - models/model_metrics.json")
    print("  - models/feature_metadata.json")
    print("  - models/test_predictions_sample.csv")
    print("  - models/eda_cache.joblib")
    print("=" * 70)
    print("Training pipeline finished successfully! You can now launch the Streamlit app.")


if __name__ == "__main__":
    run_pipeline()
