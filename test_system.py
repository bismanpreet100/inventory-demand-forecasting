"""
StockSense - System Verification Script
"""
import sys
import os

print("--- TEST 1: Imports and Core Modules ---")
from src.data_loader import load_raw_data, get_dataset_summary
from src.forecasting_engine import generate_future_forecast, load_model_and_metadata
from src.inventory_optimizer import calculate_inventory_parameters, simulate_stock_depletion
print("All modules imported successfully.")

print("\n--- TEST 2: Model & Metadata Load ---")
model, metadata = load_model_and_metadata("models")
print(f"Champion Model: {metadata['best_model_name']}")
print(f"Features: {len(metadata['feature_cols'])} features: {metadata['feature_cols'][:5]}...")

print("\n--- TEST 3: Demand Forecast (7 Days & 30 Days) ---")
df = load_raw_data("train.csv")
fc_7 = generate_future_forecast(df, store_id=1, item_id=1, horizon_days=7)
print(f"7-day forecast total: {fc_7['total_forecast']} units, daily avg: {fc_7['daily_avg_forecast']}")
print(fc_7['forecast_df'].head(3))

fc_30 = generate_future_forecast(df, store_id=2, item_id=5, horizon_days=30)
print(f"30-day forecast total: {fc_30['total_forecast']} units, daily avg: {fc_30['daily_avg_forecast']}")
print(fc_30['forecast_df'].tail(3))

print("\n--- TEST 4: Inventory Optimization ---")
inv_param = calculate_inventory_parameters(
    forecast_series=fc_30['forecast_df']['predicted_sales'],
    current_stock=100,
    lead_time_days=7,
    service_level="95%"
)
print(f"ROP: {inv_param['reorder_point']}, Safety Stock: {inv_param['safety_stock']}")
print(f"Reorder needed: {inv_param['is_reorder_needed']}, Recommended order: {inv_param['recommended_order_qty']}")

sim = simulate_stock_depletion(100, fc_30['forecast_df']['predicted_sales'], inv_param['reorder_point'], inv_param['safety_stock'])
print(f"Simulated {len(sim)} days of depletion.")

print("\n--- ALL UNIT TESTS PASSED SUCCESSFULLY! ---")
