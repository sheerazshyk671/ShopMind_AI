"""
Data Preprocessing, Cleaning, Leakage Audit and Chronological Splitting Module
for ShopMind AI.
Includes causal rolling lag features, cyclical seasonality, and train-only
cold-start imputation (zero future leakage).
"""

import pandas as pd
import numpy as np

# Exchange rate / PKR scaling factor: 1 USD ≈ 280 PKR
PKR_SCALE = 280.0

CATEGORICAL_CLEAN_COLS = [
    'Device_Type',
    'Customer_Login_type',
    'Product_Category',
    'Product',
    'Order_Priority',
    'Payment_method',
]

# Core low-noise, leakage-free predictors validated via 5-Fold TimeSeriesSplit CV
MODEL_CAT_COLS = [
    'Product_Category',
    'Device_Type',
    'Order_Priority',
    'Payment_method',
]

MODEL_NUM_COLS = [
    'Month_Sin',
    'Month_Cos',
    'Discount',
    'Lag_Product_Demand',
    'Lag_Category_Demand',
    'Product_Price_Tier',
]


def load_and_preprocess_data(filepath='ecommerce_store_subset.csv', train_split_ratio=0.8):
    """
    Loads raw dataset, cleans strings, scales monetary fields to PKR, extracts
    cyclical temporal features, and engineers strictly causal rolling demand lags.
    Initial cold-start NaNs are filled using ONLY training-set statistics.
    """
    df = pd.read_csv(filepath)

    # Ensure correct datetime parsing
    df['Order_Date'] = pd.to_datetime(df['Order_Date'])
    df['Time'] = df['Time'].fillna('12:00:00')

    # Sort strictly chronologically by Date and Time
    df = df.sort_values(by=['Order_Date', 'Time']).reset_index(drop=True)

    # Scale monetary variables to realistic PKR values
    df['Sales_PKR'] = df['Sales'] * PKR_SCALE
    df['Profit_PKR'] = df['Profit'] * PKR_SCALE

    # Extract temporal features (no future leakage)
    df['Year'] = df['Order_Date'].dt.year
    df['Month'] = df['Order_Date'].dt.month
    df['Day'] = df['Order_Date'].dt.day
    df['DayOfWeek'] = df['Order_Date'].dt.day_of_week
    df['Quarter'] = df['Order_Date'].dt.quarter
    df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)

    # Smooth cyclical encoding for calendar seasonality (Dec wraps smoothly to Jan)
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12.0)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12.0)

    # Categorical handling: fill missing & strip trailing/leading whitespace (e.g. 'New ')
    defaults = {
        'Device_Type': 'Web',
        'Customer_Login_type': 'Member',
        'Product_Category': 'Fashion',
        'Product': 'General Product',
        'Order_Priority': 'Medium',
        'Payment_method': 'credit_card',
    }
    for col, fill_val in defaults.items():
        df[col] = df[col].fillna(fill_val).astype(str).str.strip()

    df['Discount'] = pd.to_numeric(df['Discount'], errors='coerce').fillna(0.0)

    # Compute cold-start fallback statistics from TRAINING slice ONLY (no test leakage)
    split_idx = int(len(df) * train_split_ratio)
    train_slice = df.iloc[:split_idx]
    train_global_mean_qty = float(train_slice['Quantity'].mean())
    train_global_median_price = float(train_slice['Sales_PKR'].median())

    # -------------------------------------------------------------------------
    # Scientific Feature Engineering: Strictly Causal Historical Rolling Lags
    # -------------------------------------------------------------------------
    # Shifted expanding average demand per product (past orders only)
    df['Lag_Product_Demand'] = df.groupby('Product')['Quantity'].transform(
        lambda s: s.shift(1).expanding().mean()
    ).fillna(train_global_mean_qty)

    # Shifted expanding average demand per category (past orders only)
    df['Lag_Category_Demand'] = df.groupby('Product_Category')['Quantity'].transform(
        lambda s: s.shift(1).expanding().mean()
    ).fillna(train_global_mean_qty)

    # Historical product typical price tier (past orders median, shifted)
    df['Product_Price_Tier'] = df.groupby('Product')['Sales_PKR'].transform(
        lambda s: s.shift(1).expanding().median()
    ).fillna(train_global_median_price)

    return df


def compute_train_feature_defaults(train_df):
    """
    Computes historical reference statistics strictly from the training fold
    for clean, data-driven inference in src/optimizer.py.
    """
    return {
        'global_mean_demand': float(train_df['Quantity'].mean()),
        'mean_discount': float(train_df['Discount'].mean()),
        'global_median_price_pkr': float(train_df['Sales_PKR'].median()),
        'category_mean_demand': {
            k: round(float(v), 4)
            for k, v in train_df.groupby('Product_Category')['Quantity'].mean().items()
        },
        'product_mean_demand': {
            k: round(float(v), 4)
            for k, v in train_df.groupby('Product')['Quantity'].mean().items()
        },
        'product_median_price_pkr': {
            k: round(float(v), 2)
            for k, v in train_df.groupby('Product')['Sales_PKR'].median().items()
        },
    }


def perform_leakage_audit(df):
    """
    Explicit Leakage Audit required by Sukkur IBA Guidelines.
    Identifies features that CANNOT be known prior to or during order placement.
    """
    leakage_features = {
        'Profit': 'Post-transaction accounting metric; directly defines Sales algebraically if retained.',
        'Profit_PKR': 'Scaled version of post-transaction profit.',
        'Sales': 'Direct monetary total of the current transaction line item.',
        'Sales_PKR': 'Scaled version of direct transaction sales.',
        'Aging': 'Delivery duration in days; only known after product delivery completes.',
        'Shipping_Cost': 'Carrier shipping cost finalized post-fulfillment.'
    }

    # Pruned, leakage-free predictors validated with TimeSeriesSplit CV to prevent overfitting
    predictor_columns = MODEL_CAT_COLS + MODEL_NUM_COLS
    target_column = 'Quantity'

    return leakage_features, predictor_columns, target_column


def chronological_train_test_split(df, split_ratio=0.8):
    """
    Splits dataset chronologically: first 80% dates for Training, last 20% for Testing.
    Zero random shuffle to satisfy course time-series validation rules.
    """
    df_sorted = df.sort_values(by=['Order_Date', 'Time']).reset_index(drop=True)
    split_idx = int(len(df_sorted) * split_ratio)

    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()

    return train_df, test_df
