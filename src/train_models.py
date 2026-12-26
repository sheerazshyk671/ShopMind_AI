"""
Machine Learning Training, Baseline Construction, TimeSeriesSplit CV Tuning,
Overfitting Audit, and Cross-Family Comparison Pipeline for ShopMind AI.
Strictly aligned with Sukkur IBA Machine Learning (BS-V) Course Outline Weeks.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_preprocessing import (
    load_and_preprocess_data,
    perform_leakage_audit,
    chronological_train_test_split,
    compute_train_feature_defaults,
    MODEL_CAT_COLS,
    MODEL_NUM_COLS,
)

RANDOM_STATE = 42


def compute_mape(y_true, y_pred):
    """Computes Mean Absolute Percentage Error (handling zeros)."""
    mask = y_true != 0
    if np.sum(mask) == 0:
        return 0.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


class TrivialMeanBaseline:
    """
    Mandatory Trivial Baseline required by Sukkur IBA Guidelines.
    Predicts category-specific historical mean demand.
    """
    def __init__(self):
        self.category_means = {}
        self.global_mean = 0.0

    def fit(self, X, y):
        df_temp = X.copy()
        df_temp['target'] = y
        self.global_mean = float(y.mean())
        self.category_means = df_temp.groupby('Product_Category')['target'].mean().to_dict()
        return self

    def predict(self, X):
        return np.array([self.category_means.get(cat, self.global_mean) for cat in X['Product_Category']])


def build_preprocessor(categorical_cols, numerical_cols):
    """
    Constructs ColumnTransformer: StandardScaler for numerical features,
    OneHotEncoder for categoricals. Fitted ONLY inside training folds.
    """
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ]
    )


def train_and_evaluate_models():
    print("=" * 78)
    print("1. LOADING DATA, CLEANING & EXECUTING LEAKAGE AUDIT")
    print("=" * 78)

    df = load_and_preprocess_data('ecommerce_store_subset.csv', train_split_ratio=0.8)
    leakage_info, predictor_cols, target_col = perform_leakage_audit(df)

    print(f"Total Rows: {len(df)}")
    print("\n[LEAKAGE AUDIT VERIFICATION]")
    for feat, reason in leakage_info.items():
        print(f"  - Dropped '{feat}': {reason}")

    print("\n[NOISE-PRUNED PREDICTOR FEATURES SELECTED]")
    print(" ", predictor_cols)
    print(f"Target Feature: '{target_col}' (Product Demand / Units Sold)")

    # Chronological Split (80% Train, 20% Hold-out Test)
    train_df, test_df = chronological_train_test_split(df, split_ratio=0.8)

    train_start = train_df['Order_Date'].min().strftime('%Y-%m-%d')
    train_end = train_df['Order_Date'].max().strftime('%Y-%m-%d')
    test_start = test_df['Order_Date'].min().strftime('%Y-%m-%d')
    test_end = test_df['Order_Date'].max().strftime('%Y-%m-%d')

    print("\n[CHRONOLOGICAL SPLIT VERIFICATION]")
    print(f"  Training Set: {len(train_df)} rows ({train_start} to {train_end})")
    print(f"  Test Set:     {len(test_df)} rows ({test_start} to {test_end})")

    X_train = train_df[predictor_cols]
    y_train = train_df[target_col]
    X_test = test_df[predictor_cols]
    y_test = test_df[target_col]

    # Save training-only feature defaults for optimizer inference
    feature_defaults = compute_train_feature_defaults(train_df)
    os.makedirs('models', exist_ok=True)
    with open('models/feature_defaults.json', 'w') as f:
        json.dump(feature_defaults, f, indent=2)
    print("Saved training-only inference defaults to 'models/feature_defaults.json'")

    # -------------------------------------------------------------------------
    # Baseline Model
    # -------------------------------------------------------------------------
    baseline = TrivialMeanBaseline()
    baseline.fit(X_train, y_train)
    y_pred_base_tr = baseline.predict(X_train)
    y_pred_base = baseline.predict(X_test)

    results = [{
        'Course Outline Week': 'Course Baseline',
        'Model Family': 'Trivial Baseline',
        'Model Name': 'Category Historical Mean',
        'MAE': mean_absolute_error(y_test, y_pred_base),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_base)),
        'R² Score': r2_score(y_test, y_pred_base),
        'MAPE (%)': compute_mape(y_test.values, y_pred_base),
        'Train R²': r2_score(y_train, y_pred_base_tr),
        'Overfit Gap (R²)': r2_score(y_train, y_pred_base_tr) - r2_score(y_test, y_pred_base),
        'CV RMSE (5-Fold TS)': np.nan,
    }]

    # -------------------------------------------------------------------------
    # TimeSeriesSplit CV on TRAINING SET ONLY (zero test-set peeking!)
    # -------------------------------------------------------------------------
    tscv = TimeSeriesSplit(n_splits=5)

    model_specs = {
        'Ridge Regression (L2)': (
            'Week 5',
            'Linear / Regularized',
            Ridge(random_state=RANDOM_STATE),
            {'regressor__alpha': [50.0, 200.0, 500.0, 1000.0]},
        ),
        'Decision Tree Regressor (CART)': (
            'Weeks 2–3',
            'Non-Linear Trees',
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {'regressor__max_depth': [3, 4], 'regressor__min_samples_leaf': [40, 80]},
        ),
        'KNN Regressor (Tuned)': (
            'Week 10',
            'Instance-based / Distance',
            KNeighborsRegressor(),
            {'regressor__n_neighbors': [15, 31, 51]},
        ),
        'Random Forest Regressor': (
            'Week 13',
            'Ensemble (Bagging)',
            RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
            {'regressor__max_depth': [3, 4, 5], 'regressor__min_samples_leaf': [30, 50]},
        ),
        'XGBoost Regressor': (
            'Week 13',
            'Ensemble (Boosting)',
            XGBRegressor(n_estimators=120, random_state=RANDOM_STATE, n_jobs=-1),
            {
                'regressor__max_depth': [2, 3],
                'regressor__learning_rate': [0.02, 0.03],
                'regressor__reg_lambda': [5.0, 10.0],
                'regressor__min_child_weight': [30, 50],
            },
        ),
    }

    trained_pipelines = {}
    test_predictions = {'Actual': y_test.values, 'Baseline': y_pred_base}

    print("\n" + "=" * 78)
    print("2. TUNING & TRAINING MODELS WITH 5-FOLD TIMESERIESSPLIT CV (TRAIN ONLY)")
    print("=" * 78)

    for name, (week, family, estimator, param_grid) in model_specs.items():
        pipe = Pipeline([
            ('preprocessor', build_preprocessor(MODEL_CAT_COLS, MODEL_NUM_COLS)),
            ('regressor', estimator),
        ])

        search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=tscv,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        cv_rmse = -float(search.best_score_)

        y_pred_tr = np.clip(best_pipe.predict(X_train), a_min=0, a_max=None)
        y_pred = np.clip(best_pipe.predict(X_test), a_min=0, a_max=None)

        train_r2 = r2_score(y_train, y_pred_tr)
        test_r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mape = compute_mape(y_test.values, y_pred)
        gap = train_r2 - test_r2

        print(f"  {name} [{week}] -> best={search.best_params_} | CV RMSE={cv_rmse:.4f} | Train R²={train_r2:+.4f} | Test R²={test_r2:+.4f} | Gap={gap:+.4f}")

        trained_pipelines[name] = best_pipe
        test_predictions[name] = y_pred

        results.append({
            'Course Outline Week': week,
            'Model Family': family,
            'Model Name': name,
            'MAE': mae,
            'RMSE': rmse,
            'R² Score': test_r2,
            'MAPE (%)': mape,
            'Train R²': train_r2,
            'Overfit Gap (R²)': gap,
            'CV RMSE (5-Fold TS)': cv_rmse,
        })

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 78)
    print("3. MODEL EVALUATION & OVERFITTING AUDIT TABLE")
    print("=" * 78)
    print(results_df.to_string(index=False))

    os.makedirs('reports', exist_ok=True)
    results_df.to_csv('reports/model_comparison_results.csv', index=False)

    # Select winning model strictly by lowest 5-Fold TimeSeriesSplit CV RMSE (no test peeking!)
    ml_only = results_df[results_df['Model Family'] != 'Trivial Baseline']
    best_model_name = ml_only.sort_values(by=['CV RMSE (5-Fold TS)', 'Overfit Gap (R²)'], ascending=[True, True]).iloc[0]['Model Name']
    best_pipe = trained_pipelines[best_model_name]

    print(f"\n[WINNING MODEL (Selected via CV RMSE, Zero Test Leakage)]: {best_model_name}")
    joblib.dump(best_pipe, 'models/best_sales_model.joblib')
    print("Saved winning model artifact to 'models/best_sales_model.joblib'")

    # -------------------------------------------------------------------------
    # Error Analysis (Sukkur IBA Guideline Section 6)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("4. ERROR ANALYSIS: EXTREME RESIDUAL OUTLIERS (Guideline Section 6)")
    print("=" * 78)
    best_pred = test_predictions[best_model_name]
    residuals = np.abs(y_test.values - best_pred)

    error_analysis_df = test_df.copy()
    error_analysis_df['Predicted_Quantity'] = np.round(best_pred, 2)
    error_analysis_df['Absolute_Residual'] = np.round(residuals, 2)

    worst_cases = error_analysis_df.sort_values(by='Absolute_Residual', ascending=False).head(8)
    worst_summary = worst_cases[[
        'Order_Date', 'Product_Category', 'Product', 'Quantity',
        'Predicted_Quantity', 'Absolute_Residual', 'Discount'
    ]]
    print(worst_summary.to_string(index=False))
    worst_summary.to_csv('reports/error_analysis_cases.csv', index=False)

    return results_df, worst_summary


if __name__ == '__main__':
    train_and_evaluate_models()
