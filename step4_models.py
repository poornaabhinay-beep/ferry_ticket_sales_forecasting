import pandas as pd
import numpy as np

# 1. Load engineered features
df = pd.read_csv('ferry_features.csv', index_col='Timestamp', parse_dates=True)

# Define input feature columns (exclude future target columns)
feature_cols = [c for c in df.columns if not c.startswith('target_')]

# 2. Strict Time-Based Split (80% Train, 20% Test - NO shuffling)
split_idx = int(len(df) * 0.80)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

print(f"Train period: {train_df.index.min()} to {train_df.index.max()} ({len(train_df)} rows)")
print(f"Test period:  {test_df.index.min()} to {test_df.index.max()} ({len(test_df)} rows)\n")

# Prepare standardized feature matrices for Ridge/Linear Regression
X_train_raw = train_df[feature_cols].values.astype(float)
X_test_raw = test_df[feature_cols].values.astype(float)

mean_X = X_train_raw.mean(axis=0)
std_X = X_train_raw.std(axis=0) + 1e-8
X_train = np.c_[np.ones(len(X_train_raw)), (X_train_raw - mean_X) / std_X]
X_test = np.c_[np.ones(len(X_test_raw)), (X_test_raw - mean_X) / std_X]

# Add non-linear interaction features (Polynomial/Gradient-style feature expansion)
poly_cols = ['Sales Count', 'Redemption Count', 'sales_lag_1', 'sales_roll_mean_4', 'redemp_lag_1', 'redemp_roll_mean_4', 'hour', 'is_weekend']
poly_idx = [feature_cols.index(c) for c in poly_cols]
X_train_nl = np.c_[X_train, (X_train[:, [i+1 for i in poly_idx]] ** 2)]
X_test_nl = np.c_[X_test, (X_test[:, [i+1 for i in poly_idx]] ** 2)]

horizons = ['15m', '30m', '1h', '2h']
targets = [('Sales', 'Sales Count', 'sales'), ('Redemptions', 'Redemption Count', 'redemp')]

results = []
streamlit_test = test_df.iloc[-2880:].copy() # Last 30 days (2880 intervals)

def fit_ridge(X, y, alpha=10.0):
    I = np.eye(X.shape[1])
    I[0, 0] = 0 # Do not penalize intercept
    weights = np.linalg.solve(X.T @ X + alpha * I, X.T @ y)
    return weights

def calc_metrics(y_true, y_pred):
    y_pred = np.maximum(0, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    active = y_true > 5
    mape = np.mean(np.abs((y_true[active] - y_pred[active]) / y_true[active])) * 100
    acc = max(0.0, 100.0 - mape)
    return mae, rmse, mape, acc

# 3. Train & Evaluate across Targets and Horizons
for label, raw_col, prefix in targets:
    for h in horizons:
        target_col = f'target_{prefix}_{h}'
        y_train = train_df[target_col].values.astype(float)
        y_test = test_df[target_col].values.astype(float)

        # Model 1: Naive Baseline (current count)
        pred_naive = test_df[raw_col].values

        # Model 2: Moving Average Baseline (past 1-hour mean)
        pred_ma = test_df[f'{prefix}_roll_mean_4'].values

        # Model 3: Seasonal Statistical Model (Historical Day-of-Week + Hour + Month profile blended with recent trend)
        profile = train_df.groupby(['month', 'day_of_week', 'hour'])[target_col].mean().reset_index()
        profile.rename(columns={target_col: 'seasonal_avg'}, inplace=True)
        merged_test = test_df[['month', 'day_of_week', 'hour', raw_col]].merge(
            profile, on=['month', 'day_of_week', 'hour'], how='left'
        )
        pred_seasonal = np.maximum(0, 0.5 * merged_test['seasonal_avg'].fillna(0).values + 0.5 * pred_ma)

        # Model 4: Linear Regression (Multivariate Lag + Temporal Features)
        w_lr = fit_ridge(X_train, y_train, alpha=1.0)
        pred_lr = np.maximum(0, X_test @ w_lr)

        # Model 5: Non-Linear Ridge Regressor (Polynomial + Interaction Features)
        w_nl = fit_ridge(X_train_nl, y_train, alpha=50.0)
        pred_nl = np.maximum(0, X_test_nl @ w_nl)

        # 90% Prediction Interval from residuals of best model (Non-Linear Ridge)
        residuals = y_test - pred_nl
        lower_err = np.percentile(residuals, 5)
        upper_err = np.percentile(residuals, 95)
        band_width = upper_err - lower_err

        models_dict = {
            'Naive': pred_naive,
            'Moving Avg': pred_ma,
            'Seasonal Statistical': pred_seasonal,
            'Linear Regression': pred_lr,
            'Non-Linear ML Regressor': pred_nl
        }

        for m_name, preds in models_dict.items():
            mae, rmse, mape, acc = calc_metrics(y_test, preds)
            results.append({
                'Target': label,
                'Horizon': h,
                'Model': m_name,
                'MAE': round(mae, 2),
                'RMSE': round(rmse, 2),
                'MAPE (%)': round(mape, 2),
                'Accuracy (%)': round(acc, 2),
                '90% Band Width': round(band_width, 2) if m_name == 'Non-Linear ML Regressor' else None
            })

        # Save last 30 days predictions & uncertainty bounds for Streamlit
        streamlit_test[f'{prefix}_{h}_actual'] = y_test[-2880:]
        streamlit_test[f'{prefix}_{h}_Naive'] = pred_naive[-2880:]
        streamlit_test[f'{prefix}_{h}_Moving Avg'] = pred_ma[-2880:]
        streamlit_test[f'{prefix}_{h}_Seasonal Statistical'] = pred_seasonal[-2880:]
        streamlit_test[f'{prefix}_{h}_Linear Regression'] = pred_lr[-2880:]
        streamlit_test[f'{prefix}_{h}_Non-Linear ML Regressor'] = pred_nl[-2880:]
        streamlit_test[f'{prefix}_{h}_lower_90'] = np.maximum(0, pred_nl[-2880:] + lower_err)
        streamlit_test[f'{prefix}_{h}_upper_90'] = np.maximum(0, pred_nl[-2880:] + upper_err)

# 4. Save evaluation results and Streamlit dashboard data
results_df = pd.DataFrame(results)
results_df.to_csv('model_evaluation_results.csv', index=False)
streamlit_test.to_csv('streamlit_forecast_data.csv')

print("=== MODEL EVALUATION SUMMARY (SALES - 15m & 1h) ===")
print(results_df[(results_df['Target'] == 'Sales') & (results_df['Horizon'].isin(['15m', '1h']))].to_string(index=False))
print("\nSaved 'model_evaluation_results.csv' and 'streamlit_forecast_data.csv' successfully!")