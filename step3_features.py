import pandas as pd

# 1. Load the cleaned dataset from Phase 2
df = pd.read_csv('cleaned_ferry_data.csv', index_col='Timestamp', parse_dates=True)

# 2. Temporal encodings
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek
df['month'] = df.index.month
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

# 3. Lag features & Rolling statistics for both Sales and Redemptions
for col, prefix in [('Sales Count', 'sales'), ('Redemption Count', 'redemp')]:
    # Lags: 15m (1), 30m (2), 1h (4), 2h (8)
    for lag in [1, 2, 4, 8]:
        df[f'{prefix}_lag_{lag}'] = df[col].shift(lag)
    
    # Rolling stats over past 1 hour (window=4) and 2 hours (window=8)
    for window in [4, 8]:
        df[f'{prefix}_roll_mean_{window}'] = df[col].rolling(window=window).mean()
        df[f'{prefix}_roll_std_{window}'] = df[col].rolling(window=window).std()
        df[f'{prefix}_roll_max_{window}'] = df[col].rolling(window=window).max()

# 4. Future Targets (Horizons: 15m=1, 30m=2, 1h=4, 2h=8)
for h_name, steps in [('15m', 1), ('30m', 2), ('1h', 4), ('2h', 8)]:
    df[f'target_sales_{h_name}'] = df['Sales Count'].shift(-steps)
    df[f'target_redemp_{h_name}'] = df['Redemption Count'].shift(-steps)

# 5. Drop rows with NaN created by shifting/rolling at the start & end
df_features = df.dropna()

df_features.to_csv('ferry_features.csv')
print(f"Feature engineering complete! Shape: {df_features.shape}")
print("Sample feature columns:", list(df_features.columns[:12]))