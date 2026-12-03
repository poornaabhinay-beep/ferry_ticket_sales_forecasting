import pandas as pd

# 1. Load the dataset
df = pd.read_csv('Toronto Island Ferry Tickets.csv')

# 2. Check basic structure and data types
print("--- First 5 Rows ---")
print(df.head())

print("\n--- Column Info & Missing Values ---")
print(df.info())
print("\nMissing values per column:\n", df.isnull().sum())

# 3. Convert Timestamp to datetime and sort chronologically
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)

print("\n--- Date Range ---")
print(f"Start Date: {df['Timestamp'].min()}")
print(f"End Date:   {df['Timestamp'].max()}")
print(f"Total Rows: {len(df)}")