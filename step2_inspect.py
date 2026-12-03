import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load and sort chronologically
df = pd.read_csv('Toronto Island Ferry Tickets.csv')
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').drop_duplicates('Timestamp')

# 2. Reindex to a strict 15-minute grid (handling missing intervals)
full_idx = pd.date_range(start=df['Timestamp'].min(), end=df['Timestamp'].max(), freq='15min')
df_clean = df.set_index('Timestamp')[['Sales Count', 'Redemption Count']].reindex(full_idx, fill_value=0)
df_clean.index.name = 'Timestamp'

# Save cleaned dataset for Phase 3 & 4
df_clean.to_csv('cleaned_ferry_data.csv')
print(f"Cleaned dataset saved! Total 15-min intervals: {len(df_clean)}")

# 3. Extract time features for EDA
eda_df = df_clean.copy()
eda_df['Hour'] = eda_df.index.hour
eda_df['DayOfWeek'] = eda_df.index.day_name()
eda_df['Month'] = eda_df.index.month

# 4. Plot Hourly & Monthly Patterns
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Average demand by Hour of Day
hourly = eda_df.groupby('Hour')[['Sales Count', 'Redemption Count']].mean()
hourly.plot(ax=axes[0], marker='o')
axes[0].set_title('Average 15-Min Ticket Demand by Hour of Day')
axes[0].set_xlabel('Hour of Day (0-23)')
axes[0].set_ylabel('Average Tickets per 15 Mins')
axes[0].grid(True, alpha=0.3)

# Average demand by Month
monthly = eda_df.groupby('Month')[['Sales Count', 'Redemption Count']].mean()
monthly.plot(kind='bar', ax=axes[1])
axes[1].set_title('Average 15-Min Ticket Demand by Month')
axes[1].set_xlabel('Month (1=Jan, 12=Dec)')
axes[1].set_ylabel('Average Tickets per 15 Mins')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('eda_patterns.png')
plt.show()