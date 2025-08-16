# ===========================
# STOCK MARKET ANALYSIS & PREDICTION (Colab)
# ===========================

# Step 1: Install required packages (run in Colab)
!pip install prophet matplotlib seaborn pandas --quiet

# ---------------------------
# Step 2: Import libraries
# ---------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from google.colab import files
import io

# ---------------------------
# Step 3: Upload & Load Dataset
# ---------------------------
print("Please upload your CSV file:")
uploaded = files.upload()
file_name = list(uploaded.keys())[0]

df = pd.read_csv(io.BytesIO(uploaded[file_name]))

# Quick overview
print("\nFirst 5 rows:")
print(df.head())
print("\nData Info:")
print(df.info())

# ---------------------------
# Step 4: Prepare Date & Close columns
# ---------------------------
if 'Date' not in df.columns or 'Close' not in df.columns:
    raise ValueError("CSV must contain 'Date' and 'Close' columns!")

# Convert 'Date' to datetime, coerce invalid to NaT
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Drop rows with invalid dates
df = df.dropna(subset=['Date'])

# Sort by Date
df = df.sort_values('Date').reset_index(drop=True)

# ---------------------------
# Step 5: Add Moving Averages
# ---------------------------
df['MA50'] = df['Close'].rolling(50).mean()
df['MA200'] = df['Close'].rolling(200).mean()

# Generate Buy/Sell signals based on MA crossover
df['Signal'] = 0
df.loc[df['MA50'] > df['MA200'], 'Signal'] = 1   # Buy
df.loc[df['MA50'] < df['MA200'], 'Signal'] = -1  # Sell

# ---------------------------
# Step 6: Visualize Stock Trends with Signals
# ---------------------------
plt.figure(figsize=(14,6))
plt.plot(df['Date'], df['Close'], label='Close Price', color='blue')
plt.plot(df['Date'], df['MA50'], label='50-day MA', color='orange')
plt.plot(df['Date'], df['MA200'], label='200-day MA', color='green')
plt.scatter(df[df['Signal']==1]['Date'], df[df['Signal']==1]['Close'], label='Buy Signal', marker='^', color='green', s=100)
plt.scatter(df[df['Signal']==-1]['Date'], df[df['Signal']==-1]['Close'], label='Sell Signal', marker='v', color='red', s=100)
plt.title('Stock Price with Moving Averages & Buy/Sell Signals')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()

# ---------------------------
# Step 7: Forecast with Prophet
# ---------------------------
df_prophet = df[['Date','Close']].rename(columns={'Date':'ds','Close':'y'})
model = Prophet(daily_seasonality=True)
model.fit(df_prophet)

future = model.make_future_dataframe(periods=365)
forecast = model.predict(future)

# Plot forecast
fig1 = model.plot(forecast)
plt.title('Stock Price Forecast')
plt.show()

# Plot forecast components
fig2 = model.plot_components(forecast)
plt.show()

# ---------------------------
# Step 8: Additional Analysis
# ---------------------------

# Daily Returns
df['Daily Return'] = df['Close'].pct_change()
plt.figure(figsize=(14,5))
plt.plot(df['Date'], df['Daily Return'], color='purple')
plt.title('Daily Returns')
plt.xlabel('Date')
plt.ylabel('Daily Return')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

print("✅ Analysis Complete! All plots and forecast are ready.")
