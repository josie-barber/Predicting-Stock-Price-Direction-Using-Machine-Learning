import pandas as pd

# Load the full S&P 100 dataset
df = pd.read_csv('sp100_historical_data.csv')

# 1) Force Date to timezone-aware UTC
df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)

# Drop any rows with invalid dates
df = df.dropna(subset=["Date"])

# 2) Define tech tickers (adjust if your dataset uses GOOG instead of GOOGL)
top_tech = ["AAPL", "MSFT", "AMZN", "GOOGL", "META"]

# 3) Filter to 2015 onwards using a UTC-aware cutoff
cutoff = pd.Timestamp("2015-01-01", tz="UTC")
df = df[df["Date"] >= cutoff]

# 4) Filter to selected tech stocks
df = df[df["ticker"].isin(top_tech)]

# 5) Keep only needed columns
df = df[["Date", "name", "Close", "ticker"]]

# 6) Ensure only 1 data point per (Date, ticker)
df = df.drop_duplicates(subset=["Date", "ticker"])

# 7) Sort (optional, but nice)
df = df.sort_values(["Date", "ticker"])

# 8) Save new CSV
df.to_csv("top_tech_2015_onwards_clean.csv", index=False)

print("Saved as top_tech_2015_onwards_clean.csv")
