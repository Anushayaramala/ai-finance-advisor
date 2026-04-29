"""
data_collector.py
-----------------
Fetches and prepares stock/crypto market data.

HOW IT WORKS:
1. Try to fetch real data from Yahoo Finance via yfinance
2. If that fails (network block, bad ticker, etc.) → fall back to
   realistic synthetic data so the rest of the app always works
3. Clean and enrich the data with technical indicators
4. Save a copy to data/ folder as a CSV cache
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# --- Try importing yfinance, mark as available or not ---
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False


# ─────────────────────────────────────────────
# SECTION 1: FETCH REAL DATA (from Yahoo Finance)
# ─────────────────────────────────────────────

def fetch_real_data(ticker: str, period: str = "1y") -> pd.DataFrame | None:
    """
    Ask Yahoo Finance for historical OHLCV data.

    Parameters:
        ticker : stock symbol, e.g. "AAPL", "TSLA", "BTC-USD"
        period : how far back — "1mo", "3mo", "6mo", "1y", "2y"

    Returns:
        A pandas DataFrame, or None if the fetch fails.
    """
    if not YFINANCE_AVAILABLE:
        return None

    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)

        if df.empty:
            return None

        # yfinance column names → our standard names (lowercase)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)  # strip timezone
        df.index.name = "Date"
        return df

    except Exception as e:
        print(f"[data_collector] Live fetch failed: {e}")
        return None


# ─────────────────────────────────────────────
# SECTION 2: SYNTHETIC DATA GENERATOR
# ─────────────────────────────────────────────

# Realistic base prices for well-known tickers
SEED_PRICES = {
    "AAPL":    182.0,
    "TSLA":    245.0,
    "GOOGL":   175.0,
    "MSFT":    415.0,
    "AMZN":    185.0,
    "NVDA":    875.0,
    "META":    505.0,
    "BTC-USD": 65000.0,
    "ETH-USD": 3500.0,
    "SPY":     520.0,
}

def generate_synthetic_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Generate realistic-looking OHLCV data using Geometric Brownian Motion.

    WHY GBM? It's the same mathematical model used in the Black-Scholes
    options pricing formula — the actual model Wall Street uses to price
    derivatives. Stock prices follow a "random walk with drift", and GBM
    captures that perfectly.

    Parameters:
        ticker : used to seed a realistic starting price
        period : "1mo"=30 days, "3mo"=90, "6mo"=180, "1y"=252 trading days

    Returns:
        A pandas DataFrame with Date index and OHLCV columns.
    """

    # Map period string → approximate number of trading days
    period_map = {
        "1mo":  21,
        "3mo":  63,
        "6mo": 126,
        "1y":  252,
        "2y":  504,
    }
    n_days = period_map.get(period, 252)

    # Starting price — use seed if known, else $100
    start_price = SEED_PRICES.get(ticker.upper(), 100.0)

    # GBM parameters
    # drift (mu): average daily return ~0.05% upward trend
    # volatility (sigma): ~1.5% daily std dev — realistic for stocks
    mu    = 0.0005
    sigma = 0.015

    # Use ticker string as a random seed → same ticker always = same data
    seed = sum(ord(c) for c in ticker.upper())
    rng  = np.random.default_rng(seed)

    # Generate daily log returns using GBM formula
    # log return = (mu - sigma²/2)*dt + sigma*sqrt(dt)*Z
    # where Z ~ Normal(0,1) — the random "shock" each day
    dt      = 1.0  # one trading day
    shocks  = rng.normal(0, 1, n_days)
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks

    # Convert log returns to price series
    # price[t] = price[t-1] * exp(log_return[t])
    prices = start_price * np.exp(np.cumsum(log_returns))
    prices = np.insert(prices, 0, start_price)[:-1]  # include start

    # Build OHLC from close prices (realistic intraday ranges)
    # High is close + small random bump, Low is close - small random bump
    daily_range = prices * rng.uniform(0.005, 0.025, n_days)
    opens       = prices * (1 + rng.normal(0, 0.003, n_days))
    highs       = np.maximum(opens, prices) + daily_range * 0.6
    lows        = np.minimum(opens, prices) - daily_range * 0.4
    volumes     = rng.integers(10_000_000, 80_000_000, n_days).astype(float)

    # Build date index — only trading days (Mon-Fri)
    end_date   = datetime.today()
    all_days   = pd.date_range(end=end_date, periods=n_days * 2, freq="B")
    trade_days = all_days[-n_days:]  # "B" = business days only

    df = pd.DataFrame({
        "Open":   np.round(opens,  2),
        "High":   np.round(highs,  2),
        "Low":    np.round(lows,   2),
        "Close":  np.round(prices, 2),
        "Volume": volumes,
    }, index=trade_days)
    df.index.name = "Date"
    return df


# ─────────────────────────────────────────────
# SECTION 3: TECHNICAL INDICATORS
# ─────────────────────────────────────────────

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich raw OHLCV data with technical indicators used in trading.

    WHAT ARE TECHNICAL INDICATORS?
    Mathematical calculations based on price/volume history that traders
    use to spot patterns and make decisions. We add four key ones:

    1. SMA (Simple Moving Average)
       Average closing price over last N days.
       If price > SMA → uptrend. If price < SMA → downtrend.

    2. EMA (Exponential Moving Average)
       Like SMA but more weight on recent prices — reacts faster.
       Traders watch when short EMA crosses above long EMA ("golden cross" = bullish).

    3. RSI (Relative Strength Index) — 0 to 100
       Measures how overbought or oversold a stock is.
       RSI > 70 → overbought (might drop soon)
       RSI < 30 → oversold (might rise soon)

    4. MACD (Moving Average Convergence Divergence)
       Difference between 12-day EMA and 26-day EMA.
       When MACD crosses above signal line → buy signal.
    """

    df = df.copy()

    # --- Moving Averages ---
    df["SMA_20"]  = df["Close"].rolling(window=20).mean()
    df["SMA_50"]  = df["Close"].rolling(window=50).mean()
    df["EMA_12"]  = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"]  = df["Close"].ewm(span=26, adjust=False).mean()

    # --- MACD ---
    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

    # --- RSI ---
    delta     = df["Close"].diff()
    gain      = delta.clip(lower=0)
    loss      = (-delta).clip(lower=0)
    avg_gain  = gain.rolling(window=14).mean()
    avg_loss  = loss.rolling(window=14).mean()
    rs        = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # --- Bollinger Bands ---
    # Upper/lower bands = SMA ± 2 standard deviations
    # Price touching upper band = overbought, lower band = oversold
    rolling_std      = df["Close"].rolling(window=20).std()
    df["BB_Upper"]   = df["SMA_20"] + (2 * rolling_std)
    df["BB_Lower"]   = df["SMA_20"] - (2 * rolling_std)
    df["BB_Width"]   = df["BB_Upper"] - df["BB_Lower"]

    # --- Daily Return ---
    df["Daily_Return"] = df["Close"].pct_change() * 100  # as percentage

    # --- Volatility (20-day rolling std of returns) ---
    df["Volatility"] = df["Daily_Return"].rolling(window=20).std()

    return df


# ─────────────────────────────────────────────
# SECTION 4: MAIN PUBLIC FUNCTION
# ─────────────────────────────────────────────

def get_stock_data(ticker: str, period: str = "1y") -> dict:
    """
    Main entry point. Call this from anywhere to get complete stock data.

    Flow:
        1. Try real Yahoo Finance data
        2. Fall back to synthetic if unavailable
        3. Add all technical indicators
        4. Save to data/ folder as CSV
        5. Return a dict with everything the app needs

    Returns a dict with keys:
        - "df"         : full enriched DataFrame
        - "ticker"     : the ticker symbol
        - "source"     : "live" or "synthetic"
        - "latest"     : dict of today's key numbers
        - "summary"    : human-readable stats dict
    """

    # Step 1: Try live, fall back to synthetic
    df = fetch_real_data(ticker, period)
    source = "live"
    if df is None:
        print(f"[data_collector] Using synthetic data for {ticker}")
        df = generate_synthetic_data(ticker, period)
        source = "synthetic"

    # Step 2: Add technical indicators
    df = add_technical_indicators(df)

    # Step 3: Save to CSV
    os.makedirs("data", exist_ok=True)
    csv_path = f"data/{ticker.upper()}_{period}.csv"
    df.to_csv(csv_path)

    # Step 4: Build "latest" snapshot (most recent row, skip NaN)
    last = df.dropna().iloc[-1] if not df.dropna().empty else df.iloc[-1]
    latest = {
        "close":      round(float(last["Close"]),  2),
        "open":       round(float(last["Open"]),   2),
        "high":       round(float(last["High"]),   2),
        "low":        round(float(last["Low"]),    2),
        "volume":     int(last["Volume"]),
        "rsi":        round(float(last.get("RSI", 50)),    1),
        "macd":       round(float(last.get("MACD", 0)),    4),
        "sma_20":     round(float(last.get("SMA_20", last["Close"])), 2),
        "daily_ret":  round(float(last.get("Daily_Return", 0)), 2),
        "volatility": round(float(last.get("Volatility", 0)),   2),
    }

    # Step 5: Build summary stats
    clean = df["Close"].dropna()
    summary = {
        "ticker":      ticker.upper(),
        "source":      source,
        "period":      period,
        "days":        len(df),
        "start_price": round(float(clean.iloc[0]),  2),
        "end_price":   round(float(clean.iloc[-1]), 2),
        "min_price":   round(float(clean.min()),    2),
        "max_price":   round(float(clean.max()),    2),
        "total_return": round(
            ((clean.iloc[-1] - clean.iloc[0]) / clean.iloc[0]) * 100, 2
        ),
        "avg_volume":  int(df["Volume"].mean()),
    }

    return {
        "df":      df,
        "ticker":  ticker.upper(),
        "source":  source,
        "latest":  latest,
        "summary": summary,
    }


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  DATA COLLECTOR — SELF TEST")
    print("=" * 50)

    result = get_stock_data("AAPL", "1y")
    df     = result["df"]
    s      = result["summary"]
    l      = result["latest"]

    print(f"\nTicker  : {s['ticker']}  ({result['source']} data)")
    print(f"Period  : {s['period']}  ({s['days']} trading days)")
    print(f"Price   : ${s['start_price']}  →  ${s['end_price']}")
    print(f"Return  : {s['total_return']:+.2f}%")
    print(f"Range   : ${s['min_price']} – ${s['max_price']}")
    print(f"\nLatest snapshot:")
    print(f"  Close     : ${l['close']}")
    print(f"  RSI       : {l['rsi']}  ({'Overbought' if l['rsi'] > 70 else 'Oversold' if l['rsi'] < 30 else 'Neutral'})")
    print(f"  MACD      : {l['macd']}")
    print(f"  Daily Ret : {l['daily_ret']:+.2f}%")
    print(f"  Volatility: {l['volatility']:.2f}%")
    print(f"\nDataFrame shape : {df.shape}  (rows × columns)")
    print(f"Columns         : {list(df.columns)}")
    print(f"\nFirst 3 rows:")
    print(df[["Open","High","Low","Close","Volume","SMA_20","RSI"]].head(3).to_string())
    print(f"\nCSV saved to    : data/AAPL_1y.csv")
    print("\n✅ data_collector.py working correctly!")
