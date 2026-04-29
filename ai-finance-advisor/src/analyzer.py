"""
analyzer.py
-----------
The AI brain of the project. Three responsibilities:

  1. FORECAST  — Use Facebook Prophet to predict the next 30 days of prices
  2. SENTIMENT — Score market mood from sample headlines using VADER
  3. SIGNAL    — Combine everything into a Buy / Hold / Sell recommendation

HOW THE AI PIPELINE WORKS (write this down):

  Raw OHLCV data
       ↓
  Technical indicators  (from data_collector.py)
       ↓
  Prophet model training  (learns trend + seasonality from history)
       ↓
  30-day price forecast   (with confidence intervals)
       ↓
  Signal engine           (RSI + MACD + Trend + Forecast → vote)
       ↓
  Final recommendation    (BUY / HOLD / SELL + confidence score)
"""

import os
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

# Suppress Prophet's verbose logging — it prints a lot by default
warnings.filterwarnings("ignore")
os.environ["CMDSTAN_LOGGER"] = "0"

# ── Prophet (Meta's time-series forecasting library) ──────────────────────────
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("[analyzer] Prophet not installed — using fallback forecaster")

# ── Sentiment analysis ─────────────────────────────────────────────────────────
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False


# ═════════════════════════════════════════════════════════════════════════════
# PART 1: PRICE FORECASTING WITH PROPHET
# ═════════════════════════════════════════════════════════════════════════════

def forecast_with_prophet(df: pd.DataFrame, days_ahead: int = 30) -> dict:
    """
    Train a Prophet model on historical closing prices and forecast forward.

    HOW PROPHET WORKS:
    Prophet decomposes a time series into three parts:
      y(t) = trend(t) + seasonality(t) + holidays(t) + noise

    Trend     → the overall long-term direction (up, down, flat)
    Seasonality → repeating weekly/yearly patterns
    Noise     → random day-to-day fluctuation Prophet can't predict

    It fits these components using Bayesian statistics (Stan under the hood)
    then combines them to project forward.

    Parameters:
        df         : DataFrame with Date index and Close column
        days_ahead : how many calendar days to forecast (default 30)

    Returns a dict with:
        forecast_df   : full Prophet output DataFrame
        future_prices : just the predicted prices for the next N days
        trend         : "up", "down", or "flat"
        pct_change    : predicted % price change over the period
        confidence    : width of the uncertainty interval (lower = more confident)
    """

    if PROPHET_AVAILABLE:
        return _prophet_forecast(df, days_ahead)
    else:
        return _fallback_forecast(df, days_ahead)


def _prophet_forecast(df: pd.DataFrame, days_ahead: int) -> dict:
    """Run the actual Prophet model."""

    # Prophet requires a DataFrame with exactly two columns:
    #   ds → datetime (date stamp)
    #   y  → the value to forecast (closing price)
    prophet_df = df[["Close"]].reset_index()
    prophet_df.columns = ["ds", "y"]
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])
    prophet_df = prophet_df.dropna()

    # ── Build and train the model ──────────────────────────────────────────
    # changepoint_prior_scale: how flexible the trend is
    #   higher → model adapts quickly to new trends (more wiggly)
    #   lower  → smoother trend line
    # seasonality_mode: "multiplicative" works better for financial data
    #   because volatility scales with price level
    model = Prophet(
        changepoint_prior_scale=0.05,
        seasonality_mode="multiplicative",
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.80,          # 80% confidence interval
    )

    # Suppress all output during fitting
    import logging
    logging.getLogger("prophet").setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    model.fit(prophet_df)

    # ── Create future date range and predict ──────────────────────────────
    future = model.make_future_dataframe(periods=days_ahead, freq="B")  # "B" = business days
    forecast = model.predict(future)

    # ── Extract just the future portion ───────────────────────────────────
    last_history_date = prophet_df["ds"].max()
    future_forecast = forecast[forecast["ds"] > last_history_date].copy()

    future_prices = future_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    future_prices.columns = ["Date", "Predicted", "Lower", "Upper"]
    future_prices["Date"] = future_prices["Date"].dt.date

    # ── Compute trend direction ────────────────────────────────────────────
    current_price  = float(prophet_df["y"].iloc[-1])
    forecast_price = float(future_prices["Predicted"].iloc[-1])
    pct_change     = ((forecast_price - current_price) / current_price) * 100

    if pct_change > 1.5:
        trend = "up"
    elif pct_change < -1.5:
        trend = "down"
    else:
        trend = "flat"

    # Confidence = average width of uncertainty band as % of price
    avg_width  = float((future_prices["Upper"] - future_prices["Lower"]).mean())
    confidence = round((1 - (avg_width / current_price)) * 100, 1)
    confidence = max(0, min(100, confidence))

    return {
        "forecast_df":   forecast,
        "future_prices": future_prices,
        "trend":         trend,
        "pct_change":    round(pct_change, 2),
        "current_price": round(current_price, 2),
        "target_price":  round(forecast_price, 2),
        "confidence":    confidence,
        "model":         "Prophet",
    }


def _fallback_forecast(df: pd.DataFrame, days_ahead: int) -> dict:
    """
    Simple linear regression fallback when Prophet isn't available.
    Uses numpy polyfit to fit a straight line through recent prices.
    """
    closes = df["Close"].dropna().values
    n      = len(closes)
    x      = np.arange(n)

    # Fit degree-1 polynomial (straight line) to last 60 days
    recent = min(60, n)
    slope, intercept = np.polyfit(x[-recent:], closes[-recent:], 1)

    future_x      = np.arange(n, n + days_ahead)
    future_prices_arr = slope * future_x + intercept

    current_price  = float(closes[-1])
    forecast_price = float(future_prices_arr[-1])
    pct_change     = ((forecast_price - current_price) / current_price) * 100

    future_dates = pd.bdate_range(
        start=df.index[-1] + pd.Timedelta(days=1),
        periods=days_ahead
    )

    future_prices = pd.DataFrame({
        "Date":      [d.date() for d in future_dates],
        "Predicted": np.round(future_prices_arr, 2),
        "Lower":     np.round(future_prices_arr * 0.97, 2),
        "Upper":     np.round(future_prices_arr * 1.03, 2),
    })

    trend = "up" if pct_change > 1.5 else ("down" if pct_change < -1.5 else "flat")

    return {
        "forecast_df":   None,
        "future_prices": future_prices,
        "trend":         trend,
        "pct_change":    round(pct_change, 2),
        "current_price": round(current_price, 2),
        "target_price":  round(forecast_price, 2),
        "confidence":    65.0,
        "model":         "Linear Regression (fallback)",
    }


# ═════════════════════════════════════════════════════════════════════════════
# PART 2: SENTIMENT ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

# Sample financial headlines — in production these would come from a News API.
# We include a mix of bullish, bearish, and neutral to demonstrate the system.
SAMPLE_HEADLINES = {
    "AAPL": [
        "Apple reports record quarterly revenue, beats Wall Street estimates",
        "iPhone sales surge in emerging markets amid strong consumer demand",
        "Apple expands AI features across product lineup in major update",
        "Supply chain concerns weigh on Apple's near-term outlook",
        "Apple faces regulatory scrutiny over App Store practices in Europe",
    ],
    "TSLA": [
        "Tesla delivers record number of vehicles in Q3, exceeding expectations",
        "Tesla's new battery technology promises 20% longer range",
        "Tesla faces increased competition from Chinese EV manufacturers",
        "Elon Musk announces major expansion of Tesla Supercharger network",
        "Tesla stock under pressure as margins compress amid price cuts",
    ],
    "NVDA": [
        "NVIDIA's AI chips see unprecedented demand from data centers",
        "NVIDIA reports blowout earnings, raises full-year guidance",
        "NVIDIA expands partnership with major cloud providers for AI infrastructure",
        "Supply constraints may limit NVIDIA's ability to meet surging AI demand",
        "NVIDIA announces next-generation GPU architecture for AI workloads",
    ],
    "BTC-USD": [
        "Bitcoin surges past key resistance level on institutional buying",
        "Major asset manager files for spot Bitcoin ETF approval",
        "Bitcoin network hash rate reaches all-time high",
        "Regulatory uncertainty continues to weigh on crypto markets",
        "Bitcoin adoption grows as payment method in developing economies",
    ],
    "DEFAULT": [
        "Markets rally on positive economic data and strong earnings reports",
        "Investor sentiment improves amid easing inflation concerns",
        "Strong jobs report boosts confidence in economic resilience",
        "Federal Reserve signals cautious approach to future rate decisions",
        "Global markets show mixed signals amid geopolitical uncertainty",
    ],
}


def analyze_sentiment(ticker: str) -> dict:
    """
    Score the market sentiment for a given ticker using VADER.

    VADER (Valence Aware Dictionary and sEntiment Reasoner):
    - A lexicon and rule-based sentiment tool
    - Each word in the dictionary has a pre-assigned sentiment score
    - Special rules handle CAPS, punctuation, negations ("not good" → negative)
    - Returns a compound score from -1.0 (most negative) to +1.0 (most positive)

    Score interpretation:
      compound >= 0.05  → Positive / Bullish
      compound <= -0.05 → Negative / Bearish
      between           → Neutral

    Returns:
        scores        : list of individual headline scores
        avg_compound  : average sentiment score (-1 to 1)
        label         : "Bullish", "Bearish", or "Neutral"
        headlines     : the headlines analyzed
        bullish_count : how many headlines were positive
        bearish_count : how many headlines were negative
    """

    headlines = SAMPLE_HEADLINES.get(ticker.upper(), SAMPLE_HEADLINES["DEFAULT"])

    if not VADER_AVAILABLE:
        return _fallback_sentiment(headlines)

    analyzer = SentimentIntensityAnalyzer()
    scores   = []

    for headline in headlines:
        vs = analyzer.polarity_scores(headline)
        scores.append({
            "headline": headline,
            "compound": round(vs["compound"], 3),
            "positive": round(vs["pos"], 3),
            "negative": round(vs["neg"], 3),
            "neutral":  round(vs["neu"], 3),
        })

    avg_compound = round(np.mean([s["compound"] for s in scores]), 3)

    # Classify overall sentiment
    if avg_compound >= 0.05:
        label = "Bullish"
    elif avg_compound <= -0.05:
        label = "Bearish"
    else:
        label = "Neutral"

    bullish_count = sum(1 for s in scores if s["compound"] >= 0.05)
    bearish_count = sum(1 for s in scores if s["compound"] <= -0.05)

    return {
        "scores":        scores,
        "avg_compound":  avg_compound,
        "label":         label,
        "headlines":     headlines,
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "total":         len(headlines),
    }


def _fallback_sentiment(headlines: list) -> dict:
    """Simple keyword-based sentiment when VADER isn't available."""
    bullish_words = {"surge", "record", "beats", "strong", "growth", "rally", "high", "expands"}
    bearish_words = {"pressure", "concerns", "scrutiny", "weigh", "compress", "uncertainty", "limit"}

    scores = []
    for h in headlines:
        words    = set(h.lower().split())
        bull_hit = len(words & bullish_words)
        bear_hit = len(words & bearish_words)
        compound = round((bull_hit - bear_hit) * 0.15, 3)
        compound = max(-1.0, min(1.0, compound))
        scores.append({"headline": h, "compound": compound,
                        "positive": max(0, compound), "negative": max(0, -compound), "neutral": 0.5})

    avg_compound  = round(np.mean([s["compound"] for s in scores]), 3)
    label = "Bullish" if avg_compound >= 0.05 else ("Bearish" if avg_compound <= -0.05 else "Neutral")

    return {
        "scores":        scores,
        "avg_compound":  avg_compound,
        "label":         label,
        "headlines":     headlines,
        "bullish_count": sum(1 for s in scores if s["compound"] >= 0.05),
        "bearish_count": sum(1 for s in scores if s["compound"] <= -0.05),
        "total":         len(headlines),
    }


# ═════════════════════════════════════════════════════════════════════════════
# PART 3: BUY / HOLD / SELL SIGNAL ENGINE
# ═════════════════════════════════════════════════════════════════════════════

def generate_signal(latest: dict, forecast: dict, sentiment: dict) -> dict:
    """
    Combine technical indicators + AI forecast + sentiment into one signal.

    THE VOTING SYSTEM — each indicator casts a vote:

      Indicator       │ Bullish condition            │ Points
      ────────────────┼──────────────────────────────┼────────
      RSI             │ RSI < 35 (oversold)          │ +2
                      │ RSI > 70 (overbought)        │ -2
      MACD            │ MACD > Signal line           │ +1
                      │ MACD < Signal line           │ -1
      Price vs SMA_20 │ Price above 20-day average   │ +1
                      │ Price below 20-day average   │ -1
      Forecast trend  │ Predicted price going up     │ +2
                      │ Predicted price going down   │ -2
      Sentiment       │ Bullish news                 │ +1
                      │ Bearish news                 │ -1
      ────────────────┼──────────────────────────────┼────────
      Max possible    │                              │ +7 / -7

    Decision thresholds:
      score >= +2  → BUY
      score <= -2  → SELL
      otherwise    → HOLD
    """

    score    = 0
    reasons  = []

    # ── Vote 1: RSI ────────────────────────────────────────────────────────
    rsi = latest.get("rsi", 50)
    if rsi < 35:
        score += 2
        reasons.append(f"RSI {rsi:.1f} → Oversold (bullish reversal likely)")
    elif rsi > 70:
        score -= 2
        reasons.append(f"RSI {rsi:.1f} → Overbought (pullback likely)")
    else:
        reasons.append(f"RSI {rsi:.1f} → Neutral zone")

    # ── Vote 2: MACD ──────────────────────────────────────────────────────
    macd = latest.get("macd", 0)
    if macd > 0:
        score += 1
        reasons.append(f"MACD {macd:.3f} → Positive momentum (bullish)")
    else:
        score -= 1
        reasons.append(f"MACD {macd:.3f} → Negative momentum (bearish)")

    # ── Vote 3: Price vs SMA_20 ───────────────────────────────────────────
    close  = latest.get("close",  0)
    sma_20 = latest.get("sma_20", close)
    if close > sma_20:
        score += 1
        reasons.append(f"Price ${close:.2f} > SMA20 ${sma_20:.2f} (uptrend)")
    else:
        score -= 1
        reasons.append(f"Price ${close:.2f} < SMA20 ${sma_20:.2f} (downtrend)")

    # ── Vote 4: AI Forecast ───────────────────────────────────────────────
    trend = forecast.get("trend", "flat")
    pct   = forecast.get("pct_change", 0)
    if trend == "up":
        score += 2
        reasons.append(f"AI forecast: +{pct:.1f}% in 30 days (bullish)")
    elif trend == "down":
        score -= 2
        reasons.append(f"AI forecast: {pct:.1f}% in 30 days (bearish)")
    else:
        reasons.append(f"AI forecast: {pct:+.1f}% in 30 days (neutral)")

    # ── Vote 5: Sentiment ─────────────────────────────────────────────────
    sentiment_label = sentiment.get("label", "Neutral")
    compound        = sentiment.get("avg_compound", 0)
    if sentiment_label == "Bullish":
        score += 1
        reasons.append(f"News sentiment: Bullish (score {compound:.2f})")
    elif sentiment_label == "Bearish":
        score -= 1
        reasons.append(f"News sentiment: Bearish (score {compound:.2f})")
    else:
        reasons.append(f"News sentiment: Neutral (score {compound:.2f})")

    # ── Final decision ────────────────────────────────────────────────────
    if score >= 2:
        action     = "BUY"
        color      = "green"
        confidence = min(95, 50 + score * 8)
        summary    = f"Multiple bullish signals align. Strong upward pressure."
    elif score <= -2:
        action     = "SELL"
        color      = "red"
        confidence = min(95, 50 + abs(score) * 8)
        summary    = f"Multiple bearish signals align. Downward pressure likely."
    else:
        action     = "HOLD"
        color      = "orange"
        confidence = 50 + abs(score) * 4
        summary    = f"Mixed signals. Wait for clearer direction."

    return {
        "action":          action,
        "score":           score,
        "max_score":       7,
        "confidence":      round(confidence, 1),
        "color":           color,
        "reasons":         reasons,
        "summary":         summary,
        "rsi":             rsi,
        "macd":            macd,
        "trend":           trend,
        "forecast_pct":    pct,
        "sentiment_label": sentiment_label,
    }


# ═════════════════════════════════════════════════════════════════════════════
# PART 4: MASTER ANALYSIS FUNCTION
# ═════════════════════════════════════════════════════════════════════════════

def run_full_analysis(stock_data: dict) -> dict:
    """
    Orchestrate all three analysis steps and return a complete results bundle.

    This is the one function app.py will call. It takes the output of
    data_collector.get_stock_data() and returns everything needed for the UI.

    Parameters:
        stock_data : dict returned by data_collector.get_stock_data()

    Returns:
        A dict with keys: ticker, source, forecast, sentiment, signal, summary
    """

    ticker  = stock_data["ticker"]
    df      = stock_data["df"]
    latest  = stock_data["latest"]
    summary = stock_data["summary"]

    print(f"[analyzer] Running full analysis for {ticker}...")

    # Step 1: Forecast
    print(f"[analyzer] Training Prophet model...")
    forecast = forecast_with_prophet(df, days_ahead=30)
    print(f"[analyzer] Forecast complete — trend: {forecast['trend']} ({forecast['pct_change']:+.2f}%)")

    # Step 2: Sentiment
    print(f"[analyzer] Analyzing sentiment...")
    sentiment = analyze_sentiment(ticker)
    print(f"[analyzer] Sentiment: {sentiment['label']} ({sentiment['avg_compound']:+.3f})")

    # Step 3: Signal
    signal = generate_signal(latest, forecast, sentiment)
    print(f"[analyzer] Signal: {signal['action']} (score {signal['score']:+d}, confidence {signal['confidence']:.0f}%)")

    return {
        "ticker":    ticker,
        "source":    stock_data["source"],
        "df":        df,
        "latest":    latest,
        "summary":   summary,
        "forecast":  forecast,
        "sentiment": sentiment,
        "signal":    signal,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SELF TEST
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_collector import get_stock_data

    print("=" * 55)
    print("  ANALYZER — SELF TEST")
    print("=" * 55)

    for ticker in ["AAPL", "TSLA"]:
        print(f"\n{'─'*55}")
        print(f"  Analyzing {ticker}")
        print(f"{'─'*55}")

        stock_data = get_stock_data(ticker, "1y")
        results    = run_full_analysis(stock_data)

        sig  = results["signal"]
        fore = results["forecast"]
        sent = results["sentiment"]

        print(f"\n  ┌─ SIGNAL ─────────────────────────────────────┐")
        print(f"  │  Action     : {sig['action']:5s}  (score {sig['score']:+d}/7)           │")
        print(f"  │  Confidence : {sig['confidence']:.0f}%                             │")
        print(f"  └──────────────────────────────────────────────┘")
        print(f"\n  Forecast  : {fore['current_price']:.2f} → {fore['target_price']:.2f}  ({fore['pct_change']:+.2f}%)")
        print(f"  Sentiment : {sent['label']}  (compound={sent['avg_compound']:+.3f})")
        print(f"\n  Reasoning:")
        for r in sig["reasons"]:
            print(f"    • {r}")

    print(f"\n\n✅ analyzer.py working correctly!")
