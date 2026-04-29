# 🤖 AI Personal Finance Advisor

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?logo=streamlit&logoColor=white)
![Prophet](https://img.shields.io/badge/Prophet-Meta-blue?logo=meta&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

> An AI-powered stock & crypto analysis dashboard. Enter any ticker, get a 30-day price forecast, sentiment analysis, and a Buy / Hold / Sell signal — all in a beautiful interactive web UI.

---

## 📸 Dashboard Tabs

| Tab | What You See |
|-----|-------------|
| 📊 Overview & Signal | BUY/HOLD/SELL badge, 5-factor scorecard, key stats |
| 📈 Price & Forecast | Candlestick chart + AI 30-day forecast band |
| 🔬 Technical Indicators | RSI, MACD histogram, Volume (3-panel chart) |
| 🗞️ Sentiment | Gauge chart + scored news headlines |
| 📋 Raw Data | Full data table + CSV download |

---

## 🧠 How the AI Works

```
Historical price data (1 year)
        ↓
Technical indicators added
(SMA, EMA, RSI, MACD, Bollinger Bands)
        ↓
Prophet model trained
(Meta's time-series forecasting — learns trend + seasonality)
        ↓
30-day price forecast generated
(with upper/lower confidence bounds)
        ↓
Sentiment scored via VADER
(news headlines → Bullish / Neutral / Bearish)
        ↓
5-factor voting signal
(RSI + MACD + Trend + Forecast + Sentiment → BUY / HOLD / SELL)
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/Anushayaramala/ai-finance-advisor.git
cd ai-finance-advisor

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run src/app.py
```

Open your browser at **http://localhost:8501** 🚀

---

## 📁 Project Structure

```
ai-finance-advisor/
│
├── src/
│   ├── data_collector.py   ← Fetches & enriches stock data
│   ├── analyzer.py         ← Prophet forecasting + VADER + signal engine
│   └── app.py              ← Streamlit dashboard (5 tabs, all charts)
│
├── data/                   ← Cached CSV files (auto-generated)
├── models/                 ← Saved model files (auto-generated)
├── notebooks/              ← Jupyter exploration
│
├── requirements.txt        ← All Python dependencies
├── .env.example            ← Environment variable template
├── .gitignore              ← Files excluded from Git
└── README.md               ← You are here
```

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| yfinance | Free Yahoo Finance market data |
| pandas / numpy | Data processing |
| Prophet (Meta) | Time-series price forecasting |
| VADER Sentiment | News sentiment analysis |
| Plotly | Interactive charts |
| Streamlit | Web dashboard framework |
| scikit-learn | ML utilities & fallback models |

---

## 📊 Supported Tickers

| Category | Examples |
|----------|---------|
| US Stocks | `AAPL` `TSLA` `NVDA` `MSFT` `GOOGL` `AMZN` `META` |
| ETFs | `SPY` `QQQ` `VTI` |
| Crypto | `BTC-USD` `ETH-USD` `SOL-USD` |
| International | `RELIANCE.NS` `TSM` `ASML` |

---

## 🔬 Technical Indicators

| Indicator | What it measures | Signal |
|-----------|-----------------|--------|
| SMA 20 / 50 | Average price over 20 or 50 days | Price > SMA = uptrend |
| RSI | Overbought/oversold momentum (0–100) | < 30 oversold · > 70 overbought |
| MACD | Momentum from EMA crossovers | Positive = bullish |
| Bollinger Bands | Volatility envelope (SMA ± 2σ) | Price at upper band = overbought |
| Volatility | 20-day rolling std of daily returns | Higher = riskier |

---

## 🏗 Architecture

```
┌─────────────────────────────────────────┐
│           app.py  (UI Layer)            │
│   Streamlit · Plotly · Session State    │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│        analyzer.py  (AI Brain)          │
│  Prophet Forecast · VADER · Signal Vote │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│     data_collector.py  (Data Layer)     │
│  yfinance · Synthetic GBM · Indicators  │
└─────────────────────────────────────────┘
```

---

## 🗺 Roadmap

- [x] Phase 1 — Project scaffold & GitHub structure
- [x] Phase 2 — Data layer (yfinance + synthetic fallback + indicators)
- [x] Phase 3 — AI brain (Prophet + VADER + signal engine)
- [x] Phase 4 — Streamlit dashboard (5 tabs + interactive charts)
- [x] Phase 5 — GitHub polish & deployment
- [ ] v1.5 — Real news API (NewsAPI.org free tier)
- [ ] v1.5 — Multi-stock portfolio comparison
- [ ] v2.0 — LSTM neural network ensemble with Prophet
- [ ] v2.0 — Deploy to Streamlit Cloud (free public URL)
- [ ] v3.0 — Alpaca brokerage API (paper trading)

---

## 👩‍💻 Author

**Anusha Yaramala** — Built as an end-to-end AI + finance portfolio project.

---

## ⚠️ Disclaimer

Educational project only. Nothing here is financial advice.
Always consult a qualified advisor before making investment decisions.

---

## 📄 License

MIT License — free to use, modify, and distribute.
