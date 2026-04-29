# 🤖 AI Personal Finance Advisor

> An AI-powered stock analysis dashboard built with Python, Prophet, and Streamlit.

## 🚀 Features
- Real-time stock & crypto data via yfinance
- 30-day price forecasting using Facebook Prophet
- Sentiment analysis on market mood
- Interactive charts with Plotly
- Buy / Hold / Sell signals

## 🛠 Setup

```bash
git clone https://github.com/YOUR_USERNAME/ai-finance-advisor.git
cd ai-finance-advisor
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/app.py
```

## 📁 Project Structure
```
ai-finance-advisor/
├── data/               ← Cached market data (CSV)
├── models/             ← Saved forecast models
├── notebooks/          ← Exploratory analysis
├── src/
│   ├── data_collector.py   ← Fetches stock data
│   ├── analyzer.py         ← AI analysis & signals
│   └── app.py              ← Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🧠 Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core language |
| yfinance | Free market data |
| pandas | Data processing |
| Prophet | Time-series forecasting |
| TextBlob / VADER | Sentiment analysis |
| Plotly | Interactive charts |
| Streamlit | Web dashboard |

## ⚠️ Disclaimer
This is an educational project. Not financial advice.
