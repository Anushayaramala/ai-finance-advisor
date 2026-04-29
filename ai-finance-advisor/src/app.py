"""
app.py
------
The Streamlit dashboard — the face of the entire project.

HOW STREAMLIT WORKS (write this down):
  - Streamlit runs this file top-to-bottom every time the user interacts
  - st.* functions render UI elements (titles, charts, buttons, etc.)
  - st.session_state persists data between reruns (like a memory store)
  - @st.cache_data caches expensive function results (so Prophet only
    retrains when ticker or period actually changes)

LAYOUT STRUCTURE:
  Header — logo, title, tagline
  Sidebar — ticker picker, period slider, run button
  Quick stats bar — 6 metrics always visible
  Tabs:
    Tab 1 - Overview + Signal
    Tab 2 - Price Chart + Forecast
    Tab 3 - Technical Indicators
    Tab 4 - Sentiment Analysis
    Tab 5 - Raw Data
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_collector import get_stock_data
from src.analyzer import run_full_analysis

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Finance Advisor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    [data-testid="metric-container"] {
        background: #1c1f2e; border: 1px solid #2d3147;
        border-radius: 10px; padding: 12px 16px;
    }
    .signal-buy  { background:#0d3b1e; color:#00e676; border:1px solid #00e676;
                   border-radius:8px; padding:6px 20px; font-size:2rem;
                   font-weight:800; display:inline-block; }
    .signal-sell { background:#3b0d0d; color:#ff5252; border:1px solid #ff5252;
                   border-radius:8px; padding:6px 20px; font-size:2rem;
                   font-weight:800; display:inline-block; }
    .signal-hold { background:#3b2d00; color:#ffab40; border:1px solid #ffab40;
                   border-radius:8px; padding:6px 20px; font-size:2rem;
                   font-weight:800; display:inline-block; }
    .reason-item { background:#1c1f2e; border-left:3px solid #4c8bf5;
                   border-radius:4px; padding:8px 12px; margin:4px 0; font-size:0.88rem; }
    .section-hdr { color:#4c8bf5; font-size:1.05rem; font-weight:600; margin:14px 0 6px; }
    .headline-card { background:#1c1f2e; border-radius:8px;
                     padding:10px 14px; margin:4px 0; font-size:0.84rem; }
    .bull { color:#00e676; font-weight:700; }
    .bear { color:#ff5252; font-weight:700; }
    .neut { color:#ffab40; font-weight:700; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_analysis(ticker: str, period: str) -> dict:
    stock_data = get_stock_data(ticker, period)
    return run_full_analysis(stock_data)


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────

c1, c2 = st.columns([1, 11])
with c1:
    st.markdown("## 🤖")
with c2:
    st.markdown("## AI Personal Finance Advisor")
    st.caption("Prophet forecasting · VADER sentiment · 5-factor signal engine")
st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")

    presets = {
        "Apple (AAPL)":       "AAPL",
        "Tesla (TSLA)":       "TSLA",
        "NVIDIA (NVDA)":      "NVDA",
        "Microsoft (MSFT)":   "MSFT",
        "Google (GOOGL)":     "GOOGL",
        "Amazon (AMZN)":      "AMZN",
        "Meta (META)":        "META",
        "Bitcoin (BTC-USD)":  "BTC-USD",
        "Ethereum (ETH-USD)": "ETH-USD",
        "S&P 500 ETF (SPY)":  "SPY",
    }

    label  = st.selectbox("Select an asset", list(presets.keys()))
    ticker = presets[label]

    custom = st.text_input("Or enter any ticker", placeholder="e.g. NFLX, DOGE-USD").strip().upper()
    if custom:
        ticker = custom

    period = st.select_slider("Historical period",
                               options=["1mo","3mo","6mo","1y","2y"], value="1y")

    st.markdown("---")
    run_btn = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    st.markdown("---")
    st.caption("Not financial advice. Educational project only.")


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE + DATA LOAD
# ─────────────────────────────────────────────────────────────────────────────

if "results" not in st.session_state:
    st.session_state.results = None

if run_btn or st.session_state.results is None:
    with st.spinner(f"Training AI model for **{ticker}**..."):
        try:
            st.session_state.results = load_analysis(ticker, period)
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.stop()

R = st.session_state.results
if R is None:
    st.stop()

df        = R["df"]
latest    = R["latest"]
summary   = R["summary"]
forecast  = R["forecast"]
sentiment = R["sentiment"]
signal    = R["signal"]


# ─────────────────────────────────────────────────────────────────────────────
# QUICK STATS BAR
# ─────────────────────────────────────────────────────────────────────────────

badge = "🟢 Live" if R["source"] == "live" else "🔵 Simulated"
m = st.columns(6)
m[0].metric("Ticker",        R["ticker"])
m[1].metric("Price",         f"${latest['close']:,.2f}")
m[2].metric("Daily Return",  f"{latest['daily_ret']:+.2f}%")
m[3].metric("RSI",           f"{latest['rsi']:.1f}")
m[4].metric("Volatility",    f"{latest['volatility']:.2f}%")
m[5].metric("Source",        badge)
st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview & Signal",
    "📈 Price & Forecast",
    "🔬 Technical Indicators",
    "🗞️ Sentiment",
    "📋 Raw Data",
])


# ── TAB 1: OVERVIEW & SIGNAL ─────────────────────────────────────────────────

with tab1:
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<p class="section-hdr">AI Recommendation</p>', unsafe_allow_html=True)
        action = signal["action"]
        cls    = {"BUY":"signal-buy","SELL":"signal-sell","HOLD":"signal-hold"}[action]
        emoji  = {"BUY":"🟢","SELL":"🔴","HOLD":"🟡"}[action]
        st.markdown(f'<span class="{cls}">{emoji} {action}</span>', unsafe_allow_html=True)
        st.markdown(f"**Confidence:** {signal['confidence']:.0f}%")
        st.progress(int(signal["confidence"]) / 100)
        st.caption(signal["summary"])

        st.markdown('<p class="section-hdr">Signal Scorecard</p>', unsafe_allow_html=True)
        items = [
            ("RSI",            2 if latest["rsi"]<35 else (-2 if latest["rsi"]>70 else 0)),
            ("MACD",           1 if latest["macd"]>0 else -1),
            ("Price vs SMA20", 1 if latest["close"]>latest["sma_20"] else -1),
            ("AI Forecast",    2 if forecast["trend"]=="up" else (-2 if forecast["trend"]=="down" else 0)),
            ("Sentiment",      1 if sentiment["label"]=="Bullish" else (-1 if sentiment["label"]=="Bearish" else 0)),
        ]
        sdf    = pd.DataFrame(items, columns=["Indicator","Score"])
        colors = ["#00e676" if s>0 else "#ff5252" if s<0 else "#ffab40" for s in sdf["Score"]]
        fig_s  = go.Figure(go.Bar(
            x=sdf["Score"], y=sdf["Indicator"], orientation="h",
            marker_color=colors,
            text=[f"{s:+d}" for s in sdf["Score"]], textposition="outside",
        ))
        fig_s.update_layout(
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#e0e0e0",
            height=220, margin=dict(l=10,r=40,t=10,b=10),
            xaxis=dict(range=[-3,3], zeroline=True, zerolinecolor="#555", gridcolor="#1e2130"),
            yaxis=dict(gridcolor="#1e2130"),
        )
        st.plotly_chart(fig_s, use_container_width=True)

    with right:
        st.markdown('<p class="section-hdr">Key Statistics</p>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("Period Return",   f"{summary['total_return']:+.2f}%")
        b.metric("Price Range",     f"${summary['min_price']:,.0f}–${summary['max_price']:,.0f}")
        a.metric("Forecast Target", f"${forecast['target_price']:,.2f}")
        b.metric("Expected Change", f"{forecast['pct_change']:+.2f}%")
        a.metric("Avg Volume",      f"{summary['avg_volume']:,}")
        b.metric("Sentiment",       sentiment["label"])

        st.markdown('<p class="section-hdr">Why this signal?</p>', unsafe_allow_html=True)
        for r in signal["reasons"]:
            st.markdown(f'<div class="reason-item">• {r}</div>', unsafe_allow_html=True)


# ── TAB 2: PRICE & FORECAST ───────────────────────────────────────────────────

with tab2:
    st.markdown('<p class="section-hdr">Historical Candlestick + AI Forecast</p>',
                unsafe_allow_html=True)

    fig2 = go.Figure()

    # Candlestick
    fig2.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
        increasing_line_color="#00e676", decreasing_line_color="#ff5252",
    ))
    # Moving averages
    fig2.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                              line=dict(color="#4c8bf5", width=1.5, dash="dot")))
    fig2.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                              line=dict(color="#ff9800", width=1.5, dash="dot")))
    # Bollinger Bands
    fig2.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
                              line=dict(color="#7c4dff", width=1, dash="dash"), opacity=0.6))
    fig2.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower",
                              line=dict(color="#7c4dff", width=1, dash="dash"),
                              fill="tonexty", fillcolor="rgba(124,77,255,0.05)", opacity=0.6))
    # Forecast
    fp = forecast["future_prices"]
    fig2.add_trace(go.Scatter(x=pd.to_datetime(fp["Date"]), y=fp["Upper"],
                              line=dict(color="rgba(0,230,118,0.2)", width=0), showlegend=False))
    fig2.add_trace(go.Scatter(x=pd.to_datetime(fp["Date"]), y=fp["Lower"],
                              name="Forecast Band", fill="tonexty",
                              fillcolor="rgba(0,230,118,0.12)",
                              line=dict(color="rgba(0,230,118,0.2)", width=0)))
    fig2.add_trace(go.Scatter(x=pd.to_datetime(fp["Date"]), y=fp["Predicted"],
                              name="AI Forecast", line=dict(color="#00e676", width=2.5, dash="dash")))

    fig2.update_layout(
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#e0e0e0",
        xaxis=dict(gridcolor="#1e2130", rangeslider_visible=False),
        yaxis=dict(gridcolor="#1e2130", title="Price (USD)"),
        legend=dict(bgcolor="#1c1f2e", bordercolor="#2d3147"),
        height=520, margin=dict(l=10,r=10,t=20,b=10), hovermode="x unified",
    )
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("📋 Forecast values table"):
        disp = fp.copy()
        disp.columns = ["Date","Predicted ($)","Lower Bound ($)","Upper Bound ($)"]
        for col in disp.columns[1:]:
            disp[col] = disp[col].map("${:,.2f}".format)
        st.dataframe(disp, use_container_width=True, hide_index=True)


# ── TAB 3: TECHNICAL INDICATORS ───────────────────────────────────────────────

with tab3:
    st.markdown('<p class="section-hdr">RSI · MACD · Volume</p>', unsafe_allow_html=True)

    fig3 = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=("RSI (Relative Strength Index)", "MACD (Momentum)", "Volume"),
        row_heights=[0.35, 0.35, 0.30], vertical_spacing=0.08,
    )
    # RSI
    fig3.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                              line=dict(color="#4c8bf5", width=2)), row=1, col=1)
    fig3.add_hline(y=70, line_dash="dash", line_color="#ff5252",
                   annotation_text="Overbought", row=1, col=1)
    fig3.add_hline(y=30, line_dash="dash", line_color="#00e676",
                   annotation_text="Oversold", row=1, col=1)
    # MACD
    macd_colors = ["#00e676" if v>=0 else "#ff5252" for v in df["MACD_Hist"].fillna(0)]
    fig3.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD Hist",
                          marker_color=macd_colors, opacity=0.7), row=2, col=1)
    fig3.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                              line=dict(color="#4c8bf5", width=1.5)), row=2, col=1)
    fig3.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
                              line=dict(color="#ff9800", width=1.5)), row=2, col=1)
    # Volume
    vol_colors = ["#00e676" if c>=o else "#ff5252" for c,o in zip(df["Close"],df["Open"])]
    fig3.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                          marker_color=vol_colors, opacity=0.7), row=3, col=1)

    fig3.update_layout(
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#e0e0e0",
        height=620, showlegend=True,
        legend=dict(bgcolor="#1c1f2e", bordercolor="#2d3147"),
        margin=dict(l=10,r=10,t=40,b=10),
    )
    for i in range(1,4):
        fig3.update_xaxes(gridcolor="#1e2130", row=i, col=1)
        fig3.update_yaxes(gridcolor="#1e2130", row=i, col=1)
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown('<p class="section-hdr">Current Readings</p>', unsafe_allow_html=True)
    ic1,ic2,ic3,ic4 = st.columns(4)
    rsi_v = latest["rsi"]
    rsi_s = "🔴 Overbought" if rsi_v>70 else ("🟢 Oversold" if rsi_v<30 else "🟡 Neutral")
    ic1.metric("RSI",        f"{rsi_v:.1f}", rsi_s)
    ic2.metric("MACD",       f"{latest['macd']:.3f}")
    ic3.metric("SMA 20",     f"${latest['sma_20']:,.2f}")
    ic4.metric("Volatility", f"{latest['volatility']:.2f}%")


# ── TAB 4: SENTIMENT ─────────────────────────────────────────────────────────

with tab4:
    st.markdown('<p class="section-hdr">Market Sentiment Analysis (VADER)</p>',
                unsafe_allow_html=True)
    sl, sr = st.columns(2, gap="large")

    with sl:
        compound = sentiment["avg_compound"]
        gc = "#00e676" if compound>0.05 else ("#ff5252" if compound<-0.05 else "#ffab40")
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=compound, delta={"reference":0},
            title={"text": f"Overall: {sentiment['label']}", "font":{"color":"#e0e0e0"}},
            gauge={
                "axis":  {"range":[-1,1], "tickcolor":"#e0e0e0"},
                "bar":   {"color": gc},
                "bgcolor": "#1c1f2e",
                "steps": [
                    {"range":[-1,-0.05], "color":"rgba(255,82,82,0.2)"},
                    {"range":[-0.05,0.05],"color":"rgba(255,171,64,0.15)"},
                    {"range":[0.05,1],   "color":"rgba(0,230,118,0.2)"},
                ],
            },
        ))
        fig_g.update_layout(
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font_color="#e0e0e0", height=280, margin=dict(l=20,r=20,t=40,b=20),
        )
        st.plotly_chart(fig_g, use_container_width=True)

        g1,g2,g3 = st.columns(3)
        neutral_n = sentiment["total"] - sentiment["bullish_count"] - sentiment["bearish_count"]
        g1.metric("🟢 Bullish", sentiment["bullish_count"])
        g2.metric("🟡 Neutral", neutral_n)
        g3.metric("🔴 Bearish", sentiment["bearish_count"])

    with sr:
        st.markdown('<p class="section-hdr">Headlines Analyzed</p>', unsafe_allow_html=True)
        for s in sentiment["scores"]:
            c = s["compound"]
            bar = (f'<span class="bull">▲ {c:+.3f}</span>' if c>=0.05
                   else f'<span class="bear">▼ {c:+.3f}</span>' if c<=-0.05
                   else f'<span class="neut">● {c:+.3f}</span>')
            st.markdown(
                f'<div class="headline-card">{bar} &nbsp; {s["headline"]}</div>',
                unsafe_allow_html=True,
            )
        st.info(
            "VADER scores each word against a financial lexicon. "
            "'Record', 'beats', 'surge' → positive. "
            "'Concerns', 'pressure', 'scrutiny' → negative. "
            "Compound score: -1.0 (most negative) → +1.0 (most positive)."
        )


# ── TAB 5: RAW DATA ──────────────────────────────────────────────────────────

with tab5:
    st.markdown('<p class="section-hdr">Last 60 Trading Days</p>', unsafe_allow_html=True)

    show_cols = [c for c in
                 ["Open","High","Low","Close","Volume","SMA_20","SMA_50",
                  "RSI","MACD","Daily_Return","Volatility"]
                 if c in df.columns]
    disp_df = df[show_cols].copy().tail(60)
    for col in ["Open","High","Low","Close","SMA_20","SMA_50"]:
        if col in disp_df: disp_df[col] = disp_df[col].map("${:,.2f}".format)
    for col in ["RSI","Daily_Return","Volatility","MACD"]:
        if col in disp_df: disp_df[col] = disp_df[col].map("{:.2f}".format)
    if "Volume" in disp_df: disp_df["Volume"] = disp_df["Volume"].map("{:,.0f}".format)
    st.dataframe(disp_df[::-1], use_container_width=True)

    csv = df.to_csv().encode("utf-8")
    st.download_button("⬇️ Download full dataset as CSV", csv,
                       f"{R['ticker']}_data.csv", "text/csv")

    st.markdown('<p class="section-hdr">Column Glossary</p>', unsafe_allow_html=True)
    for col, desc in {
        "Open":"Price at market open", "High":"Highest price of day",
        "Low":"Lowest price of day",   "Close":"Price at market close",
        "Volume":"Shares traded",      "SMA_20":"20-day simple moving average",
        "SMA_50":"50-day simple moving average",
        "RSI":"Relative Strength Index (0–100)",
        "MACD":"Moving Average Convergence Divergence",
        "Daily_Return":"Daily % price change",
        "Volatility":"20-day rolling std of daily returns",
    }.items():
        st.caption(f"**{col}** — {desc}")


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "⚠️ Disclaimer: Educational project only. Not financial advice. "
    "Always do your own research before making investment decisions."
)
