# cc_streamlit_app.py
# Covered Call Suite — Streamlit version
# Tabs: Scanner | Backtest | Monte Carlo | Roll Advisor
# Run:  streamlit run cc_streamlit_app.py

import math, time, io, warnings
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import date, timedelta

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Covered Call Suite",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# GLOBAL STYLE
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #030712;
    color: #e2e8f0;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #0f172a;
    border-radius: 12px;
    padding: 4px;
    border: 1px solid #1e293b;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    color: #64748b;
    background: transparent;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: #22c55e !important;
    color: #001106 !important;
    font-weight: 700;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #0f172a 0%, #020617 100%);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 16px 20px;
    text-align: center;
}
.metric-card .label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #64748b;
    font-family: 'Space Mono', monospace;
    margin-bottom: 4px;
}
.metric-card .value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #22c55e;
    font-family: 'Space Mono', monospace;
}
.metric-card .value.neg { color: #f87171; }
.metric-card .value.neutral { color: #e2e8f0; }

/* Recommendation box */
.rec-box {
    border-radius: 14px;
    padding: 20px 24px;
    margin: 12px 0;
    border: 1px solid;
}
.rec-box.hold {
    background: rgba(34,197,94,0.08);
    border-color: rgba(34,197,94,0.4);
}
.rec-box.roll {
    background: rgba(251,191,36,0.08);
    border-color: rgba(251,191,36,0.4);
}
.rec-box.close {
    background: rgba(248,113,113,0.08);
    border-color: rgba(248,113,113,0.4);
}
.rec-box h3 {
    margin: 0 0 8px 0;
    font-family: 'Space Mono', monospace;
    font-size: 1.1rem;
}
.rec-box.hold h3 { color: #22c55e; }
.rec-box.roll h3 { color: #fbbf24; }
.rec-box.close h3 { color: #f87171; }

/* Earnings warning */
.earn-warn {
    display: inline-block;
    background: rgba(251,191,36,0.15);
    border: 1px solid rgba(251,191,36,0.5);
    color: #fbbf24;
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
}

/* Header */
.app-header {
    font-family: 'Space Mono', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: 0.04em;
}
.app-sub {
    font-size: 0.82rem;
    color: #475569;
    margin-top: 2px;
}
.green-dot {
    display: inline-block;
    width: 8px; height: 8px;
    background: #22c55e;
    border-radius: 50%;
    box-shadow: 0 0 8px #22c55e;
    margin-right: 6px;
}

/* Button overrides */
.stButton > button {
    background: linear-gradient(135deg, #16a34a, #22c55e) !important;
    color: #001106 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.1em !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 10px 28px !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    box-shadow: 0 8px 24px rgba(34,197,94,0.4) !important;
    transform: translateY(-1px) !important;
}

/* Input / select fields */
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stDateInput > div > div > input {
    background: #0f172a !important;
    border: 1px solid #1e293b !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTextInput > div > div > input:focus,
.stSelectbox > div > div:focus-within {
    border-color: #22c55e !important;
    box-shadow: 0 0 0 1px rgba(34,197,94,0.4) !important;
}

/* Divider */
hr { border-color: #1e293b; }

/* Dataframe table */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* Section headers */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #64748b;
    margin: 20px 0 10px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SHARED MATH HELPERS
# ─────────────────────────────────────────────
def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def bs_call_price(S, K, r, sigma, T):
    if sigma <= 0 or T <= 0:
        return max(S - K * math.exp(-r * T), 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)

def bs_call_delta(S, K, r, sigma, T):
    if sigma <= 0 or T <= 0:
        return 1.0 if S > K else 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    return _ncdf(d1)

def bs_call_theta(S, K, r, sigma, T):
    """Daily theta (per day)."""
    if sigma <= 0 or T <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    import math as m
    pdf_d1 = m.exp(-0.5 * d1 ** 2) / m.sqrt(2 * m.pi)
    theta = (-S * pdf_d1 * sigma / (2 * m.sqrt(T)) - r * K * m.exp(-r * T) * _ncdf(d2)) / 365
    return theta

def realized_vol(returns, win=21):
    if len(returns) < win:
        return None
    v = returns[-win:].std()
    return v * math.sqrt(252)

def nearest_strike(price, step=1.0):
    return round(price / step) * step

def mid_price(bid, ask, last):
    b = float(bid) if pd.notna(bid) and bid > 0 else None
    a = float(ask) if pd.notna(ask) and ask > 0 else None
    l = float(last) if pd.notna(last) and last > 0 else None
    if b is not None and a is not None and a >= b:
        return 0.5 * (b + a)
    for v in [b, a, l]:
        if v is not None:
            return v
    return 0.0

# ─────────────────────────────────────────────
# DATA FETCHERS
# ─────────────────────────────────────────────
@st.cache_data(ttl=300)
def get_spot(symbol: str):
    tkr = yf.Ticker(symbol)
    try:
        p = getattr(tkr.fast_info, "last_price", None)
        if p and np.isfinite(p) and p > 0:
            return float(p)
    except Exception:
        pass
    try:
        h = tkr.history(period="5d")
        if not h.empty:
            return float(h["Close"].dropna().iloc[-1])
    except Exception:
        pass
    return None

@st.cache_data(ttl=300)
def get_option_chain(symbol: str, expiry: str):
    tkr = yf.Ticker(symbol)
    try:
        chain = tkr.option_chain(expiry)
        return chain.calls, chain.puts
    except Exception:
        return None, None

@st.cache_data(ttl=600)
def get_expirations(symbol: str):
    try:
        return list(yf.Ticker(symbol).options)
    except Exception:
        return []

@st.cache_data(ttl=3600)
def get_next_earnings(symbol: str):
    try:
        df = yf.Ticker(symbol).get_earnings_dates(limit=4)
        if df is not None and not df.empty:
            future = [d for d in df.index if pd.to_datetime(d) > pd.Timestamp.now(tz="UTC")]
            if future:
                return pd.to_datetime(future[0]).strftime("%Y-%m-%d")
    except Exception:
        pass
    return None

@st.cache_data(ttl=86400)
def fetch_sp500():
    try:
        import io, requests
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0"})
        html = s.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", timeout=20).text
        df = pd.read_html(io.StringIO(html))[0]
        col = "Symbol" if "Symbol" in df.columns else df.columns[0]
        return sorted({str(x).replace(".", "-").upper() for x in df[col] if str(x) != "SYMBOL"})
    except Exception:
        return ["AAPL","MSFT","NVDA","AMZN","GOOGL","META","TSLA","JPM","V","XOM",
                "UNH","AVGO","LLY","HD","PG","MA","NFLX","COST","WMT","ABBV"]

def pick_atm_row(calls, spot, tol=0.03):
    if calls is None or calls.empty:
        return None
    calls = calls.dropna(subset=["strike"]).copy()
    calls["_dist"] = (calls["strike"] - spot).abs() / spot
    near = calls[calls["_dist"] <= tol].sort_values("_dist")
    if near.empty:
        near = calls.sort_values("_dist")
    for _, r in near.iterrows():
        b, a = r.get("bid"), r.get("ask")
        if pd.notna(b) and pd.notna(a) and b > 0 and a >= b:
            return r
    for _, r in near.iterrows():
        if any(pd.notna(r.get(c)) and r.get(c, 0) > 0 for c in ["bid", "ask", "lastPrice"]):
            return r
    return None

def pick_itm_row(calls, spot):
    if calls is None or calls.empty:
        return None
    calls = calls.dropna(subset=["strike"]).copy()
    itm = calls[calls["strike"] <= spot].copy()
    if itm.empty:
        return None
    itm["_dist"] = (spot - itm["strike"])
    itm = itm.sort_values("_dist")
    for _, r in itm.iterrows():
        b, a = r.get("bid"), r.get("ask")
        if pd.notna(b) and pd.notna(a) and b > 0 and a >= b:
            return r
    return itm.iloc[0] if not itm.empty else None

def pick_call_row(calls, spot, mode):
    if mode == "atm":
        return pick_atm_row(calls, spot)
    if mode == "itm":
        return pick_itm_row(calls, spot)
    cands = [r for r in [pick_atm_row(calls, spot), pick_itm_row(calls, spot)] if r is not None]
    if not cands:
        return None
    def pret(r):
        m = mid_price(r.get("bid"), r.get("ask"), r.get("lastPrice"))
        return ((float(r["strike"]) - spot) + m) / spot
    return max(cands, key=pret)

# ─────────────────────────────────────────────
# APP HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:center;gap:14px;margin-bottom:20px;padding-bottom:16px;border-bottom:1px solid #1e293b">
  <div>
    <div class="app-header"><span class="green-dot"></span>COVERED CALL SUITE</div>
    <div class="app-sub">Scanner · Backtest · Monte Carlo · Roll Advisor — powered by live market data</div>
  </div>
</div>
""", unsafe_allow_html=True)

tab_scanner, tab_backtest, tab_mc, tab_roll = st.tabs([
    "📡  SCANNER", "📊  BACKTEST", "🎲  MONTE CARLO", "🔄  ROLL ADVISOR"
])

# ════════════════════════════════════════════════════════════════
#  TAB 1 — SCANNER
# ════════════════════════════════════════════════════════════════
with tab_scanner:
    st.markdown('<div class="section-title">Scan for covered call opportunities</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns([2, 1.5, 1.5, 1.5])
    with c1:
        universe = st.selectbox("Universe", ["Manual tickers", "S&P 500"])
    with c2:
        exp_date = st.date_input("Expiration date", value=date.today() + timedelta(days=30),
                                  min_value=date.today())
    with c3:
        scan_mode = st.selectbox("Call type", ["ATM", "ITM", "Best of both"])
    with c4:
        min_prem_pct = st.number_input("Min premium return %", value=0.5, min_value=0.0, step=0.1)

    if universe == "Manual tickers":
        raw_tickers = st.text_area("Tickers (one per line or comma-separated)", "AAPL\nMSFT\nNVDA\nTSLA\nAMZN", height=100)
        tickers_list = [t.strip().upper().replace(".", "-") for t in
                        raw_tickers.replace(",", "\n").splitlines() if t.strip()]
    else:
        tickers_list = []

    excl_earn = st.checkbox("Exclude tickers with earnings before expiry", value=True)

    run_scan = st.button("▶  RUN SCAN", key="run_scan")

    if run_scan:
        exp_str = exp_date.strftime("%Y-%m-%d")
        mode_map = {"ATM": "atm", "ITM": "itm", "Best of both": "both"}
        mode = mode_map[scan_mode]

        if universe == "S&P 500":
            with st.spinner("Fetching S&P 500 constituent list…"):
                tickers_list = fetch_sp500()

        if not tickers_list:
            st.error("Enter at least one ticker or choose S&P 500.")
        else:
            results = []
            prog = st.progress(0, text="Scanning…")
            status_box = st.empty()

            for i, sym in enumerate(tickers_list):
                prog.progress((i + 1) / len(tickers_list), text=f"Scanning {sym}…")
                try:
                    tkr = yf.Ticker(sym)

                    # Exact expiry match only — same logic as original scanner
                    exps = []
                    for attempt in range(3):
                        try:
                            exps = list(tkr.options or [])
                            break
                        except Exception:
                            time.sleep(2)
                    if exp_str not in exps:
                        continue

                    # Spot: fast_info → 1d history → 5d history
                    spot = None
                    try:
                        p = getattr(tkr.fast_info, "last_price", None)
                        if p and np.isfinite(float(p)) and float(p) > 0:
                            spot = float(p)
                    except Exception:
                        pass
                    if not spot:
                        try:
                            h = tkr.history(period="1d")
                            if not h.empty:
                                spot = float(h["Close"].dropna().iloc[-1])
                        except Exception:
                            pass
                    if not spot:
                        try:
                            h = tkr.history(period="5d")
                            if not h.empty:
                                spot = float(h["Close"].dropna().iloc[-1])
                        except Exception:
                            pass
                    if not spot or not np.isfinite(spot) or spot <= 0:
                        continue

                    # Option chain
                    try:
                        chain = tkr.option_chain(exp_str)
                        calls = chain.calls
                    except Exception:
                        continue
                    if calls is None or calls.empty:
                        continue

                    row = pick_call_row(calls, spot, mode)
                    if row is None:
                        continue

                    strike = float(row["strike"])
                    bid = row.get("bid")
                    ask = row.get("ask")
                    last = row.get("lastPrice")

                    # Mid price: prefer (bid+ask)/2, fallback to lastPrice
                    bid_f = float(bid) if pd.notna(bid) and float(bid) > 0 else None
                    ask_f = float(ask) if pd.notna(ask) and float(ask) > 0 else None
                    last_f = float(last) if pd.notna(last) and float(last) > 0 else None

                    if bid_f is not None and ask_f is not None and ask_f >= bid_f:
                        m = 0.5 * (bid_f + ask_f)
                    elif bid_f is not None:
                        m = bid_f
                    elif ask_f is not None:
                        m = ask_f
                    elif last_f is not None:
                        m = last_f
                    else:
                        continue

                    if not np.isfinite(m) or m <= 0:
                        continue

                    pret = round(((strike - spot) + m) / spot * 100, 2)
                    if pret < min_prem_pct:
                        continue

                    dte = max((pd.to_datetime(exp_str).date() - date.today()).days, 0)

                    # Earnings
                    earn = get_next_earnings(sym)
                    earn_flag = ""
                    if earn:
                        earn_dt = pd.to_datetime(earn).date()
                        if earn_dt <= exp_date:
                            if excl_earn:
                                continue
                            earn_flag = "⚠️"

                    iv = row.get("impliedVolatility")
                    oi = row.get("openInterest")
                    vol = row.get("volume")

                    results.append({
                        "Symbol": sym,
                        "Spot ($)": round(spot, 2),
                        "Strike ($)": round(strike, 2),
                        "Expiry": exp_str,
                        "DTE": dte,
                        "Bid": round(bid_f, 2) if bid_f else np.nan,
                        "Ask": round(ask_f, 2) if ask_f else np.nan,
                        "Mid ($)": round(m, 2),
                        "IV (%)": round(float(iv) * 100, 1) if pd.notna(iv) and iv else np.nan,
                        "OI": int(oi) if pd.notna(oi) else 0,
                        "Volume": int(vol) if pd.notna(vol) else 0,
                        "Premium Ret (%)": pret,
                        "Ann. Yield (%)": round(pret * 365 / max(dte, 1), 2),
                        "Next Earnings": earn or "N/A",
                        "⚠️": earn_flag,
                    })
                except Exception:
                    pass
                time.sleep(0.15)

            prog.empty()
            status_box.empty()

            if not results:
                st.warning("No results found. Try a different expiry or relaxing filters.")
            else:
                df = pd.DataFrame(results).sort_values("Premium Ret (%)", ascending=False).reset_index(drop=True)
                st.success(f"✅ {len(df)} opportunities found for **{exp_str}**")

                # Summary metrics
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Avg Premium Ret", f"{df['Premium Ret (%)'].mean():.2f}%")
                mc2.metric("Avg Ann. Yield", f"{df['Ann. Yield (%)'].mean():.2f}%")
                mc3.metric("Avg IV", f"{df['IV (%)'].dropna().mean():.1f}%" if df['IV (%)'].notna().any() else "N/A")
                mc4.metric("Tickers Scanned", len(tickers_list))

                # Chart: top 20
                top20 = df.head(20)
                fig = go.Figure(go.Bar(
                    x=top20["Symbol"], y=top20["Premium Ret (%)"],
                    marker_color="#22c55e",
                    text=top20["Premium Ret (%)"].apply(lambda x: f"{x:.2f}%"),
                    textposition="outside",
                ))
                fig.update_layout(
                    title="Top 20 — Premium Return (%)",
                    plot_bgcolor="#030712", paper_bgcolor="#030712",
                    font=dict(color="#94a3b8", family="DM Sans"),
                    yaxis=dict(gridcolor="#1e293b", title="Premium Ret (%)"),
                    xaxis=dict(gridcolor="#1e293b"),
                    height=320, margin=dict(t=40, b=40),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Full table
                st.dataframe(
                    df.style.format({"Spot ($)": "{:.2f}", "Strike ($)": "{:.2f}", "Mid ($)": "{:.2f}",
                                     "Premium Ret (%)": "{:.2f}%", "Ann. Yield (%)": "{:.2f}%"}),
                    use_container_width=True, height=400
                )

                csv = df.to_csv(index=False).encode()
                st.download_button("⬇  Download CSV", csv, f"cc_scan_{exp_str}.csv", "text/csv")

# ════════════════════════════════════════════════════════════════
#  TAB 2 — BACKTEST
# ════════════════════════════════════════════════════════════════
with tab_backtest:
    st.markdown('<div class="section-title">Weekly ATM covered call backtest (Black-Scholes IV proxy)</div>', unsafe_allow_html=True)

    bc1, bc2, bc3, bc4 = st.columns(4)
    with bc1:
        bt_symbol = st.text_input("Ticker", "AAPL", key="bt_sym").upper()
    with bc2:
        bt_period = st.selectbox("History", ["2y", "5y", "10y", "max"], index=2)
    with bc3:
        bt_rfr = st.number_input("Risk-free rate (%)", value=2.0, step=0.5) / 100
    with bc4:
        bt_vol_win = st.number_input("Vol window (days)", value=21, min_value=5, max_value=63)

    run_bt = st.button("▶  RUN BACKTEST", key="run_bt")

    if run_bt and bt_symbol:
        with st.spinner(f"Downloading {bt_symbol} price history…"):
            px_raw = yf.download(bt_symbol, period=bt_period, interval="1d",
                                 auto_adjust=False, progress=False)
            if isinstance(px_raw.columns, pd.MultiIndex):
                px_raw.columns = ["_".join(c).strip("_") for c in px_raw.columns]
                close_col = [c for c in px_raw.columns if "Close" in c][0]
                px_raw = px_raw.rename(columns={close_col: "Close"})
            close = px_raw["Close"].dropna()
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]

        if close.empty or len(close) < 30:
            st.error("Not enough price data.")
        else:
            log_ret = np.log(close).diff().dropna()
            week_close = close.resample("W-FRI").last().dropna()

            rows, equity_curve = [], []
            equity = None

            for i in range(len(week_close) - 1):
                d0, d1 = week_close.index[i], week_close.index[i + 1]
                if d0 not in close.index or d1 not in close.index:
                    continue
                S0, S1 = float(close.loc[d0]), float(close.loc[d1])
                hist = log_ret[log_ret.index <= d0].values
                sigma = realized_vol(hist, int(bt_vol_win))
                if sigma is None or not math.isfinite(sigma):
                    continue
                K = nearest_strike(S0)
                T = 7 / 365
                prem = bs_call_price(S0, K, bt_rfr, sigma, T)
                stock_pnl = S1 - S0
                call_pnl = prem - max(S1 - K, 0)
                pnl = stock_pnl + call_pnl
                if equity is None:
                    equity = S0
                wret = pnl / equity
                equity += pnl
                equity_curve.append({"date": d1, "equity": equity, "ret": wret})
                rows.append({
                    "SellDate": d0.date(), "BuyDate": d1.date(),
                    "S0": round(S0, 2), "S1": round(S1, 2), "K": round(K, 2),
                    "Sigma": round(sigma, 4), "Premium": round(prem, 2),
                    "StockPnL": round(stock_pnl, 2), "CallPnL": round(call_pnl, 2),
                    "TotalPnL": round(pnl, 2), "WeeklyRet": round(wret * 100, 3),
                    "ExpiredOTM": 1 if S1 <= K else 0,
                })

            if not rows:
                st.error("Not enough data for backtest cycles.")
            else:
                wk = pd.DataFrame(rows)
                eq = pd.DataFrame(equity_curve).set_index("date")

                initial_eq = wk.iloc[0]["S0"]
                final_eq = equity
                weeks = len(wk)
                wins = int((wk["TotalPnL"] > 0).sum())
                win_rate = 100 * wins / weeks
                total_ret = 100 * (final_eq / initial_eq - 1)
                cagr = ((final_eq / initial_eq) ** (52 / weeks) - 1) * 100
                sharpe = (eq["ret"].mean() / eq["ret"].std()) * math.sqrt(52) if eq["ret"].std() > 0 else float("nan")
                max_dd = 100 * (eq["equity"] / eq["equity"].cummax() - 1).min()
                avg_prem_pct = 100 * (wk["Premium"] / wk["S0"]).mean()
                otm_pct = 100 * wk["ExpiredOTM"].mean()

                # Metrics
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Total Return", f"{total_ret:.1f}%")
                m2.metric("CAGR", f"{cagr:.1f}%")
                m3.metric("Sharpe", f"{sharpe:.2f}")
                m4.metric("Win Rate", f"{win_rate:.1f}%")
                m5.metric("Max Drawdown", f"{max_dd:.1f}%")
                m6.metric("% Expired OTM", f"{otm_pct:.1f}%")

                # Equity curve
                # Compare with buy-and-hold
                bh = close[close.index >= week_close.index[0]].resample("W-FRI").last().dropna()
                bh_norm = bh / bh.iloc[0] * initial_eq

                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=eq.index, y=eq["equity"], name="Covered Call",
                                          line=dict(color="#22c55e", width=2)))
                fig2.add_trace(go.Scatter(x=bh_norm.index, y=bh_norm.values, name="Buy & Hold",
                                          line=dict(color="#60a5fa", width=2, dash="dot")))
                fig2.update_layout(
                    title=f"{bt_symbol} — Equity Curve (Covered Call vs Buy & Hold)",
                    plot_bgcolor="#030712", paper_bgcolor="#030712",
                    font=dict(color="#94a3b8", family="DM Sans"),
                    legend=dict(bgcolor="rgba(0,0,0,0)"),
                    yaxis=dict(gridcolor="#1e293b", title="Equity ($)"),
                    xaxis=dict(gridcolor="#1e293b"),
                    height=380, margin=dict(t=50, b=40),
                )
                st.plotly_chart(fig2, use_container_width=True)

                # Weekly return distribution
                fig3 = px.histogram(wk, x="WeeklyRet", nbins=60,
                                    color_discrete_sequence=["#22c55e"],
                                    title="Weekly Return Distribution (%)")
                fig3.update_layout(plot_bgcolor="#030712", paper_bgcolor="#030712",
                                   font=dict(color="#94a3b8"), height=280,
                                   margin=dict(t=40, b=30))
                st.plotly_chart(fig3, use_container_width=True)

                with st.expander("📋  Trade-by-trade log"):
                    st.dataframe(wk, use_container_width=True, height=350)

                csv_bt = wk.to_csv(index=False).encode()
                st.download_button("⬇  Download Trade Log", csv_bt, f"{bt_symbol}_backtest.csv", "text/csv")

# ════════════════════════════════════════════════════════════════
#  TAB 3 — MONTE CARLO
# ════════════════════════════════════════════════════════════════
with tab_mc:
    st.markdown('<div class="section-title">Forward-looking Monte Carlo simulation (1-year weekly ATM covered call)</div>', unsafe_allow_html=True)

    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        mc_symbol = st.text_input("Ticker", "AAPL", key="mc_sym").upper()
    with mc2:
        mc_paths = st.slider("Scenarios", 500, 5000, 2000, step=500)
    with mc3:
        mc_rfr = st.number_input("Risk-free rate (%)", value=2.0, step=0.5, key="mc_rfr") / 100

    run_mc = st.button("▶  RUN SIMULATION", key="run_mc")

    if run_mc and mc_symbol:
        with st.spinner("Fetching market data…"):
            tkr = yf.Ticker(mc_symbol)
            spot = get_spot(mc_symbol)
            hist_px = tkr.history(period="3y")["Close"].dropna()
            rv = float(np.log(hist_px).diff().dropna().std() * np.sqrt(252)) if len(hist_px) > 30 else 0.25
            mu_hist = float(np.log(hist_px).diff().dropna().mean() * 252) if len(hist_px) > 30 else 0.0

            # Get ATM IV from nearest expiry
            sigma0 = rv
            try:
                exps = tkr.options
                if exps:
                    for e in exps:
                        if (pd.to_datetime(e) - pd.Timestamp.today()).days >= 7:
                            chain = tkr.option_chain(e).calls
                            chain = chain.dropna(subset=["strike", "impliedVolatility"])
                            chain["_dist"] = (chain["strike"] - spot).abs()
                            row = chain.sort_values("_dist").iloc[0]
                            iv0 = float(row["impliedVolatility"])
                            if np.isfinite(iv0) and iv0 > 0:
                                sigma0 = iv0
                            break
            except Exception:
                pass

        if not spot:
            st.error(f"Could not fetch price for {mc_symbol}")
        else:
            st.info(f"**{mc_symbol}** spot = ${spot:.2f} | Base IV = {sigma0:.1%} | Hist. vol = {rv:.1%} | μ = {mu_hist:.1%}/yr")

            np.random.seed(42)
            WEEKS = 52
            DT = 1 / 52
            vol_of_vol = 0.20

            def run_path():
                S = spot
                eq = spot
                sigma = sigma0
                for _ in range(WEEKS):
                    K = nearest_strike(S)
                    prem = bs_call_price(S, K, mc_rfr, sigma, DT)
                    z = np.random.normal()
                    S_next = S * math.exp((mu_hist - 0.5 * sigma ** 2) * DT + sigma * math.sqrt(DT) * z)
                    eq += (S_next - S) + (prem - max(S_next - K, 0))
                    S = S_next
                    sigma = max(0.0001, sigma0 * (1 + vol_of_vol * np.random.normal(scale=0.5)))
                return 100 * (eq / spot - 1)

            with st.spinner(f"Running {mc_paths:,} paths…"):
                rets = np.array([run_path() for _ in range(mc_paths)])

            p5, p25, p50, p75, p95 = np.percentile(rets, [5, 25, 50, 75, 95])
            prob_loss = 100 * (rets < 0).mean()

            mcc1, mcc2, mcc3, mcc4, mcc5 = st.columns(5)
            mcc1.metric("Median Return", f"{p50:.1f}%")
            mcc2.metric("5th Pctile", f"{p5:.1f}%")
            mcc3.metric("95th Pctile", f"{p95:.1f}%")
            mcc4.metric("Mean Return", f"{rets.mean():.1f}%")
            mcc5.metric("Prob. of Loss", f"{prob_loss:.1f}%")

            fig4 = go.Figure()
            fig4.add_trace(go.Histogram(x=rets, nbinsx=80, name="Scenarios",
                                         marker_color="#22c55e", opacity=0.7))
            for pct, val, col in [(5, p5, "#f87171"), (50, p50, "#fbbf24"), (95, p95, "#60a5fa")]:
                fig4.add_vline(x=val, line_dash="dash", line_color=col,
                               annotation_text=f"P{pct}: {val:.1f}%",
                               annotation_position="top")
            fig4.add_vline(x=0, line_color="#94a3b8", line_width=1)
            fig4.update_layout(
                title=f"{mc_symbol} — 1-Year Return Distribution ({mc_paths:,} scenarios)",
                plot_bgcolor="#030712", paper_bgcolor="#030712",
                font=dict(color="#94a3b8", family="DM Sans"),
                xaxis=dict(title="Annual Return (%)", gridcolor="#1e293b"),
                yaxis=dict(title="Frequency", gridcolor="#1e293b"),
                height=380, margin=dict(t=50, b=40), showlegend=False,
            )
            st.plotly_chart(fig4, use_container_width=True)

            # Fan chart — sample 200 paths
            with st.spinner("Building path fan chart…"):
                np.random.seed(99)
                N_FAN = 200
                path_ends = []
                for _ in range(N_FAN):
                    S, eq, sigma = spot, spot, sigma0
                    weekly = [eq]
                    for _ in range(WEEKS):
                        K = nearest_strike(S)
                        prem = bs_call_price(S, K, mc_rfr, sigma, DT)
                        z = np.random.normal()
                        S = S * math.exp((mu_hist - 0.5*sigma**2)*DT + sigma*math.sqrt(DT)*z)
                        eq += (S - (S / math.exp((mu_hist - 0.5*sigma**2)*DT + sigma*math.sqrt(DT)*z) if S != 0 else 0))
                        # simplified: track equity as cumulative cc pnl
                        eq = weekly[-1]
                        stock_pnl = S * math.exp((mu_hist - 0.5*sigma**2)*DT + sigma*math.sqrt(DT)*np.random.normal()) - S
                        eq += stock_pnl + prem - max(S + stock_pnl - K, 0)
                        weekly.append(eq)
                        sigma = max(0.0001, sigma0 * (1 + vol_of_vol * np.random.normal(scale=0.5)))
                    path_ends.append(weekly)

            weeks_axis = list(range(WEEKS + 1))
            fig5 = go.Figure()
            for path in path_ends:
                fig5.add_trace(go.Scatter(x=weeks_axis, y=path, mode="lines",
                                          line=dict(color="rgba(34,197,94,0.07)", width=1),
                                          showlegend=False))
            fig5.update_layout(
                title="Sample Path Fan",
                plot_bgcolor="#030712", paper_bgcolor="#030712",
                font=dict(color="#94a3b8"), height=300,
                xaxis=dict(title="Week", gridcolor="#1e293b"),
                yaxis=dict(title="Portfolio Value ($)", gridcolor="#1e293b"),
                margin=dict(t=40, b=30),
            )
            st.plotly_chart(fig5, use_container_width=True)

# ════════════════════════════════════════════════════════════════
#  TAB 4 — ROLL ADVISOR
# ════════════════════════════════════════════════════════════════
with tab_roll:
    st.markdown('<div class="section-title">Enter your current covered call position for a roll recommendation</div>', unsafe_allow_html=True)

    with st.form("roll_form"):
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            r_symbol = st.text_input("Ticker symbol", "AAPL").upper()
            r_shares = st.number_input("Shares held", value=100, step=100, min_value=1)
            r_cost_basis = st.number_input("Stock cost basis ($/share)", value=180.0, step=1.0)
        with rc2:
            r_sold_strike = st.number_input("Current call strike ($)", value=185.0, step=0.5)
            r_current_exp = st.date_input("Current expiration", value=date.today() + timedelta(days=21))
            r_premium_received = st.number_input("Premium received when sold ($/share)", value=2.50, step=0.05)
        with rc3:
            r_contracts = st.number_input("Contracts sold", value=1, min_value=1, step=1)
            r_target_ret = st.number_input("Your target annual return (%)", value=15.0, step=1.0)
            r_roll_weeks = st.selectbox("Preferred roll horizon", ["1 week", "2 weeks", "4 weeks", "8 weeks"], index=2)

        st.markdown("---")
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            r_rfr = st.number_input("Risk-free rate (%)", value=2.0, step=0.5) / 100
        with adv_col2:
            r_min_credit = st.number_input("Min net credit to roll ($, 0 = any)", value=0.10, step=0.05)

        submitted_roll = st.form_submit_button("▶  ANALYSE POSITION")

    if submitted_roll and r_symbol:
        with st.spinner(f"Fetching live data for {r_symbol}…"):
            spot = get_spot(r_symbol)
            expirations = get_expirations(r_symbol)
            earn_date_str = get_next_earnings(r_symbol)

            # Get current call's current market price (to buy back)
            current_exp_str = r_current_exp.strftime("%Y-%m-%d")
            calls_cur, _ = get_option_chain(r_symbol, current_exp_str) if current_exp_str in expirations else (None, None)
            buyback_price = None
            if calls_cur is not None:
                row_cur = pick_atm_row(calls_cur, r_sold_strike, tol=0.01) or pick_atm_row(calls_cur, spot)
                if row_cur is not None:
                    buyback_price = mid_price(row_cur.get("bid"), row_cur.get("ask"), row_cur.get("lastPrice"))

        if not spot:
            st.error(f"Could not fetch spot price for {r_symbol}.")
        else:
            days_to_exp = (r_current_exp - date.today()).days
            T_cur = max(days_to_exp, 0) / 365

            # Estimate current call value via BS if live data unavailable
            tkr_obj = yf.Ticker(r_symbol)
            hist_px = tkr_obj.history(period="1y")["Close"].dropna()
            rv_sigma = float(np.log(hist_px).diff().dropna().std() * np.sqrt(252)) if len(hist_px) > 20 else 0.25
            bs_estimate = bs_call_price(spot, r_sold_strike, r_rfr, rv_sigma, T_cur)
            if buyback_price is None or buyback_price <= 0:
                buyback_price = round(bs_estimate, 2)

            unrealized_call_pnl = r_premium_received - buyback_price  # positive = profit on short
            stock_pnl_unreal = spot - r_cost_basis
            total_pos_pnl = (stock_pnl_unreal + unrealized_call_pnl) * r_shares
            current_return_pct = 100 * unrealized_call_pnl / r_premium_received if r_premium_received > 0 else 0

            # ── Position Summary ──────────────────────────────────
            st.markdown("### 📍 Position Summary")
            ps1, ps2, ps3, ps4, ps5 = st.columns(5)
            ps1.metric("Current Spot", f"${spot:.2f}",
                        delta=f"{spot - r_cost_basis:+.2f} vs cost")
            ps2.metric("Buy-back Cost", f"${buyback_price:.2f}",
                        delta=f"${unrealized_call_pnl:+.2f} call P&L/sh")
            ps3.metric("Call P&L Captured", f"{current_return_pct:.1f}%")
            ps4.metric("Days to Exp", str(days_to_exp))
            ps5.metric("Total Position P&L", f"${total_pos_pnl:+.2f}",
                        delta="unrealized")

            if earn_date_str:
                earn_dt = pd.to_datetime(earn_date_str).date()
                if earn_dt <= r_current_exp:
                    st.markdown(f'<span class="earn-warn">⚠️ Earnings {earn_date_str} falls BEFORE current expiry</span>', unsafe_allow_html=True)

            # ── Roll Candidates ───────────────────────────────────
            roll_weeks_map = {"1 week": 7, "2 weeks": 14, "4 weeks": 28, "8 weeks": 56}
            target_dte = roll_weeks_map[r_roll_weeks]
            target_new_exp = date.today() + timedelta(days=target_dte)

            # Find closest available expiry to target
            def pick_expiry_near(exps, target):
                if not exps:
                    return None
                ts = pd.to_datetime(exps)
                target_ts = pd.Timestamp(target)
                future = [(e, t) for e, t in zip(exps, ts) if t.date() >= date.today()]
                if not future:
                    return None
                return min(future, key=lambda x: abs((x[1].date() - target).days))[0]

            new_exp_str = pick_expiry_near(expirations, target_new_exp)

            roll_candidates = []
            STRIKE_OFFSETS = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5]  # relative to current strike

            if new_exp_str:
                new_calls, _ = get_option_chain(r_symbol, new_exp_str)
                T_new = (pd.to_datetime(new_exp_str).date() - date.today()).days / 365

                if new_calls is not None and not new_calls.empty:
                    avail_strikes = sorted(new_calls["strike"].dropna().unique())

                    for offset in STRIKE_OFFSETS:
                        target_strike = r_sold_strike + offset
                        # Find nearest available
                        nearest = min(avail_strikes, key=lambda x: abs(x - target_strike))
                        if abs(nearest - target_strike) > 2:
                            continue

                        row = new_calls[new_calls["strike"] == nearest]
                        if row.empty:
                            continue
                        row = row.iloc[0]
                        new_prem = mid_price(row.get("bid"), row.get("ask"), row.get("lastPrice"))
                        if not new_prem or new_prem <= 0:
                            # BS estimate
                            iv = row.get("impliedVolatility", rv_sigma)
                            iv = float(iv) if pd.notna(iv) and iv > 0 else rv_sigma
                            new_prem = bs_call_price(spot, nearest, r_rfr, iv, T_new)

                        net_credit = new_prem - buyback_price
                        new_max_ret_pct = 100 * (r_premium_received + new_prem - buyback_price) / r_cost_basis
                        new_ann_ret = new_max_ret_pct * 365 / max((pd.to_datetime(new_exp_str).date() - date.today()).days, 1)
                        intrinsic = max(spot - nearest, 0)
                        be_price = r_cost_basis - r_premium_received - new_prem + buyback_price
                        earn_in_window = False
                        if earn_date_str:
                            earn_dt = pd.to_datetime(earn_date_str).date()
                            earn_in_window = earn_dt <= pd.to_datetime(new_exp_str).date()

                        delta = bs_call_delta(spot, nearest, r_rfr, rv_sigma, T_new)
                        theta = bs_call_theta(spot, nearest, r_rfr, rv_sigma, T_new)

                        roll_candidates.append({
                            "New Strike ($)": round(nearest, 2),
                            "New Expiry": new_exp_str,
                            "New Premium ($)": round(new_prem, 2),
                            "Net Credit ($)": round(net_credit, 2),
                            "Net Credit/Contract": round(net_credit * 100, 2),
                            "Cumul. Return (%)": round(new_max_ret_pct, 2),
                            "Ann. Return (%)": round(new_ann_ret, 2),
                            "Break-even ($)": round(be_price, 2),
                            "Δ Offset vs Current": int(offset),
                            "Delta": round(delta, 2),
                            "Daily Theta ($)": round(theta * 100, 2),
                            "Earn. in Window": "⚠️" if earn_in_window else "✓",
                        })

            # ── Recommendation Logic ───────────────────────────────
            theta_decay_pct = (r_premium_received - buyback_price) / r_premium_received * 100 if r_premium_received > 0 else 0
            itm = spot > r_sold_strike
            pct_captured = current_return_pct

            if days_to_exp <= 7 and pct_captured >= 70:
                rec = "roll"
                rec_reason = f"You've captured {pct_captured:.0f}% of premium with ≤7 days left — ideal time to roll forward and collect new premium."
            elif days_to_exp <= 3:
                rec = "roll"
                rec_reason = "Very close to expiry. Roll now to avoid pin-risk and generate next cycle premium."
            elif itm and spot > r_sold_strike * 1.03:
                rec = "roll"
                rec_reason = f"Stock is **ITM by {(spot/r_sold_strike-1)*100:.1f}%**. Consider rolling up & out to defend position or accept assignment."
            elif pct_captured >= 85:
                rec = "roll"
                rec_reason = f"{pct_captured:.0f}% of max profit captured. Lock it in and roll for the next cycle."
            elif days_to_exp > 21 and pct_captured < 30:
                rec = "hold"
                rec_reason = f"Still {days_to_exp} days left and only {pct_captured:.0f}% captured. Let theta decay work — hold current position."
            elif days_to_exp > 14 and not itm:
                rec = "hold"
                rec_reason = "Comfortable time value remaining and position is OTM. No action needed yet."
            else:
                rec = "roll"
                rec_reason = "Approaching expiry. Evaluate rolling to next cycle for continued yield."

            rec_class = "roll" if rec == "roll" else "hold"
            rec_icon = "🔄" if rec == "roll" else "✅"
            rec_label = "ROLL RECOMMENDED" if rec == "roll" else "HOLD — WAIT FOR MORE DECAY"

            st.markdown(f"""
            <div class="rec-box {rec_class}">
              <h3>{rec_icon} {rec_label}</h3>
              <p style="margin:0;color:#cbd5e1;font-size:0.9rem">{rec_reason}</p>
            </div>
            """, unsafe_allow_html=True)

            # ── Roll Option Table ──────────────────────────────────
            if roll_candidates:
                st.markdown(f"### 🎯 Roll Candidates  —  New Expiry: **{new_exp_str}**")

                df_roll = pd.DataFrame(roll_candidates).sort_values("Net Credit ($)", ascending=False)
                df_roll_display = df_roll[df_roll["Net Credit ($)"] >= r_min_credit] if r_min_credit > 0 else df_roll

                if df_roll_display.empty:
                    st.warning(f"No rolls meet the minimum net credit of ${r_min_credit:.2f}. Showing all candidates.")
                    df_roll_display = df_roll

                # Highlight best credit row
                best_idx = df_roll_display["Net Credit ($)"].idxmax()

                def highlight_best(row):
                    if row.name == best_idx:
                        return ["background-color: rgba(34,197,94,0.15)"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    df_roll_display.style
                        .apply(highlight_best, axis=1)
                        .format({
                            "New Strike ($)": "{:.2f}", "New Premium ($)": "{:.2f}",
                            "Net Credit ($)": "{:+.2f}", "Net Credit/Contract": "{:+.2f}",
                            "Cumul. Return (%)": "{:.2f}%", "Ann. Return (%)": "{:.2f}%",
                            "Break-even ($)": "{:.2f}", "Delta": "{:.2f}",
                            "Daily Theta ($)": "{:+.2f}",
                        })
                        ,
                    use_container_width=True, height=380
                )

                # Best recommendation callout
                best = df_roll_display.loc[best_idx]
                st.markdown(f"""
                <div style="background:rgba(34,197,94,0.06);border:1px solid rgba(34,197,94,0.3);
                            border-radius:12px;padding:16px 20px;margin-top:8px">
                  <div style="font-family:'Space Mono',monospace;font-size:0.75rem;color:#64748b;
                              text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px">
                    ✦ Best Roll Candidate
                  </div>
                  <div style="font-size:1rem;color:#e2e8f0">
                    Roll to <strong style="color:#22c55e">${best['New Strike ($)']:.2f} strike</strong>
                    expiring <strong style="color:#22c55e">{best['New Expiry']}</strong>
                    for a net credit of <strong style="color:#22c55e">${best['Net Credit ($)']:+.2f}/share
                    (${best['Net Credit/Contract']:+.2f}/contract)</strong>
                    → projected annual yield <strong style="color:#22c55e">{best['Ann. Return (%)']:.1f}%</strong>
                    {' | ⚠️ Earnings in window' if best['Earn. in Window'] == '⚠️' else ''}
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Return Impact Chart ────────────────────────────
                st.markdown("### 📈 Annual Return Impact by Strike")
                fig6 = go.Figure()
                fig6.add_trace(go.Bar(
                    x=df_roll_display["New Strike ($)"].astype(str),
                    y=df_roll_display["Ann. Return (%)"],
                    marker_color=[
                        "#22c55e" if n == best_idx else
                        ("#f87171" if v < 0 else "#60a5fa")
                        for n, v in zip(df_roll_display.index, df_roll_display["Ann. Return (%)"])
                    ],
                    text=df_roll_display["Ann. Return (%)"].apply(lambda x: f"{x:.1f}%"),
                    textposition="outside",
                ))
                fig6.add_hline(y=r_target_ret, line_dash="dash", line_color="#fbbf24",
                               annotation_text=f"Target {r_target_ret:.0f}%", annotation_position="right")
                fig6.update_layout(
                    xaxis_title="Strike ($)", yaxis_title="Projected Annual Return (%)",
                    plot_bgcolor="#030712", paper_bgcolor="#030712",
                    font=dict(color="#94a3b8", family="DM Sans"),
                    yaxis=dict(gridcolor="#1e293b"),
                    xaxis=dict(gridcolor="#1e293b"),
                    height=320, margin=dict(t=20, b=40),
                )
                st.plotly_chart(fig6, use_container_width=True)

                # ── Credit/Debit breakdown ─────────────────────────
                st.markdown("### 💰 Cash Flow Breakdown")
                cf1, cf2, cf3, cf4 = st.columns(4)
                cf1.metric("Buy-back cost", f"${buyback_price:.2f}/sh  (${buyback_price*100*r_contracts:,.2f})")
                cf2.metric("New premium collected", f"${best['New Premium ($)']:.2f}/sh  (${best['New Premium ($)']*100*r_contracts:,.2f})")
                net = best["Net Credit ($)"] * 100 * r_contracts
                cf3.metric("Net cash flow", f"${net:+,.2f}", delta="credit" if net >= 0 else "debit")
                cf4.metric("New break-even", f"${best['Break-even ($)']:.2f}/sh")

            else:
                st.warning(f"Could not fetch option chain for roll expiry ({new_exp_str}). Try a different roll horizon or check your ticker.")

            # ── Current position payoff diagram ───────────────────
            st.markdown("### 📐 Payoff at Expiry — Current vs Rolled")
            S_range = np.linspace(spot * 0.75, spot * 1.30, 300)

            # Current position payoff at expiry
            cur_payoff = np.array([
                (r_cost_basis + r_premium_received - r_cost_basis) +  # simplified
                (s - r_cost_basis) - max(s - r_sold_strike, 0) + r_premium_received
                for s in S_range
            ])

            fig7 = go.Figure()
            fig7.add_trace(go.Scatter(x=S_range, y=cur_payoff, name="Current Position",
                                       line=dict(color="#60a5fa", width=2)))

            if roll_candidates:
                best_strike = best["New Strike ($)"]
                best_prem_total = r_premium_received - buyback_price + best["New Premium ($)"]
                rolled_payoff = np.array([
                    (s - r_cost_basis) - max(s - best_strike, 0) + best_prem_total
                    for s in S_range
                ])
                fig7.add_trace(go.Scatter(x=S_range, y=rolled_payoff, name=f"Rolled to ${best_strike:.0f}",
                                           line=dict(color="#22c55e", width=2)))

            fig7.add_hline(y=0, line_color="#475569", line_width=1)
            fig7.add_vline(x=spot, line_dash="dot", line_color="#fbbf24",
                           annotation_text=f"Spot ${spot:.2f}", annotation_position="top right")
            fig7.update_layout(
                xaxis_title="Stock Price at Expiry ($)",
                yaxis_title="P&L per Share ($)",
                plot_bgcolor="#030712", paper_bgcolor="#030712",
                font=dict(color="#94a3b8", family="DM Sans"),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                yaxis=dict(gridcolor="#1e293b"),
                xaxis=dict(gridcolor="#1e293b"),
                height=340, margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig7, use_container_width=True)
