import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Dhan SD Scanner (1L / 3L)",
    page_icon="📊",
    layout="wide",
)

IST_OFFSET = datetime.timedelta(hours=5, minutes=30)

NIFTY_50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY", "ITC",
    "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "NESTLEIND", "NTPC", "ONGC", "POWERGRID",
    "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA",
    "TCS", "TATACONSUM", "TECHM", "TITAN", "TRENT",
    "ULTRACEMCO", "WIPRO",
]

NIFTY_NEXT_50 = [
    "ABB", "AMBUJACEM", "BANKBARODA", "BOSCHLTD", "BPCL",
    "BRITANNIA", "CGPOWER", "CHOLAFIN", "COLPAL", "DLF",
    "DMART", "GAIL", "GODREJCP", "HAL", "HAVELLS",
    "HINDZINC", "ICICIPRULI", "INDHOTEL", "IOC", "IRCTC",
    "JINDALSTEL", "LICI", "LODHA", "LTIM", "MARICO",
    "MAXHEALTH", "MAZDOCK", "NAUKRI", "NHPC", "PIDILITIND",
    "PNB", "RECLTD", "SBICARD", "SIEMENS", "SOLARINDS",
    "SRF", "SUZLON", "TORNTPHARM", "TVSMOTOR", "UNITDSPR",
    "VBL", "VEDL", "ZOMATO",
]


def _to_ist_labels(index: pd.DatetimeIndex, interval: str) -> list[str]:
    idx = pd.DatetimeIndex(index)
    if idx.tzinfo is None:
        idx = idx.tz_localize("UTC")
    idx_ist = idx.tz_convert("Asia/Kolkata")
    if interval in ("1d", "1wk"):
        return [d.strftime("%d %b") for d in idx_ist]
    return [d.strftime("%d %b %H:%M") for d in idx_ist]


@st.cache_data(ttl=180, show_spinner=False)
def fetch_ohlc(symbol: str, interval: str, period: str) -> pd.DataFrame:
    ticker = symbol if symbol.endswith(".NS") else f"{symbol}.NS"
    df = yf.download(
        tickers=ticker,
        interval=interval,
        period=period,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).capitalize() for c in df.columns})
    req = ["Open", "High", "Low", "Close"]
    if not all(c in df.columns for c in req):
        return pd.DataFrame()
    df = df[req + (["Volume"] if "Volume" in df.columns else [])].dropna(subset=req)
    return df.copy()


def _compute_tr_atr(df: pd.DataFrame, atr_len: int = 14) -> tuple[np.ndarray, np.ndarray]:
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    atr = pd.Series(tr).rolling(atr_len, min_periods=1).mean().to_numpy(dtype=float)
    return tr, atr


def detect_sd_zones(
    df: pd.DataFrame,
    lookback: int = 120,
    leg_mode: str = "Both",
    li_vs_lo_min: float = 0.45,
    base_vs_li_max: float = 0.50,
    boring_body_ratio: float = 0.75,
    require_fresh: bool = True,
    use_atr_filter: bool = True,
) -> list[dict]:
    if len(df) < 12:
        return []

    sub = df.tail(min(len(df), lookback + 10)).copy().reset_index(drop=True)
    n = len(sub)
    open_p = sub["Open"].to_numpy(dtype=float)
    high_p = sub["High"].to_numpy(dtype=float)
    low_p = sub["Low"].to_numpy(dtype=float)
    close_p = sub["Close"].to_numpy(dtype=float)

    rng = np.maximum(high_p - low_p, 1e-9)
    body = np.abs(close_p - open_p)
    tr, atr = _compute_tr_atr(sub, 14)

    lo_lengths = [1, 3] if leg_mode == "Both" else ([1] if leg_mode == "1L" else [3])
    zones: list[dict] = []

    for lo_len in lo_lengths:
        for b_start in range(2, n - lo_len - 1):
            b_end = b_start
            li_idx = b_start - 1
            lo_start = b_end + 1
            lo_end = lo_start + lo_len - 1

            li_rng = rng[li_idx]
            lo_rng = float(np.max(rng[lo_start : lo_end + 1]))
            base_rng = float(np.max(rng[b_start : b_end + 1]))

            if not (lo_rng >= li_rng):
                continue
            if (li_rng / lo_rng) < li_vs_lo_min:
                continue
            if (base_rng / li_rng) > base_vs_li_max:
                continue
            if (body[b_start] / rng[b_start]) > boring_body_ratio:
                continue

            if use_atr_filter:
                ref_atr = max(atr[lo_end], 1e-9)
                if (lo_rng / ref_atr) < 0.85:
                    continue

            li_dir = "UP" if close_p[li_idx] >= open_p[li_idx] else "DN"
            lo_dir = "UP" if close_p[lo_end] >= close_p[lo_start - 1] else "DN"

            if li_dir == "UP" and lo_dir == "UP":
                z_type, pattern = "DEMAND", "RBR"
            elif li_dir == "DN" and lo_dir == "UP":
                z_type, pattern = "DEMAND", "DBR"
            elif li_dir == "DN" and lo_dir == "DN":
                z_type, pattern = "SUPPLY", "DBD"
            elif li_dir == "UP" and lo_dir == "DN":
                z_type, pattern = "SUPPLY", "RBD"
            else:
                continue

            base_hi = float(np.max(high_p[b_start : b_end + 1]))
            base_lo = float(np.min(low_p[b_start : b_end + 1]))

            if z_type == "DEMAND":
                proximal = base_hi
                distal = min(base_lo, float(np.min(low_p[li_idx : lo_end + 1])))
            else:
                proximal = base_lo
                distal = max(base_hi, float(np.max(high_p[li_idx : lo_end + 1])))

            tested = False
            for k in range(lo_end + 1, n):
                if z_type == "DEMAND" and low_p[k] <= proximal:
                    tested = True
                    break
                if z_type == "SUPPLY" and high_p[k] >= proximal:
                    tested = True
                    break

            if require_fresh and tested:
                continue

            zones.append({
                "type": z_type,
                "pattern": pattern,
                "lo_len": lo_len,
                "li_idx": li_idx,
                "base_idx": b_start,
                "lo_start": lo_start,
                "lo_end": lo_end,
                "base_hi": base_hi,
                "base_lo": base_lo,
                "proximal": proximal,
                "distal": distal,
                "fresh": not tested,
                "strength": round(lo_rng / max(tr[b_start], 1e-9), 2),
            })

    return zones
def build_chart(
    df: pd.DataFrame,
    zones: list[dict],
    symbol: str,
    interval: str,
    show_boxes: bool = True,
) -> go.Figure:
    sub = df.tail(min(len(df), 150)).copy()
    offset = len(df) - len(sub)
    labels = _to_ist_labels(sub.index, interval)
    x_idx = list(range(len(sub)))

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=x_idx,
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            name=symbol,
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
            increasing_fillcolor="#22c55e",
            decreasing_fillcolor="#ef4444",
            whiskerwidth=0.4,
        )
    )

    visible_zones = [z for z in zones if z["lo_end"] >= offset][-12:]
    annotations = []

    for z in visible_zones:
        li_x = z["li_idx"] - offset
        b_x = z["base_idx"] - offset
        lo_s_x = z["lo_start"] - offset
        lo_e_x = z["lo_end"] - offset
        end_x = len(sub) - 1

        is_demand = z["type"] == "DEMAND"
        zone_color = "rgba(34, 197, 94, 0.16)" if is_demand else "rgba(239, 68, 68, 0.16)"
        prox_color = "#15803d" if is_demand else "#b91c1c"
        dist_color = "#4ade80" if is_demand else "#f87171"
        leg_color = "rgba(37, 99, 235, 0.22)" if z["lo_len"] == 1 else "rgba(147, 51, 234, 0.22)"

        if show_boxes:
            fig.add_shape(
                type="rect",
                x0=b_x - 0.45,
                x1=b_x + 0.45,
                y0=z["base_lo"],
                y1=z["base_hi"],
                fillcolor="rgba(245, 158, 11, 0.35)",
                line=dict(color="#d97706", width=1.2),
                layer="below",
            )

            fig.add_shape(
                type="rect",
                x0=lo_s_x - 0.45,
                x1=lo_e_x + 0.45,
                y0=min(z["proximal"], z["distal"]),
                y1=max(z["proximal"], z["distal"]),
                fillcolor=leg_color,
                line=dict(width=0),
                layer="below",
            )

            fig.add_shape(
                type="rect",
                x0=b_x,
                x1=end_x,
                y0=min(z["proximal"], z["distal"]),
                y1=max(z["proximal"], z["distal"]),
                fillcolor=zone_color,
                line=dict(width=0),
                layer="below",
            )

        fig.add_shape(
            type="line",
            x0=b_x,
            x1=end_x,
            y0=z["proximal"],
            y1=z["proximal"],
            line=dict(color=prox_color, width=1.6, dash="solid"),
        )

        fig.add_shape(
            type="line",
            x0=b_x,
            x1=end_x,
            y0=z["distal"],
            y1=z["distal"],
            line=dict(color=dist_color, width=1.2, dash="dot"),
        )

        tag = f"{z['pattern']} {z['lo_len']}L"
        annotations.append(
            dict(
                x=b_x,
                y=z["proximal"],
                text=tag,
                showarrow=False,
                yshift=12 if is_demand else -14,
                font=dict(size=10, color=prox_color),
                bgcolor="rgba(255,255,255,0.8)",
            )
        )

        if 0 <= li_x < len(sub):
            annotations.append(
                dict(
                    x=li_x,
                    y=sub["High"].iloc[li_x] if is_demand else sub["Low"].iloc[li_x],
                    text="LI",
                    showarrow=False,
                    yshift=10 if is_demand else -12,
                    font=dict(size=9, color="#334155"),
                )
            )

    tick_step = max(1, len(sub) // 8)
    tick_vals = x_idx[::tick_step]
    tick_text = [labels[i] for i in tick_vals]

    fig.update_layout(
        title=f"{symbol}.NS ({interval}) — Fresh Supply & Demand Zones",
        xaxis=dict(
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_text,
            rangeslider=dict(visible=False),
            type="linear",
        ),
        yaxis=dict(side="right"),
        annotations=annotations,
        height=520,
        margin=dict(l=8, r=56, t=44, b=36),
        template="plotly_white",
        showlegend=False,
    )
    return fig


def main() -> None:
    st.title("📊 Dhan SD Scanner (1L / 3L)")
    st.caption("Dr. Ravi R. Kumar Supply & Demand Rules • Mobile Plotly View")

    with st.sidebar:
        st.header("Scan Settings")
        preset = st.selectbox("Index Preset", ["Nifty 50", "Nifty Next 50", "Custom"])
        pool = NIFTY_50 if preset == "Nifty 50" else NIFTY_NEXT_50
        if preset == "Custom":
            symbol = st.text_input("NSE Symbol", value="RELIANCE").strip().upper()
        else:
            symbol = st.selectbox("NSE Symbol", pool, index=0)

        interval = st.selectbox("Timeframe", ["5m", "15m", "30m", "1h", "1d"], index=1)
        period_map = {
            "5m": ["5d", "1mo"],
            "15m": ["1mo", "60d"],
            "30m": ["1mo", "60d"],
            "1h": ["3mo", "6mo", "1y"],
            "1d": ["6mo", "1y", "2y"],
        }
        period = st.selectbox("Lookback Period", period_map[interval], index=0)

        leg_mode = st.radio("Leg-Out Mode", ["Both", "1L", "3L"], horizontal=True)
        lookback = st.slider("Zone Candles", min_value=60, max_value=240, value=120, step=20)

        st.subheader("Rule Ratios")
        li_vs_lo_min = st.slider("LI / LO Min", 0.25, 0.90, 0.45, 0.05)
        base_vs_li_max = st.slider("Base / LI Max", 0.20, 0.85, 0.50, 0.05)
        boring_body_ratio = st.slider("Base Body Max", 0.40, 1.00, 0.75, 0.05)

        require_fresh = st.checkbox("Only Fresh (Untested)", value=True)
        use_atr_filter = st.checkbox("ATR Impulse Filter", value=True)
        show_boxes = st.checkbox("Show Zone & Base Boxes", value=True)

        scan_btn = st.button("Scan Now", type="primary", use_container_width=True)

    if not symbol:
        st.warning("कृपया NSE सिम्बॉल टाका.")
        return

    with st.spinner(f"{symbol}.NS ({interval}) डेटा लोड होत आहे..."):
        df = fetch_ohlc(symbol, interval, period)

    if df.empty:
        st.error("डेटा मिळाला नाही. Timeframe किंवा Period बदलून पुन्हा प्रयत्न करा.")
        return

    zones = detect_sd_zones(
        df=df,
        lookback=lookback,
        leg_mode=leg_mode,
        li_vs_lo_min=li_vs_lo_min,
        base_vs_li_max=base_vs_li_max,
        boring_body_ratio=boring_body_ratio,
        require_fresh=require_fresh,
        use_atr_filter=use_atr_filter,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Last Close", f"{df['Close'].iloc[-1]:.2f}")
    c2.metric("Zones Found", len(zones))
    c3.metric("1L / 3L", f"{sum(1 for z in zones if z['lo_len']==1)} / {sum(1 for z in zones if z['lo_len']==3)}")

    fig = build_chart(df, zones, symbol, interval, show_boxes=show_boxes)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    if zones:
        rows = [
            {
                "Type": z["type"],
                "Pattern": f"{z['pattern']} ({z['lo_len']}L)",
                "Proximal": round(z["proximal"], 2),
                "Distal": round(z["distal"], 2),
                "Strength": z["strength"],
                "Fresh": "Yes" if z["fresh"] else "No",
            }
            for z in reversed(zones[-15:])
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("सध्याच्या सेटिंग्जमध्ये Fresh झोन सापडले नाहीत. Rule Ratios किंवा Period थोडे सैल करून पहा.")


if __name__ == "__main__":
    main()
