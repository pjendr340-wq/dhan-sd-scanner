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
