from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

NIFTY_50 = [
    "RELIANCE.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS", "SBIN.NS",
    "TCS.NS", "BAJFINANCE.NS", "LT.NS", "SUNPHARMA.NS", "KOTAKBANK.NS",
    "HINDUNILVR.NS", "INFY.NS", "AXISBANK.NS", "TITAN.NS", "ADANIPORTS.NS",
    "M&M.NS", "MARUTI.NS", "ETERNAL.NS", "HCLTECH.NS", "ITC.NS",
    "BSE.NS", "NTPC.NS", "ULTRACEMCO.NS", "BEL.NS", "TATASTEEL.NS",
    "HINDALCO.NS", "SHRIRAMFIN.NS", "JSWSTEEL.NS", "INDIGO.NS", "POWERGRID.NS",
    "GRASIM.NS", "BAJAJ-AUTO.NS", "TECHM.NS", "ASIANPAINT.NS", "EICHERMOT.NS",
    "TRENT.NS", "BAJAJFINSV.NS", "NESTLEIND.NS", "COALINDIA.NS", "APOLLOHOSP.NS",
    "ADANIENT.NS", "ONGC.NS", "SBILIFE.NS", "DRREDDY.NS", "CIPLA.NS",
    "MAXHEALTH.NS", "JIOFIN.NS", "TATACONSUM.NS", "HDFCLIFE.NS", "TMPV.NS",
]

NIFTY_NEXT_50 = [
    "ABB.NS", "ADANIENSOL.NS", "ADANIGREEN.NS", "AMBUJACEM.NS", "APOLLOHOSP.NS",
    "BAJAJHLDNG.NS", "BANKBARODA.NS", "BOSCHLTD.NS", "CANBK.NS", "CGPOWER.NS",
    "CHOLAFIN.NS", "DABUR.NS", "DLF.NS", "DMART.NS", "GAIL.NS",
    "GODREJCP.NS", "HAL.NS", "HAVELLS.NS", "HYUNDAI.NS", "ICICIPRULI.NS",
    "INDHOTEL.NS", "IOC.NS", "IRCTC.NS", "JINDALSTEL.NS", "LICI.NS",
    "LODHA.NS", "LTIM.NS", "MAZDOCK.NS", "NAUKRI.NS", "NHPC.NS",
    "NMDC.NS", "PFC.NS", "PIDILITIND.NS", "PNB.NS", "RECLTD.NS",
    "SBICARD.NS", "SHREECEM.NS", "SIEMENS.NS", "SOLARINDS.NS", "SUZLON.NS",
    "TATAPOWER.NS", "TORNTPHARM.NS", "TVSMOTOR.NS", "UNITDSPR.NS", "VBL.NS",
    "VEDL.NS", "ZYDUSLIFE.NS",
]

ALL_TIMEFRAMES = ["1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h"]

TIMEFRAME_MAP = {
    "1m": ("1m", None),
    "3m": ("1m", "3min"),
    "5m": ("5m", None),
    "10m": ("5m", "10min"),
    "15m": ("15m", None),
    "30m": ("30m", None),
    "1h": ("60m", None),
    "2h": ("60m", "2h"),
}


def _parse_timing_range(slot: str, custom_range: str, ist: ZoneInfo):
    if slot == "Last 60m":
        now_ist = datetime.now(ist)
        return ("dt", now_ist - timedelta(minutes=60), now_ist)
    raw = custom_range.strip() if slot == "Custom" else slot
    try:
        s_txt, e_txt = [p.strip() for p in raw.split("-", 1)]
        sh, sm = [int(x) for x in s_txt.split(":")]
        eh, em = [int(x) for x in e_txt.split(":")]
        return ("time", time(sh, sm), time(eh, em))
    except Exception:
        return ("time", time(9, 15), time(15, 30))


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlc(symbol: str, tf_label: str, period: str) -> pd.DataFrame:
    ist = ZoneInfo("Asia/Kolkata")
    yf_interval, resample_rule = TIMEFRAME_MAP[tf_label]
    effective_period = (
        "5d" if (yf_interval == "1m" and period not in ("1d", "5d")) else period
    )
    try:
        df = yf.download(
            symbol,
            period=effective_period,
            interval=yf_interval,
            progress=False,
            auto_adjust=False,
        )
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    if df.index.tzinfo is not None:
        df.index = df.index.tz_convert(ist)
    if resample_rule:
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        if "Volume" in df.columns:
            agg["Volume"] = "sum"
        df = (
            df.resample(resample_rule)
            .agg(agg)
            .dropna(subset=["Open", "High", "Low", "Close"])
        )
    return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _is_boring(row, max_body_ratio: float = 0.75) -> bool:
    rng = float(row["High"] - row["Low"])
    return rng > 0 and (abs(float(row["Close"] - row["Open"])) / rng) <= max_body_ratio


def _is_impulse(row, min_body_ratio: float, bullish: bool) -> bool:
    rng = float(row["High"] - row["Low"])
    if rng <= 0:
        return False
    body = abs(float(row["Close"] - row["Open"]))
    ok = (
        (float(row["Close"]) > float(row["Open"]))
        if bullish
        else (float(row["Close"]) < float(row["Open"]))
    )
    return ok and ((body / rng) >= min_body_ratio)


def _is_zone_fresh(
    df: pd.DataFrame, end_idx: int, zone_type: str, proximal: float
) -> bool:
    future = df.iloc[end_idx + 1 :]
    if future.empty:
        return True
    return (
        not bool((future["High"] >= proximal).any())
        if zone_type == "Supply"
        else not bool((future["Low"] <= proximal).any())
    )


def _match_timing(ts, timing_cfg) -> bool:
    if timing_cfg is None:
        return True
    mode, start_v, end_v = timing_cfg
    if mode == "dt":
        return True if ts.tzinfo is None else (start_v <= ts <= end_v)
    if not hasattr(ts, "time"):
        return True
    cur_t = ts.time()
    return (
        (start_v <= cur_t <= end_v)
        if start_v <= end_v
        else ((cur_t >= start_v) or (cur_t <= end_v))
    )


def _eval_leg_out(
    df: pd.DataFrame,
    start_idx: int,
    leg_len: int,
    base_h: float,
    base_l: float,
    base_rng: float,
    cur_atr: float,
    impulse_body_ratio: float,
    legout_to_base_mult: float,
    min_leg_atr_mult: float,
):
    end_idx = start_idx + leg_len - 1
    if end_idx >= len(df) - 1:
        return None
    seg = df.iloc[start_idx : end_idx + 1]

    if leg_len == 1:
        row = seg.iloc[0]
        lo_rng = float(row["High"] - row["Low"])
        lo_close = float(row["Close"])
        if lo_rng < (legout_to_base_mult * base_rng) or lo_rng < (
            min_leg_atr_mult * cur_atr
        ):
            return None
        if _is_impulse(row, impulse_body_ratio, True) and lo_close > base_h:
            return (True, lo_rng, end_idx, lo_close)
        if _is_impulse(row, impulse_body_ratio, False) and lo_close < base_l:
            return (False, lo_rng, end_idx, lo_close)
        return None

    lo_high = float(seg["High"].max())
    lo_low = float(seg["Low"].min())
    lo_rng = lo_high - lo_low
    open_first = float(seg.iloc[0]["Open"])
    close_last = float(seg.iloc[-1]["Close"])
    net_move = abs(close_last - open_first)

    if lo_rng < (legout_to_base_mult * base_rng) or lo_rng < (
        min_leg_atr_mult * cur_atr
    ):
        return None
    if (net_move / lo_rng) < 0.55:
        return None

    bull_candles = sum(
        1 for _, r in seg.iterrows() if float(r["Close"]) > float(r["Open"])
    )
    bear_candles = sum(
        1 for _, r in seg.iterrows() if float(r["Close"]) < float(r["Open"])
    )

    if close_last > open_first and close_last > base_h and bull_candles >= 2:
        max_opp = (
            max(
                (float(r["High"]) - float(r["Low"]))
                for _, r in seg.iterrows()
                if float(r["Close"]) < float(r["Open"])
            )
            if bear_candles > 0
            else 0.0
        )
        if max_opp <= 0.85 * cur_atr:
            return (True, lo_rng, end_idx, close_last)

    if close_last < open_first and close_last < base_l and bear_candles >= 2:
        max_opp = (
            max(
                (float(r["High"]) - float(r["Low"]))
                for _, r in seg.iterrows()
                if float(r["Close"]) > float(r["Open"])
            )
            if bull_candles > 0
            else 0.0
        )
        if max_opp <= 0.85 * cur_atr:
            return (False, lo_rng, end_idx, close_last)

    return None


def detect_ravi_kumar_zones(
    df: pd.DataFrame,
    leg_out_mode: str = "Both",
    base_max_candles: int = 3,
    boring_body_ratio: float = 0.75,
    impulse_body_ratio: float = 0.65,
    legin_to_base_mult: float = 1.6,
    legin_atr_mult: float = 1.0,
    legout_to_base_mult: float = 2.3,
    min_leg_atr_mult: float = 1.4,
    li_vs_lo_min: float = 0.45,
    base_vs_li_max: float = 0.50,
    fresh_only: bool = True,
    lookback_candles: int = 180,
    timing_cfg=None,
) -> list[dict]:
    zones = []
    if df is None or len(df) < 25:
        return zones

    atr = compute_atr(df, 14)
    start_i = max(16, len(df) - lookback_candles)
    leg_lens = (
        [1]
        if leg_out_mode == "1-Candle"
        else [3]
        if leg_out_mode == "3-Candle"
        else [1, 3]
    )

    for leg_out_idx in range(start_i, len(df) - 1):
        ts = df.index[leg_out_idx]
        if not _match_timing(ts, timing_cfg):
            continue
        cur_atr = (
            float(atr.iloc[leg_out_idx])
            if pd.notna(atr.iloc[leg_out_idx])
            else 0.0
        )
        if cur_atr <= 0:
            continue

        for base_len in range(1, base_max_candles + 1):
            base_start = leg_out_idx - base_len
            base_end = leg_out_idx - 1
            leg_in_idx = base_start - 1
            if leg_in_idx < 1:
                continue

            base_df = df.iloc[base_start : base_end + 1]
            if not all(
                _is_boring(r, boring_body_ratio) for _, r in base_df.iterrows()
            ):
                continue

            base_h = float(base_df["High"].max())
            base_l = float(base_df["Low"].min())
            base_rng = base_h - base_l
            if base_rng <= 0:
                continue

            leg_in = df.iloc[leg_in_idx]
            li_rng = float(leg_in["High"] - leg_in["Low"])
            li_body = abs(float(leg_in["Close"] - leg_in["Open"]))
            if li_rng <= 0 or li_body <= 0:
                continue

            if base_rng >= (base_vs_li_max * li_rng):
                continue
            if not all(
                abs(float(r["Close"] - r["Open"])) < (base_vs_li_max * li_rng)
                for _, r in base_df.iterrows()
            ):
                continue

            if li_rng < (legin_atr_mult * cur_atr) or li_rng < (
                legin_to_base_mult * base_rng
            ):
                continue
            if (li_body / li_rng) < (impulse_body_ratio * 0.90):
                continue

            li_bull = _is_impulse(leg_in, impulse_body_ratio * 0.90, True)
            li_bear = _is_impulse(leg_in, impulse_body_ratio * 0.90, False)
            if not (li_bull or li_bear):
                continue

            for leg_len in leg_lens:
                req_mult = (
                    legout_to_base_mult * 1.15
                    if leg_len == 3
                    else legout_to_base_mult
                )
                req_atr = (
                    min_leg_atr_mult * 1.25
                    if leg_len == 3
                    else min_leg_atr_mult
                )
                lo_eval = _eval_leg_out(
                    df=df,
                    start_idx=leg_out_idx,
                    leg_len=leg_len,
                    base_h=base_h,
                    base_l=base_l,
                    base_rng=base_rng,
                    cur_atr=cur_atr,
                    impulse_body_ratio=impulse_body_ratio,
                    legout_to_base_mult=req_mult,
                    min_leg_atr_mult=req_atr,
                )
                if lo_eval is None:
                    continue

                lo_bull, lo_rng, lo_end_idx, _ = lo_eval
                if (li_rng / lo_rng) < li_vs_lo_min:
                    continue

                pattern = zone_type = proximal = distal = None
                if li_bull and not lo_bull:
                    pattern, zone_type = "RBD", "Supply"
                    proximal = max(
                        float(base_df.iloc[-1]["Open"]),
                        float(base_df.iloc[-1]["Close"]),
                    )
                    distal = max(base_h, float(leg_in["High"]))
                elif li_bear and lo_bull:
                    pattern, zone_type = "DBR", "Demand"
                    proximal = min(
                        float(base_df.iloc[-1]["Open"]),
                        float(base_df.iloc[-1]["Close"]),
                    )
                    distal = min(base_l, float(leg_in["Low"]))
                elif li_bear and not lo_bull:
                    pattern, zone_type = "DBD", "Supply"
                    proximal, distal = base_h, max(base_h, float(leg_in["High"]))
                elif li_bull and lo_bull:
                    pattern, zone_type = "RBR", "Demand"
                    proximal, distal = base_l, min(base_l, float(leg_in["Low"]))

                if pattern is None or abs(distal - proximal) <= 0:
                    continue

                is_fresh = _is_zone_fresh(df, lo_end_idx, zone_type, proximal)
                if fresh_only and not is_fresh:
                    continue

                ts_str = (
                    ts.strftime("%Y-%m-%d %H:%M")
                    if hasattr(ts, "strftime")
                    else str(ts)
                )
                strength = round(
                    (li_rng / cur_atr)
                    + (lo_rng / cur_atr)
                    + (li_rng / base_rng)
                    + (lo_rng / base_rng),
                    2,
                )
                zones.append({
                    "time": ts_str,
                    "leg_mode": f"{leg_len}L",
                    "leg_in_idx": leg_in_idx,
                    "base_start_idx": base_start,
                    "base_end_idx": base_end,
                    "leg_out_idx": leg_out_idx,
                    "leg_out_end_idx": lo_end_idx,
                    "type": zone_type,
                    "pattern": pattern,
                    "base": base_len,
                    "proximal": round(float(proximal), 2),
                    "distal": round(float(distal), 2),
                    "li_atr": round(float(li_rng / cur_atr), 2),
                    "lo_atr": round(float(lo_rng / cur_atr), 2),
                    "lo_vs_li": round(float(lo_rng / li_rng), 2),
                    "base_vs_li": round(float(base_rng / li_rng), 2),
                    "strength": strength,
                    "fresh": "Yes" if is_fresh else "Tested",
                })

    zones.sort(key=lambda x: x["strength"], reverse=True)
    return zones


def build_pattern_chart(
    df: pd.DataFrame, sym: str, tf: str, zone: dict, zoom_tight: bool = True
) -> go.Figure:
    pad_before = 12 if zoom_tight else 28
    pad_after = 12 if zoom_tight else 35
    win_start = max(0, zone["leg_in_idx"] - pad_before)
    win_end = min(len(df), zone["leg_out_end_idx"] + pad_after + 1)
    sub = df.iloc[win_start:win_end].copy()
    x_labels = [
        t.strftime("%d %b %H:%M") if hasattr(t, "strftime") else str(t)
        for t in sub.index
    ]

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=x_labels,
                open=sub["Open"],
                high=sub["High"],
                low=sub["Low"],
                close=sub["Close"],
                increasing_line_color="#16a34a",
                increasing_fillcolor="#22c55e",
                decreasing_line_color="#dc2626",
                decreasing_fillcolor="#ef4444",
                name=sym,
            )
        ]
    )

    li_pos = zone["leg_in_idx"] - win_start
    bs_pos = zone["base_start_idx"] - win_start
    be_pos = zone["base_end_idx"] - win_start
    lo_pos = zone["leg_out_idx"] - win_start
    lo_end_pos = zone["leg_out_end_idx"] - win_start
    last_pos = len(x_labels) - 1

    y_top = max(zone["proximal"], zone["distal"])
    y_bot = min(zone["proximal"], zone["distal"])
    is_demand = zone["type"] == "Demand"
    line_col = "#22c55e" if is_demand else "#ef4444"
    fill = "rgba(34,197,94,0.22)" if is_demand else "rgba(239,68,68,0.22)"

    # Base highlight (amber)
    fig.add_shape(
        type="rect",
        x0=bs_pos - 0.45,
        x1=be_pos + 0.45,
        y0=y_bot,
        y1=y_top,
        fillcolor="rgba(250,204,21,0.24)",
        line=dict(color="#eab308", width=1.4),
    )
    # Zone projection (Demand/Supply)
    fig.add_shape(
        type="rect",
        x0=bs_pos - 0.45,
        x1=last_pos,
        y0=y_bot,
        y1=y_top,
        fillcolor=fill,
        line=dict(color=line_col, width=2),
    )
    # 1L / 3L Leg-Out highlight
    lo_seg_bot = float(sub.iloc[lo_pos : lo_end_pos + 1]["Low"].min())
    lo_seg_top = float(sub.iloc[lo_pos : lo_end_pos + 1]["High"].max())
    fig.add_shape(
        type="rect",
        x0=lo_pos - 0.45,
        x1=lo_end_pos + 0.45,
        y0=lo_seg_bot,
        y1=lo_seg_top,
        fillcolor="rgba(249,115,22,0.12)",
        line=dict(color="#f97316", width=1.5, dash="dot"),
    )

    fig.add_hline(
        y=zone["proximal"],
        line_dash="dash",
        line_color="#f59e0b",
        line_width=1.5,
        annotation_text=f"Prox {zone['proximal']}",
        annotation_position="top left",
    )
    fig.add_hline(
        y=zone["distal"],
        line_dash="dot",
        line_color=line_col,
        line_width=1.5,
        annotation_text=f"Dist {zone['distal']}",
        annotation_position="bottom left",
    )

    li_y = (
        float(sub.iloc[li_pos]["High"])
        if is_demand
        else float(sub.iloc[li_pos]["Low"])
    )
    lo_y = lo_seg_top if is_demand else lo_seg_bot

    fig.add_annotation(
        x=x_labels[li_pos],
        y=li_y,
        text=f"LI {zone['li_atr']}x",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#38bdf8",
        font=dict(size=11, color="#e0f2fe"),
        bgcolor="rgba(15,23,42,0.85)",
        yshift=26 if is_demand else -28,
    )
    fig.add_annotation(
        x=x_labels[lo_end_pos],
        y=lo_y,
        text=f"{zone['leg_mode']} LO {zone['lo_atr']}x",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#f97316",
        font=dict(size=11, color="#ffedd5"),
        bgcolor="rgba(15,23,42,0.85)",
        yshift=38 if is_demand else -40,
    )

    pat_slice = sub.iloc[max(0, li_pos - 2) : min(len(sub), lo_end_pos + 4)]
    y_min = min(float(pat_slice["Low"].min()), y_bot)
    y_max = max(float(pat_slice["High"].max()), y_top)
    margin = max((y_max - y_min) * 0.18, 0.5)

    fig.update_layout(
        title=(
            f"{sym} [{tf}] — {zone['pattern']} ({zone['type']}) | {zone['leg_mode']}"
            f" | Base ({zone['base']}) | S:{zone['strength']}"
        ),
        xaxis_rangeslider_visible=False,
        yaxis=dict(range=[y_min - margin, y_max + margin]),
        height=540,
        template="plotly_dark",
        margin=dict(l=15, r=15, t=60, b=20),
    )
    return fig


st.set_page_config(page_title="NSE S&D 1L/3L Scanner", layout="wide")
st.title("NSE Supply & Demand — 1L & 3L Leg-Out Scanner")

IST = ZoneInfo("Asia/Kolkata")
st.caption(f"IST: {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}")

preset = st.selectbox(
    "Index Preset",
    ["Nifty 50", "Nifty Next 50", "Both (Nifty 50 + Next 50)", "Custom"],
)
default_syms = (
    NIFTY_50
    if preset == "Nifty 50"
    else NIFTY_NEXT_50
    if preset == "Nifty Next 50"
    else list(dict.fromkeys(NIFTY_50 + NIFTY_NEXT_50))
    if preset == "Both (Nifty 50 + Next 50)"
    else NIFTY_50[:10]
)
symbols_raw = st.text_area("Symbols (.NS)", "\n".join(default_syms), height=120)

m_col, tf_chk, tf_multi = st.columns([1.2, 1.0, 2.2])
leg_out_mode = m_col.selectbox("Leg-Out Mode", ["Both", "3-Candle", "1-Candle"])
all_timeframes = tf_chk.checkbox("All Timeframes", value=False)
selected_tfs = tf_multi.multiselect(
    "Timeframes", ALL_TIMEFRAMES, default=["15m", "1h"], disabled=all_timeframes
)
active_tfs = ALL_TIMEFRAMES if all_timeframes else selected_tfs

c1, c2, c3 = st.columns(3)
period = c1.selectbox("Period", ["5d", "1mo", "3mo", "6mo"], index=1)
lookback =
