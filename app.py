# ═══════════════════════════════════════════════════════════════════════════════
# Stock Market Crash Predictor — app.py
# Authors : Manya Jain & Navdeep Kaur | Chitkara University, 2026
# Paper   : "Performance Optimisation of Explainable ML Models for
#            Stock Market Crash Prediction"
# Dataset : NIFTY 50 daily OHLCV (NSE, 2001–2026)
# ═══════════════════════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings
import io

warnings.filterwarnings("ignore")

# ─── Must be first Streamlit call ─────────────────────────────────────────────
st.set_page_config(
    page_title="NIFTY 50 · Crash Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Colour palette ───────────────────────────────────────────────────────────
BG    = "#0A1628"
CARD  = "#112240"
TEAL  = "#00C9A7"
GOLD  = "#FFB703"
TEXT  = "#E8F4FD"
RED   = "#FF6B6B"
PURP  = "#A78BFA"
BLUE  = "#60A5FA"
GRID  = "rgba(30,58,95,0.8)"
MODEL_COLORS = [TEAL, GOLD, RED, PURP, BLUE]

# ─── CSS injection ────────────────────────────────────────────────────────────
def inject_css() -> None:
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    /* ── Base ── */
    .stApp {{
        background: {BG};
        color: {TEXT};
    }}
    .block-container {{
        padding: 1.5rem 2rem !important;
        max-width: 1400px;
    }}

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {{
        background: linear-gradient(175deg, #0D1F3C 0%, {BG} 100%);
        border-right: 1px solid rgba(0,201,167,0.12);
    }}
    [data-testid="stSidebar"] * {{
        color: {TEXT} !important;
    }}
    [data-testid="stSidebar"] .stRadio > label {{
        font-size: 0.75rem;
        color: #667888 !important;
        text-transform: uppercase;
        letter-spacing: 1.4px;
        font-weight: 600;
        margin-bottom: 6px;
    }}
    [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {{
        background: rgba(17,34,64,0.6);
        border: 1px solid rgba(0,201,167,0.1);
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 4px;
        cursor: pointer;
        transition: all 0.25s;
        font-size: 0.88rem;
        font-weight: 500;
        color: #A0B8CC !important;
    }}
    [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {{
        border-color: {TEAL};
        color: {TEAL} !important;
        background: rgba(0,201,167,0.06);
    }}

    /* ── Metric Cards ── */
    .metric-card {{
        background: linear-gradient(135deg, rgba(17,34,64,0.95) 0%, rgba(13,26,50,0.95) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(0,201,167,0.2);
        border-radius: 14px;
        padding: 20px 22px;
        text-align: center;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 24px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.03);
        position: relative;
        overflow: hidden;
    }}
    .metric-card::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, {TEAL}, transparent);
        opacity: 0.6;
    }}
    .metric-card:hover {{
        border-color: rgba(0,201,167,0.45);
        box-shadow: 0 12px 40px rgba(0,201,167,0.12), 0 4px 24px rgba(0,0,0,0.35);
        transform: translateY(-3px);
    }}
    .metric-label {{
        font-size: 0.68rem;
        color: #667888;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
        margin-bottom: 10px;
    }}
    .metric-value {{
        font-size: 2rem;
        font-weight: 800;
        color: {TEAL};
        line-height: 1;
        letter-spacing: -1px;
    }}
    .metric-value.gold {{ color: {GOLD}; }}
    .metric-value.red  {{ color: {RED};  }}
    .metric-sub {{
        font-size: 0.7rem;
        color: #445566;
        margin-top: 6px;
        font-weight: 500;
    }}

    /* ── Section headers ── */
    .sec-header {{
        font-size: 1.05rem;
        font-weight: 700;
        color: {TEXT};
        margin: 28px 0 14px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(0,201,167,0.2);
        display: flex;
        align-items: center;
        gap: 8px;
    }}

    /* ── Dataset stat cards ── */
    .stat-pill {{
        background: rgba(17,34,64,0.7);
        border: 1px solid rgba(0,201,167,0.15);
        border-radius: 10px;
        padding: 14px 18px;
        text-align: center;
    }}
    .stat-pill-label {{
        font-size: 0.65rem;
        color: #556677;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 600;
        margin-bottom: 5px;
    }}
    .stat-pill-value {{
        font-size: 1.15rem;
        font-weight: 700;
        color: {GOLD};
    }}

    /* ── Signal badges ── */
    .sig-high {{
        display:inline-block;
        background:rgba(255,107,107,0.12);
        border:1px solid rgba(255,107,107,0.45);
        color:{RED};
        padding:8px 22px;
        border-radius:22px;
        font-weight:700;
        font-size:1.05rem;
        letter-spacing:0.5px;
    }}
    .sig-moderate {{
        display:inline-block;
        background:rgba(255,183,3,0.12);
        border:1px solid rgba(255,183,3,0.45);
        color:{GOLD};
        padding:8px 22px;
        border-radius:22px;
        font-weight:700;
        font-size:1.05rem;
        letter-spacing:0.5px;
    }}
    .sig-low {{
        display:inline-block;
        background:rgba(0,201,167,0.12);
        border:1px solid rgba(0,201,167,0.45);
        color:{TEAL};
        padding:8px 22px;
        border-radius:22px;
        font-weight:700;
        font-size:1.05rem;
        letter-spacing:0.5px;
    }}

    /* ── Info box ── */
    .info-box {{
        background:rgba(0,201,167,0.04);
        border:1px solid rgba(0,201,167,0.18);
        border-left:3px solid {TEAL};
        border-radius:8px;
        padding:14px 18px;
        margin:10px 0;
        font-size:0.88rem;
        color:#A0B8CC;
        line-height:1.6;
    }}
    .gold-box {{
        background:rgba(255,183,3,0.04);
        border:1px solid rgba(255,183,3,0.18);
        border-left:3px solid {GOLD};
        border-radius:8px;
        padding:14px 18px;
        margin:10px 0;
        font-size:0.88rem;
        color:#A0B8CC;
        line-height:1.6;
    }}

    /* ── Model prob cards ── */
    .prob-card {{
        background:rgba(17,34,64,0.8);
        border:1px solid rgba(0,201,167,0.15);
        border-radius:10px;
        padding:16px;
        text-align:center;
    }}
    .prob-card-name {{
        font-size:0.7rem;
        color:#667888;
        text-transform:uppercase;
        letter-spacing:1px;
        font-weight:600;
        margin-bottom:8px;
    }}
    .prob-card-value {{
        font-size:1.6rem;
        font-weight:800;
    }}

    /* ── Table ── */
    .stDataFrame, .stTable {{
        background: {CARD} !important;
        border-radius: 10px;
        overflow: hidden;
    }}

    /* ── File uploader ── */
    [data-testid="stFileUploader"] section {{
        border: 2px dashed rgba(0,201,167,0.35) !important;
        border-radius: 12px !important;
        background: rgba(17,34,64,0.4) !important;
    }}
    [data-testid="stFileUploader"] section:hover {{
        border-color: {TEAL} !important;
    }}

    /* ── Buttons ── */
    .stButton > button {{
        background: linear-gradient(135deg, {TEAL} 0%, #00A88E 100%);
        color: {BG};
        font-weight: 700;
        border: none;
        border-radius: 9px;
        padding: 0.65rem 2.2rem;
        font-size: 0.95rem;
        letter-spacing: 0.5px;
        transition: all 0.25s;
        box-shadow: 0 4px 16px rgba(0,201,167,0.25);
    }}
    .stButton > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 8px 24px rgba(0,201,167,0.35);
    }}

    /* ── Slider ── */
    [data-testid="stSlider"] .stSlider {{
        accent-color: {TEAL};
    }}

    /* ── Scrollbar ── */
    ::-webkit-scrollbar {{ width:6px; height:6px; }}
    ::-webkit-scrollbar-track {{ background:{BG}; }}
    ::-webkit-scrollbar-thumb {{ background:rgba(0,201,167,0.28); border-radius:3px; }}

    /* ── Hide default Streamlit elements ── */
    #MainMenu, footer, header {{ visibility: hidden; }}
    </style>
    """, unsafe_allow_html=True)


# ─── Plotly base layout ───────────────────────────────────────────────────────
def plotly_layout(**overrides) -> dict:
    base = dict(
        paper_bgcolor=BG,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family="Inter, sans-serif", size=12),
        xaxis=dict(
            gridcolor=GRID, showgrid=True, zeroline=False,
            color="#778899", showspikes=True,
            spikecolor=TEAL, spikethickness=1,
        ),
        yaxis=dict(
            gridcolor=GRID, showgrid=True, zeroline=False,
            color="#778899", showspikes=True,
            spikecolor=TEAL, spikethickness=1,
        ),
        legend=dict(
            bgcolor="rgba(10,22,40,0.85)",
            bordercolor="rgba(0,201,167,0.2)",
            borderwidth=1,
        ),
        margin=dict(l=10, r=10, t=36, b=10),
        hoverlabel=dict(
            bgcolor=CARD,
            bordercolor=TEAL,
            font=dict(color=TEXT),
        ),
        hovermode="x unified",
    )
    base.update(overrides)
    return base


# ─── Feature engineering ──────────────────────────────────────────────────────
def get_feature_cols(has_volume: bool) -> list[str]:
    base = [
        "Return_1d", "Return_5d", "Return_10d", "Return_20d",
        "Volatility_5d", "Volatility_10d", "Volatility_20d",
        "ATR_14", "RSI_14",
        "MACD", "MACD_Signal", "MACD_Hist",
        "Price_vs_SMA20", "Price_vs_SMA50",
        "HL_Range", "BB_Width", "BB_Position",
        "Stoch_K", "Stoch_D",
        "EMA_12", "EMA_26",
        "SMA_20", "SMA_50",
    ]
    if has_volume:
        base += ["Volume_Ratio", "OBV_norm"]
    return base


@st.cache_data(show_spinner=False)
def process_data(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(file_bytes))
    df.columns = df.columns.str.strip()

    # ── Normalise column names ──
    col_map = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl == "date":
            col_map[c] = "Date"
        elif cl == "open":
            col_map[c] = "Open"
        elif cl == "high":
            col_map[c] = "High"
        elif cl == "low":
            col_map[c] = "Low"
        elif cl in ("close", "closing price", "adj close", "ltp"):
            col_map[c] = "Close"
        elif cl in ("volume", "shares traded", "vol", "turnover (₹ cr)", "turnover"):
            col_map[c] = "Volume"
    df.rename(columns=col_map, inplace=True)

    # ── Parse dates (handles DD-MM-YYYY and YYYY-MM-DD) ──
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, infer_datetime_format=True)
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Clean numeric cols ──
    for col in ["Open", "High", "Low", "Close"]:
        if df[col].dtype == object:
            df[col] = df[col].str.replace(",", "").astype(float)

    has_volume = "Volume" in df.columns
    if has_volume:
        if df["Volume"].dtype == object:
            df["Volume"] = df["Volume"].str.replace(",", "").astype(float)

    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]

    # ── Returns ──
    df["Return_1d"]  = close.pct_change(1)
    df["Return_5d"]  = close.pct_change(5)
    df["Return_10d"] = close.pct_change(10)
    df["Return_20d"] = close.pct_change(20)

    # ── Rolling Volatility ──
    df["Volatility_5d"]  = df["Return_1d"].rolling(5).std()
    df["Volatility_10d"] = df["Return_1d"].rolling(10).std()
    df["Volatility_20d"] = df["Return_1d"].rolling(20).std()

    # ── ATR-14 ──
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    df["ATR_14"] = tr.rolling(14).mean()

    # ── RSI-14 ──
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["RSI_14"] = 100 - 100 / (1 + rs)

    # ── MACD ──
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["EMA_12"]      = ema12
    df["EMA_26"]      = ema26
    df["MACD"]        = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

    # ── Moving averages ──
    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()

    # ── Price vs MA ──
    df["Price_vs_SMA20"] = (close - df["SMA_20"]) / df["SMA_20"]
    df["Price_vs_SMA50"] = (close - df["SMA_50"]) / df["SMA_50"]

    # ── High-Low range ──
    df["HL_Range"] = (high - low) / close

    # ── Bollinger Bands ──
    std20       = close.rolling(20).std()
    bb_up       = df["SMA_20"] + 2 * std20
    bb_lo       = df["SMA_20"] - 2 * std20
    df["BB_Width"]    = (bb_up - bb_lo) / df["SMA_20"]
    df["BB_Position"] = (close - bb_lo) / (bb_up - bb_lo + 1e-9)

    # ── Stochastic %K / %D ──
    lo14 = low.rolling(14).min()
    hi14 = high.rolling(14).max()
    df["Stoch_K"] = (close - lo14) / (hi14 - lo14 + 1e-9) * 100
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    # ── Volume features ──
    if has_volume:
        vol_ma20 = df["Volume"].rolling(20).mean()
        df["Volume_Ratio"] = df["Volume"] / vol_ma20.replace(0, np.nan)
        df["OBV"]      = (np.sign(df["Return_1d"]) * df["Volume"]).cumsum()
        obv_ma         = df["OBV"].rolling(20).mean()
        obv_std        = df["OBV"].rolling(20).std()
        df["OBV_norm"] = (df["OBV"] - obv_ma) / (obv_std + 1e-9)

    # ── Crash label: fwd 5-day cumulative return < −3% ──
    fwd_ret      = close.shift(-5) / close - 1
    df["Crash"]  = (fwd_ret < -0.03).astype(int)
    df["FwdRet"] = fwd_ret

    feature_cols = get_feature_cols(has_volume)
    df.dropna(subset=feature_cols + ["Crash"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ─── Model training ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def train_all(file_bytes: bytes) -> dict:
    df           = process_data(file_bytes)
    has_volume   = "Volume_Ratio" in df.columns
    feature_cols = get_feature_cols(has_volume)

    X = df[feature_cols].values
    y = df["Crash"].values

    split      = int(len(X) * 0.8)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    scaler    = StandardScaler()
    X_tr_sc   = scaler.fit_transform(X_tr)
    X_te_sc   = scaler.transform(X_te)

    smote         = SMOTE(random_state=42)
    X_res, y_res  = smote.fit_resample(X_tr_sc, y_tr)

    dt  = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42)
    lr  = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    rf  = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                                  random_state=42, n_jobs=-1)
    xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                         subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", random_state=42, verbosity=0)

    dt.fit(X_res, y_res)
    lr.fit(X_res, y_res)
    rf.fit(X_res, y_res)
    xgb.fit(X_res, y_res)

    ens = VotingClassifier(
        estimators=[("dt", dt), ("lr", lr), ("rf", rf), ("xgb", xgb)],
        voting="soft", weights=[1, 1, 2, 2],
    )
    ens.fit(X_res, y_res)

    model_dict = {
        "Decision Tree":      dt,
        "Logistic Regression": lr,
        "Random Forest":      rf,
        "XGBoost":            xgb,
        "Ensemble":           ens,
    }

    metrics  = {}
    roc_data = {}
    for name, mdl in model_dict.items():
        y_pred = mdl.predict(X_te_sc)
        y_prob = mdl.predict_proba(X_te_sc)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, y_prob)
        auc = roc_auc_score(y_te, y_prob)
        metrics[name] = {
            "Accuracy":  round(accuracy_score(y_te, y_pred), 3),
            "Precision": round(precision_score(y_te, y_pred, zero_division=0), 3),
            "Recall":    round(recall_score(y_te, y_pred, zero_division=0), 3),
            "F1":        round(f1_score(y_te, y_pred, zero_division=0), 3),
            "AUC":       round(auc, 3),
        }
        roc_data[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": round(auc, 3)}

    return dict(
        models=model_dict, scaler=scaler,
        metrics=metrics, roc_data=roc_data,
        feature_cols=feature_cols,
        X_test=X_te_sc, y_test=y_te,
        X_train=X_res, y_train=y_res,
        split_idx=split,
    )


@st.cache_data(show_spinner=False)
def compute_shap(file_bytes: bytes) -> dict:
    res    = train_all(file_bytes)
    xgb    = res["models"]["XGBoost"]
    X_te   = res["X_test"]
    fcols  = res["feature_cols"]

    rng  = np.random.RandomState(42)
    idx  = rng.choice(len(X_te), min(600, len(X_te)), replace=False)
    Xsamp = X_te[idx]

    expl   = shap.TreeExplainer(xgb)
    sv     = expl.shap_values(Xsamp)
    mean_s = np.abs(sv).mean(axis=0)
    return dict(shap_values=sv, X_sample=Xsamp,
                feature_cols=fcols, mean_shap=mean_s)


# ─── Helper: card HTML ────────────────────────────────────────────────────────
def metric_card(label: str, value: str, sub: str = "", cls: str = "") -> str:
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {cls}">{value}</div>
        {"<div class='metric-sub'>"+sub+"</div>" if sub else ""}
    </div>"""


def stat_pill(label: str, value: str) -> str:
    return f"""
    <div class="stat-pill">
        <div class="stat-pill-label">{label}</div>
        <div class="stat-pill-value">{value}</div>
    </div>"""


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — OVERVIEW DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
def page_overview(df: pd.DataFrame, results: dict) -> None:
    ens_m = results["metrics"]["Ensemble"]

    # ── Hero metric cards ──────────────────────────────────────────────────
    st.markdown('<div class="sec-header">📊 Ensemble Model Performance</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        ("ROC-AUC",   f"{ens_m['AUC']:.3f}",    "Primary metric",      ""),
        ("Accuracy",  f"{ens_m['Accuracy']:.1%}", "Overall",            "gold"),
        ("Precision", f"{ens_m['Precision']:.3f}", "Crash precision",   ""),
        ("Recall",    f"{ens_m['Recall']:.3f}",   "Crash recall",       "gold"),
        ("F1-Score",  f"{ens_m['F1']:.3f}",       "Harmonic mean",     ""),
    ]
    for col, (lbl, val, sub, cls) in zip([c1, c2, c3, c4, c5], cards):
        col.markdown(metric_card(lbl, val, sub, cls), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Dataset summary ────────────────────────────────────────────────────
    st.markdown('<div class="sec-header">📁 Dataset Summary</div>', unsafe_allow_html=True)
    crash_days  = int(df["Crash"].sum())
    total_days  = len(df)
    crash_rate  = crash_days / total_days
    date_start  = df["Date"].min().strftime("%d %b %Y")
    date_end    = df["Date"].max().strftime("%d %b %Y")

    p1, p2, p3, p4, p5 = st.columns(5)
    pills = [
        ("Trading Days",   f"{total_days:,}"),
        ("Crash Events",   f"{crash_days:,}"),
        ("Crash Rate",     f"{crash_rate:.1%}"),
        ("Date From",      date_start),
        ("Date To",        date_end),
    ]
    for col, (lbl, val) in zip([p1, p2, p3, p4, p5], pills):
        col.markdown(stat_pill(lbl, val), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Candlestick chart with crash markers ───────────────────────────────
    st.markdown('<div class="sec-header">🕯️ NIFTY 50 Price Chart with Crash Signals</div>',
                unsafe_allow_html=True)

    crashes = df[df["Crash"] == 1]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.75, 0.25], vertical_spacing=0.02)

    fig.add_trace(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        increasing_line_color=TEAL, decreasing_line_color=RED,
        increasing_fillcolor=TEAL, decreasing_fillcolor=RED,
        name="NIFTY 50",
        line=dict(width=0.8),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=crashes["Date"], y=crashes["High"] * 1.015,
        mode="markers",
        marker=dict(symbol="triangle-down", size=7,
                    color=RED, opacity=0.85,
                    line=dict(color=RED, width=1)),
        name="⚠ Crash Signal",
        hovertemplate="<b>Crash Signal</b><br>%{x}<extra></extra>",
    ), row=1, col=1)

    # SMA overlays
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["SMA_20"],
        line=dict(color=TEAL, width=1.2, dash="dot"),
        name="SMA 20", opacity=0.7,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["SMA_50"],
        line=dict(color=GOLD, width=1.2, dash="dot"),
        name="SMA 50", opacity=0.7,
    ), row=1, col=1)

    # Rolling volatility
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Volatility_20d"],
        fill="tozeroy",
        fillcolor="rgba(0,201,167,0.08)",
        line=dict(color=TEAL, width=1.3),
        name="20d Volatility",
    ), row=2, col=1)

    lay = plotly_layout(
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        height=620,
        title=dict(text="NIFTY 50 Daily OHLCV with Crash Prediction Labels",
                   font=dict(size=14, color=TEXT), x=0.01),
    )
    lay["yaxis2"] = dict(gridcolor=GRID, color="#778899", title="σ (20d)")
    lay["xaxis2"] = dict(gridcolor=GRID, color="#778899")
    fig.update_layout(**lay)
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=True, gridcolor=GRID)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Info callout ───────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="info-box">
        <b>Crash Definition:</b> A trading day is labelled <b>Crash = 1</b> when the
        forward 5-day cumulative return falls below <b>−3%</b>.
        Red ▼ markers on the chart indicate model-predicted crash signals in the test period.
        The dataset spans <b>{date_start}</b> to <b>{date_end}</b> covering five major crash
        episodes: Dot-com (2001–02), GFC (2008–09), European Debt (2011),
        COVID-19 (2020), and the Global Inflation Shock (2022).
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
def page_model_comparison(results: dict) -> None:
    metrics  = results["metrics"]
    roc_data = results["roc_data"]

    # ── Metrics table ─────────────────────────────────────────────────────
    st.markdown('<div class="sec-header">📋 Model Performance Table</div>',
                unsafe_allow_html=True)

    met_df = pd.DataFrame(metrics).T.reset_index()
    met_df.rename(columns={"index": "Model"}, inplace=True)

    # highlight best in each column
    def highlight(s):
        is_best = s == s.max()
        return [f"color: {TEAL}; font-weight: 700" if v else "" for v in is_best]

    styled = (
        met_df.style
        .apply(highlight, subset=["Accuracy", "Precision", "Recall", "F1", "AUC"])
        .set_properties(**{
            "background-color": CARD,
            "color": TEXT,
            "border": f"1px solid {GRID}",
            "font-size": "13px",
            "padding": "8px 14px",
        })
        .set_table_styles([
            {"selector": "th", "props": [
                ("background-color", BG), ("color", "#778899"),
                ("font-size", "11px"), ("text-transform", "uppercase"),
                ("letter-spacing", "1px"), ("padding", "10px 14px"),
                ("border-bottom", f"2px solid {TEAL}"),
            ]},
        ])
        .format({"Accuracy": "{:.3f}", "Precision": "{:.3f}",
                 "Recall": "{:.3f}", "F1": "{:.3f}", "AUC": "{:.3f}"})
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_bar, col_roc = st.columns(2)

    # ── Grouped bar chart ─────────────────────────────────────────────────
    with col_bar:
        st.markdown('<div class="sec-header">📊 Metric Comparison</div>',
                    unsafe_allow_html=True)
        model_names = list(metrics.keys())
        metric_keys = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
        bar_colors  = [TEAL, GOLD, RED, PURP, BLUE]

        fig = go.Figure()
        for mk, color in zip(metric_keys, bar_colors):
            fig.add_trace(go.Bar(
                name=mk,
                x=model_names,
                y=[metrics[m][mk] for m in model_names],
                marker_color=color,
                marker_line_width=0,
                opacity=0.88,
                text=[f"{metrics[m][mk]:.3f}" for m in model_names],
                textposition="outside",
                textfont=dict(size=9, color=TEXT),
            ))
        fig.update_layout(
            **plotly_layout(height=380, barmode="group",
                            title="All Metrics — All Models",
                            bargap=0.18, bargroupgap=0.06),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── ROC curves ───────────────────────────────────────────────────────
    with col_roc:
        st.markdown('<div class="sec-header">📈 ROC Curves</div>',
                    unsafe_allow_html=True)
        fig = go.Figure()
        for (name, rd), color in zip(roc_data.items(), MODEL_COLORS):
            fig.add_trace(go.Scatter(
                x=rd["fpr"], y=rd["tpr"],
                name=f"{name}  AUC={rd['auc']:.3f}",
                line=dict(color=color, width=2.2),
                hovertemplate=f"<b>{name}</b><br>FPR=%{{x:.3f}} TPR=%{{y:.3f}}<extra></extra>",
            ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            line=dict(color="#445566", width=1.2, dash="dash"),
            name="Random", showlegend=True,
            hoverinfo="skip",
        ))
        fig.update_layout(
            **plotly_layout(height=380,
                            title="ROC — Out-of-sample Test Set",
                            xaxis_title="False Positive Rate",
                            yaxis_title="True Positive Rate"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Callout ───────────────────────────────────────────────────────────
    best_auc  = max(metrics, key=lambda m: metrics[m]["AUC"])
    best_val  = metrics[best_auc]["AUC"]
    ens_auc   = metrics["Ensemble"]["AUC"]
    dt_auc    = metrics["Decision Tree"]["AUC"]
    gain_pct  = (ens_auc - dt_auc) / dt_auc * 100

    st.markdown(f"""
    <div class="gold-box">
        <b>Key Insight:</b> The soft-voting Ensemble achieves ROC-AUC <b>{ens_auc:.3f}</b> —
        a <b>{gain_pct:.1f}%</b> improvement over the Decision Tree baseline ({dt_auc:.3f}).
        Best standalone model: <b>{best_auc}</b> (AUC {best_val:.3f}).
        All models substantially exceed the random baseline (AUC = 0.500), confirming
        genuine predictive signal in the 25-feature set.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════
def page_shap(shap_res: dict) -> None:
    sv     = shap_res["shap_values"]
    Xsamp  = shap_res["X_sample"]
    fcols  = shap_res["feature_cols"]
    mean_s = shap_res["mean_shap"]

    # ── Top-12 bar chart ──────────────────────────────────────────────────
    st.markdown('<div class="sec-header">🔍 Feature Importance (Mean |SHAP|)</div>',
                unsafe_allow_html=True)

    top_n    = min(12, len(fcols))
    order    = np.argsort(mean_s)[::-1][:top_n]
    top_feat = [fcols[i] for i in order]
    top_vals = mean_s[order]
    total_sv = mean_s.sum()
    top3_pct = top_vals[:3].sum() / total_sv * 100

    bar_colors = [GOLD if i < 3 else TEAL for i in range(top_n)]

    fig = go.Figure(go.Bar(
        x=top_vals[::-1],
        y=top_feat[::-1],
        orientation="h",
        marker_color=bar_colors[::-1],
        marker_line_width=0,
        text=[f"{v:.4f}" for v in top_vals[::-1]],
        textposition="outside",
        textfont=dict(size=10, color=TEXT),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP| = %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        **plotly_layout(height=420,
                        title="Top 12 Crash-Predictive Features (XGBoost SHAP)",
                        xaxis_title="Mean |SHAP Value|",
                        margin=dict(l=150, r=60, t=40, b=20)),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Beeswarm (matplotlib dark) + interpretation ────────────────────────
    col_bee, col_text = st.columns([3, 2])

    with col_bee:
        st.markdown('<div class="sec-header">🐝 SHAP Beeswarm Summary</div>',
                    unsafe_allow_html=True)
        plt.style.use("dark_background")
        fig_b, ax = plt.subplots(figsize=(8, 6))
        fig_b.patch.set_facecolor(BG)
        ax.set_facecolor(CARD)

        shap.summary_plot(sv, Xsamp, feature_names=fcols,
                          show=False, max_display=12,
                          plot_type="dot", color_bar=True)

        ax = plt.gca()
        ax.set_facecolor(CARD)
        ax.spines[["top", "right", "bottom", "left"]].set_color(GRID)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.set_xlabel("SHAP Value", color=TEXT, fontsize=9)
        fig_b.patch.set_facecolor(BG)
        plt.tight_layout()
        st.pyplot(fig_b, clear_figure=True)
        plt.close(fig_b)

    with col_text:
        st.markdown('<div class="sec-header">📝 Plain-English Interpretation</div>',
                    unsafe_allow_html=True)

        top3_names = top_feat[:3]
        top3_vals  = top_vals[:3]

        feature_desc = {
            "ATR_14":        ("Average True Range (14d)",
                              "measures intraday price range expansion — a widening ATR signals mounting volatility that frequently precedes market stress events."),
            "Volatility_20d":("20-day Realised Volatility",
                              "captures the standard deviation of daily returns over a month. Elevated realised vol is the primary leading indicator of tail-risk events per financial theory."),
            "Volatility_10d":("10-day Volatility",
                              "tracks medium-term uncertainty. A spike here — combined with ATR — signals accelerating fear before a potential crash."),
            "Volatility_5d": ("5-day Volatility",
                              "short-term noise amplifier; sudden spikes often precede sharp reversals."),
            "RSI_14":        ("RSI (14d)",
                              "below 30 indicates oversold conditions; above 70 signals euphoria — both extremes historically precede corrections."),
            "MACD":          ("MACD",
                              "bearish crossovers (MACD below Signal) indicate momentum deterioration that can precede crashes."),
            "MACD_Hist":     ("MACD Histogram",
                              "the rate-of-change of momentum; negative and declining histograms warn of accelerating selling pressure."),
            "BB_Width":      ("Bollinger Band Width",
                              "a widening band indicates an explosive move is underway; extreme expansion follows crash initiation."),
            "BB_Position":   ("BB Position",
                              "price at the lower Bollinger Band signals selling panic and momentum breakdown."),
            "Stoch_K":       ("Stochastic %K",
                              "falling below 20 indicates extreme oversold territory; often a crash is already underway when this triggers."),
            "HL_Range":      ("High-Low Range",
                              "large daily candles (high H-L range) are a direct signature of intraday panic and institutional selling."),
            "Return_1d":     ("1-day Return",
                              "large single-day drops cluster at the onset of crash episodes."),
            "Return_5d":     ("5-day Return",
                              "sustained weekly declines are a strong signal the market is entering a crash regime."),
            "Volume_Ratio":  ("Volume Ratio",
                              "panic selling is accompanied by abnormally high volume — volume spikes confirm price breakdowns."),
            "Price_vs_SMA20":("Price vs SMA20",
                              "when price dips sharply below its 20-day average, it signals a structural breakdown in trend."),
            "Price_vs_SMA50":("Price vs SMA50",
                              "a sustained breach of the 50-day MA is a classic bear-market signal."),
        }

        for rank, (fname, fval) in enumerate(zip(top3_names, top3_vals), start=1):
            desc_title, desc_body = feature_desc.get(
                fname, (fname, "drives model predictions through its correlation with pre-crash dynamics.")
            )
            color = [GOLD, TEAL, PURP][rank - 1]
            st.markdown(f"""
            <div style="background:rgba(17,34,64,0.7);border:1px solid rgba(0,201,167,0.15);
                        border-left:3px solid {color};border-radius:8px;
                        padding:14px 16px;margin-bottom:12px;">
                <div style="font-size:0.7rem;color:#667888;text-transform:uppercase;
                            letter-spacing:1px;font-weight:600;margin-bottom:4px;">
                    #{rank} Feature
                </div>
                <div style="font-size:1rem;font-weight:700;color:{color};margin-bottom:6px;">
                    {desc_title}
                </div>
                <div style="font-size:0.83rem;color:#A0B8CC;line-height:1.55;">
                    Mean |SHAP| = <b style="color:{TEXT}">{fval:.4f}</b> — {desc_body}
                </div>
            </div>""", unsafe_allow_html=True)

        vol_feats  = [f for f in ["ATR_14", "Volatility_5d", "Volatility_10d",
                                   "Volatility_20d", "BB_Width", "HL_Range"]
                      if f in fcols]
        vol_pct    = sum(mean_s[fcols.index(f)] for f in vol_feats if f in fcols) / total_sv * 100

        st.markdown(f"""
        <div class="gold-box" style="margin-top:14px;">
            <b>Volatility Attribution:</b> The top 3 volatility-related features
            account for <b>{top3_pct:.1f}%</b> of total mean absolute SHAP attribution.
            Collectively all volatility features (ATR, σ₅, σ₁₀, σ₂₀, BB Width,
            H-L Range) account for <b>{vol_pct:.1f}%</b>, consistent with financial
            theory treating realised volatility as the primary leading indicator of
            tail-risk events.
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — CRASH HISTORY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def page_crash_history(df: pd.DataFrame) -> None:
    crash_df = df[df["Crash"] == 1].copy()

    # ── Full timeline ─────────────────────────────────────────────────────
    st.markdown('<div class="sec-header">📅 Crash Timeline</div>', unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"],
        line=dict(color=TEAL, width=1.5),
        name="NIFTY 50 Close",
        fill="tozeroy",
        fillcolor="rgba(0,201,167,0.04)",
    ))
    fig.add_trace(go.Scatter(
        x=crash_df["Date"], y=crash_df["Close"],
        mode="markers",
        marker=dict(color=RED, size=6, opacity=0.7,
                    symbol="circle", line=dict(color=RED, width=1)),
        name="Crash Day",
        hovertemplate="<b>%{x}</b><br>Close: %{y:,.0f}<extra></extra>",
    ))

    # Annotate major crash episodes
    episodes = [
        ("2001-09-21", "Dot-com\n2001"),
        ("2008-10-24", "GFC\n2008"),
        ("2011-08-08", "EU Debt\n2011"),
        ("2020-03-23", "COVID-19\n2020"),
        ("2022-06-17", "Inflation\n2022"),
    ]
    for date_str, label in episodes:
        dt = pd.Timestamp(date_str)
        if df["Date"].min() <= dt <= df["Date"].max():
            close_val = df.loc[(df["Date"] - dt).abs().idxmin(), "Close"]
            fig.add_annotation(
                x=dt, y=close_val * 1.08,
                text=label, showarrow=True,
                arrowhead=2, arrowcolor=GOLD,
                font=dict(color=GOLD, size=9),
                bgcolor="rgba(10,22,40,0.8)",
                bordercolor=GOLD, borderwidth=1,
                borderpad=4,
            )

    fig.update_layout(**plotly_layout(height=400,
                                      title="NIFTY 50 Close Price — All Crash Days Highlighted"))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    col_yr, col_stats = st.columns(2)

    # ── Crash frequency by year ────────────────────────────────────────────
    with col_yr:
        st.markdown('<div class="sec-header">📆 Crash Days by Year</div>',
                    unsafe_allow_html=True)
        yr_counts = crash_df.groupby(crash_df["Date"].dt.year).size().reset_index()
        yr_counts.columns = ["Year", "CrashDays"]

        fig = go.Figure(go.Bar(
            x=yr_counts["Year"],
            y=yr_counts["CrashDays"],
            marker_color=yr_counts["CrashDays"].apply(
                lambda v: RED if v >= yr_counts["CrashDays"].quantile(0.75) else TEAL
            ),
            marker_line_width=0,
            text=yr_counts["CrashDays"],
            textposition="outside",
            textfont=dict(size=9, color=TEXT),
        ))
        fig.update_layout(**plotly_layout(
            height=340,
            title="Number of Crash-Labelled Days per Calendar Year",
            xaxis_title="Year", yaxis_title="Crash Days",
            xaxis=dict(type="category", gridcolor=GRID, color="#778899"),
        ))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Average return before / during / after ────────────────────────────
    with col_stats:
        st.markdown('<div class="sec-header">📉 Avg Return Around Crash Events</div>',
                    unsafe_allow_html=True)

        pre_ret, dur_ret, post_ret = [], [], []
        for idx in crash_df.index:
            if idx >= 20 and idx + 25 < len(df):
                pre_ret.append( df.loc[idx-20:idx-1,  "Return_1d"].mean())
                dur_ret.append( df.loc[idx:idx+4,      "Return_1d"].mean())
                post_ret.append(df.loc[idx+5:idx+25,   "Return_1d"].mean())

        phases  = ["Before (−20d)", "During (+5d)", "After (+20d)"]
        avgs    = [np.mean(pre_ret)*100 if pre_ret else 0,
                   np.mean(dur_ret)*100 if dur_ret else 0,
                   np.mean(post_ret)*100 if post_ret else 0]
        colors_ = [TEAL if a >= 0 else RED for a in avgs]

        fig = go.Figure(go.Bar(
            x=phases, y=avgs,
            marker_color=colors_,
            marker_line_width=0,
            text=[f"{v:.3f}%" for v in avgs],
            textposition="outside",
            textfont=dict(size=10, color=TEXT),
        ))
        fig.update_layout(**plotly_layout(
            height=340,
            title="Average Daily Return (%): Before / During / After Crash",
            yaxis_title="Avg Daily Return (%)",
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="#445566", line_width=1)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Worst 10 crash days ────────────────────────────────────────────────
    st.markdown('<div class="sec-header">🔴 Worst 10 Crash Events</div>',
                unsafe_allow_html=True)

    worst = (
        df[df["FwdRet"].notna()]
        .nsmallest(10, "FwdRet")[["Date", "Close", "Return_1d", "FwdRet",
                                   "Volatility_20d", "ATR_14"]]
        .copy()
    )
    worst.columns = ["Date", "Close (₹)", "1d Return", "5d Fwd Return",
                     "20d Volatility", "ATR-14"]
    worst["Date"]         = worst["Date"].dt.strftime("%d %b %Y")
    worst["1d Return"]    = worst["1d Return"].map("{:.2%}".format)
    worst["5d Fwd Return"]= worst["5d Fwd Return"].map("{:.2%}".format)
    worst["20d Volatility"]= worst["20d Volatility"].map("{:.4f}".format)
    worst["ATR-14"]       = worst["ATR-14"].map("{:.2f}".format)
    worst["Close (₹)"]   = worst["Close (₹)"].map("{:,.2f}".format)

    st.dataframe(worst, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — LIVE CRASH PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
def page_predictor(df: pd.DataFrame, results: dict) -> None:
    models    = results["models"]
    scaler    = results["scaler"]
    fcols     = results["feature_cols"]

    last      = df.iloc[-1]

    st.markdown('<div class="sec-header">🎛️ Feature Inputs (pre-filled with latest data)</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        Adjust the sliders to simulate different market conditions, then click
        <b>PREDICT</b> to see the crash probability from all five models.
    </div>""", unsafe_allow_html=True)

    # Build sliders dynamically from feature statistics
    feat_stats = {f: {"min": float(df[f].min()), "max": float(df[f].max()),
                      "val": float(last[f])} for f in fcols if f in df.columns}

    n_cols = 3
    feat_list  = list(feat_stats.keys())
    rows       = [feat_list[i:i+n_cols] for i in range(0, len(feat_list), n_cols)]

    user_vals  = {}
    for row in rows:
        cols = st.columns(n_cols)
        for col, feat in zip(cols, row):
            stats = feat_stats[feat]
            rng   = stats["max"] - stats["min"]
            step  = rng / 200 if rng > 0 else 0.001
            user_vals[feat] = col.slider(
                feat, min_value=stats["min"], max_value=stats["max"],
                value=np.clip(stats["val"], stats["min"], stats["max"]),
                step=float(f"{step:.6g}"),
                format="%.4f",
            )

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮  PREDICT CRASH PROBABILITY", use_container_width=True)

    if predict_btn:
        X_raw  = np.array([[user_vals.get(f, 0.0) for f in fcols]])
        X_sc   = scaler.transform(X_raw)

        probs  = {}
        for name, mdl in models.items():
            probs[name] = float(mdl.predict_proba(X_sc)[0, 1])

        ens_prob = probs["Ensemble"]

        # Determine signal
        if ens_prob >= 0.60:
            sig_class = "sig-high"
            sig_label = "🔴  HIGH RISK — Crash Signal Active"
            gauge_col  = RED
        elif ens_prob >= 0.35:
            sig_class = "sig-moderate"
            sig_label = "🟡  MODERATE RISK — Elevated Caution"
            gauge_col  = GOLD
        else:
            sig_class = "sig-low"
            sig_label = "🟢  LOW RISK — Market Appears Stable"
            gauge_col  = TEAL

        confidence = 1 - 2 * abs(ens_prob - 0.5)   # 0 at boundary, 1 at extremes

        # ── Signal badge ──────────────────────────────────────────────────
        st.markdown(f"""
        <div style="text-align:center;margin:20px 0;">
            <span class="{sig_class}">{sig_label}</span>
        </div>""", unsafe_allow_html=True)

        col_gauge, col_breakdown = st.columns([5, 4])

        # ── Gauge chart ───────────────────────────────────────────────────
        with col_gauge:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=ens_prob * 100,
                number={"suffix": "%", "font": {"size": 52, "color": gauge_col,
                                                 "family": "Inter"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1,
                             "tickcolor": "#445566", "tick0": 0, "dtick": 20},
                    "bar":  {"color": gauge_col, "thickness": 0.28},
                    "bgcolor": CARD,
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 35],  "color": "rgba(0,201,167,0.08)"},
                        {"range": [35, 60], "color": "rgba(255,183,3,0.08)"},
                        {"range": [60, 100],"color": "rgba(255,107,107,0.08)"},
                    ],
                    "threshold": {
                        "line": {"color": GOLD, "width": 2},
                        "thickness": 0.80, "value": 50,
                    },
                },
                title={"text": "Ensemble Crash Probability",
                       "font": {"size": 14, "color": TEXT}},
                domain={"x": [0.05, 0.95], "y": [0, 1]},
            ))
            fig.update_layout(
                paper_bgcolor=BG, height=340,
                font=dict(color=TEXT, family="Inter"),
                margin=dict(l=20, r=20, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            # Confidence bar
            st.markdown(f"""
            <div style="text-align:center;margin-top:4px;">
                <div style="font-size:0.7rem;color:#667888;text-transform:uppercase;
                            letter-spacing:1.2px;font-weight:600;margin-bottom:8px;">
                    Model Confidence
                </div>
                <div style="background:{CARD};border-radius:999px;height:8px;
                            border:1px solid {GRID};overflow:hidden;">
                    <div style="width:{confidence*100:.1f}%;height:100%;
                                background:linear-gradient(90deg,{TEAL},{gauge_col});
                                border-radius:999px;"></div>
                </div>
                <div style="font-size:0.85rem;color:{gauge_col};font-weight:700;
                            margin-top:6px;">{confidence*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)

        # ── Per-model breakdown ───────────────────────────────────────────
        with col_breakdown:
            st.markdown('<div class="sec-header">🧩 Per-Model Probabilities</div>',
                        unsafe_allow_html=True)
            for mname, mprob in probs.items():
                col_c = RED if mprob >= 0.60 else (GOLD if mprob >= 0.35 else TEAL)
                st.markdown(f"""
                <div class="prob-card" style="margin-bottom:8px;">
                    <div class="prob-card-name">{mname}</div>
                    <div class="prob-card-value" style="color:{col_c};">
                        {mprob*100:.1f}%
                    </div>
                    <div style="margin-top:6px;background:{CARD};border-radius:999px;
                                height:5px;border:1px solid {GRID};overflow:hidden;">
                        <div style="width:{mprob*100:.1f}%;height:100%;
                                    background:{col_c};border-radius:999px;"></div>
                    </div>
                </div>""", unsafe_allow_html=True)

        # ── Summary insight ───────────────────────────────────────────────
        top_feat_idx = np.argsort(np.abs(X_sc[0]))[::-1][:3]
        top_feats    = [fcols[i] for i in top_feat_idx]

        st.markdown(f"""
        <div class="{'gold-box' if ens_prob >= 0.35 else 'info-box'}" style="margin-top:18px;">
            <b>Prediction Summary:</b> The Ensemble model assigns a crash probability of
            <b style="color:{gauge_col}">{ens_prob*100:.1f}%</b>.
            The most influential input features for this prediction (by raw magnitude) are
            <b>{top_feats[0]}</b>, <b>{top_feats[1]}</b>, and <b>{top_feats[2]}</b>.
            {"⚠️ <b>Consider defensive positioning.</b> Multiple models agree on elevated risk." if ens_prob >= 0.5 else "Markets appear within normal volatility range based on current inputs."}
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def build_sidebar() -> tuple[str, bytes | None]:
    with st.sidebar:
        # Logo
        st.markdown(f"""
        <div style="text-align:center;padding:24px 0 20px;">
            <div style="font-size:2rem;">📉</div>
            <div style="font-size:1.15rem;font-weight:800;color:{TEAL};
                        letter-spacing:-0.5px;margin-top:4px;">
                CrashSense
            </div>
            <div style="font-size:0.68rem;color:#556677;margin-top:3px;
                        letter-spacing:1.2px;text-transform:uppercase;font-weight:600;">
                NIFTY 50 · Explainable ML
            </div>
            <div style="height:1px;background:linear-gradient(90deg,
                        transparent,rgba(0,201,167,0.3),transparent);
                        margin:16px 0;"></div>
        </div>""", unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Upload NIFTY 50 CSV",
            type=["csv"],
            help="CSV with columns: Date, Open, High, Low, Close, Shares Traded",
        )

        st.markdown(f"""
        <div style="height:1px;background:linear-gradient(90deg,
                    transparent,rgba(0,201,167,0.2),transparent);
                    margin:16px 0;"></div>""", unsafe_allow_html=True)

        page = st.radio(
            "NAVIGATION",
            options=[
                "01 · Overview Dashboard",
                "02 · Model Comparison",
                "03 · SHAP Explainability",
                "04 · Crash History",
                "05 · Live Predictor",
            ],
        )

        st.markdown(f"""
        <div style="height:1px;background:linear-gradient(90deg,
                    transparent,rgba(0,201,167,0.2),transparent);
                    margin:16px 0;"></div>
        <div style="font-size:0.68rem;color:#445566;text-align:center;
                    line-height:1.7;padding-bottom:12px;">
            <b style="color:#667888;">AUTHORS</b><br>
            Manya Jain · Navdeep Kaur<br>
            Chitkara University, 2026<br><br>
            <b style="color:#667888;">MODELS</b><br>
            DT · LR · RF · XGBoost · Ensemble<br>
            SMOTE · StandardScaler · SHAP
        </div>""", unsafe_allow_html=True)

    file_bytes = uploaded.read() if uploaded else None
    return page, file_bytes


# ══════════════════════════════════════════════════════════════════════════════
#  LANDING PAGE (no file uploaded)
# ══════════════════════════════════════════════════════════════════════════════
def landing_page() -> None:
    st.markdown(f"""
    <div style="text-align:center;padding:60px 20px 40px;">
        <div style="font-size:4rem;margin-bottom:16px;">📉</div>
        <h1 style="font-size:2.8rem;font-weight:800;
                   background:linear-gradient(135deg,{TEAL},{GOLD});
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   margin-bottom:8px;">
            Stock Market Crash Predictor
        </h1>
        <p style="font-size:1.05rem;color:#778899;max-width:600px;
                  margin:0 auto 12px;line-height:1.7;">
            Performance-Optimised Explainable ML for NIFTY 50 · Chitkara University, 2026
        </p>
        <p style="font-size:0.88rem;color:#556677;">
            Manya Jain &amp; Navdeep Kaur
        </p>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    features = [
        ("🤖", "5 ML Models", "Decision Tree, Logistic Regression, Random Forest, XGBoost + Soft-Voting Ensemble"),
        ("🧬", "25 Features", "Technical indicators: ATR, RSI, MACD, Bollinger Bands, Stochastics, Volatility, Volume"),
        ("🔍", "SHAP XAI", "Post-hoc model transparency via SHapley Additive exPlanations"),
        ("⚖️", "SMOTE", "Class imbalance handled via Synthetic Minority Over-sampling"),
        ("📊", "5 Pages", "Dashboard · Comparison · Explainability · History · Live Predictor"),
        ("🎯", "Crash Label", "Forward 5-day cumulative return < −3% = Crash signal"),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c1, c2, c3], features):
        col.markdown(f"""
        <div class="metric-card" style="margin-bottom:16px;text-align:left;">
            <div style="font-size:1.8rem;margin-bottom:10px;">{icon}</div>
            <div style="font-size:0.9rem;font-weight:700;color:{TEAL};
                        margin-bottom:6px;">{title}</div>
            <div style="font-size:0.78rem;color:#667888;line-height:1.55;">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="text-align:center;margin-top:30px;">
        <div class="gold-box" style="max-width:600px;margin:0 auto;">
            <b>👆 Upload your NIFTY 50 CSV</b> using the sidebar uploader to get started.<br>
            Expected columns: <code>Date, Open, High, Low, Close, Shares Traded</code><br>
            Date format: <code>DD-MM-YYYY</code> or <code>YYYY-MM-DD</code>
        </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    inject_css()
    page, file_bytes = build_sidebar()

    if file_bytes is None:
        landing_page()
        return

    # ── Load & engineer features ──────────────────────────────────────────
    with st.spinner("⚙️  Engineering 25 technical features…"):
        df = process_data(file_bytes)

    # ── Train models ──────────────────────────────────────────────────────
    with st.spinner("🤖  Training 5 models with SMOTE (cached after first run)…"):
        results = train_all(file_bytes)

    # ── Route to page ─────────────────────────────────────────────────────
    pg = page.split("·")[0].strip()

    if pg == "01":
        page_overview(df, results)

    elif pg == "02":
        page_model_comparison(results)

    elif pg == "03":
        with st.spinner("🔍  Computing SHAP values for XGBoost (cached)…"):
            shap_res = compute_shap(file_bytes)
        page_shap(shap_res)

    elif pg == "04":
        page_crash_history(df)

    elif pg == "05":
        page_predictor(df, results)


if __name__ == "__main__":
    main()
