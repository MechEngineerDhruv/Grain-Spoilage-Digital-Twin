import json
import socket
import sqlite3
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
import streamlit as st

# --- Page & App Config ---
st.set_page_config(
    page_title="Grain Spoilage Dashboard (DHT22 + MQ135)",
    page_icon="🌾",
    layout="wide",
)

HOST = "0.0.0.0"
PORT = 5000
DB_PATH = Path("grain_spoilage.db")
CLASSES = ["Safe", "At risk", "Spoiling"]
STATUS_COLORS = {"Safe": "#22c55e", "At risk": "#f59e0b", "Spoiling": "#ef4444"}


# ==========================================
# 1. BACKGROUND WI-FI HTTP RECEIVER (SQLite)
# ==========================================
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iso_time TEXT NOT NULL,
                timestamp_ms INTEGER,
                container_id TEXT NOT NULL,
                crop TEXT NOT NULL,
                moisture_level TEXT NOT NULL,
                temp_C REAL,
                rh_pct REAL,
                hrs_above_65rh REAL,
                mq135_V REAL,
                mq135_delta_V REAL
            )
        """)
        conn.commit()


class TelemetryHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/telemetry":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8", errors="ignore")

        try:
            pkt = json.loads(body)
            now_iso = datetime.now().isoformat(timespec="seconds")
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    INSERT INTO telemetry (
                        iso_time, timestamp_ms, container_id, crop, moisture_level,
                        temp_C, rh_pct, hrs_above_65rh, mq135_V, mq135_delta_V
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    now_iso, pkt.get("timestamp_ms"), pkt["container_id"],
                    pkt["crop"], pkt.get("moisture_level", "unknown"),
                    pkt.get("temp_C"), pkt.get("rh_pct"), pkt.get("hrs_above_65rh"),
                    pkt.get("mq135_V"), pkt.get("mq135_delta_V")
                ))
                conn.commit()

            print(f"[{now_iso}] {pkt['container_id']} | T={pkt['temp_C']}°C | "
                  f"RH={pkt['rh_pct']}% | MQ135 ΔV={pkt['mq135_delta_V']:+.3f}V")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"OK")
        except (json.JSONDecodeError, KeyError) as exc:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(f"Bad Request: {exc}".encode("utf-8"))

    def log_message(self, format: str, *args) -> None:
        return  # Suppress default HTTP access logs


@st.cache_resource
def start_telemetry_server() -> str:
    """Starts the HTTP receiver once in a background daemon thread."""
    init_db()
    server = HTTPServer((HOST, PORT), TelemetryHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    # Detect local IPv4 address for display in sidebar
    local_ip = "127.0.0.1"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
    except OSError:
        pass
    return f"http://{local_ip}:{PORT}/telemetry"


# ==========================================
# 2. DATA PROCESSING & ML PIPELINE
# ==========================================
@st.cache_data
def generate_demo_trial_data(n_days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for crop in ["groundnut", "green_gram"]:
        for level in ["dry_control", "intermediate", "high"]:
            for rep in range(1, 4):
                cid = f"{crop[:2].upper()}_{level[:3].upper()}_{rep}"
                days = np.arange(n_days, dtype=float)
                temp_C = 28.0 + 1.5 * np.sin(days / 7.0) + rng.normal(0, 0.3, n_days)

                if level == "dry_control":
                    rh_pct = 52.0 + rng.normal(0, 1.2, n_days)
                    mq_delta_V = 0.0005 * days + rng.normal(0, 0.008, n_days)
                elif level == "intermediate":
                    rh_pct = 63.0 + 0.08 * days + rng.normal(0, 1.5, n_days)
                    mq_delta_V = 0.02 + 0.004 * days + 0.00015 * np.maximum(days - 35, 0) ** 2 + rng.normal(0, 0.015, n_days)
                else:
                    rh_pct = 72.0 + 0.12 * days + rng.normal(0, 1.8, n_days)
                    mq_delta_V = 0.04 + 0.008 * days + 0.00045 * np.maximum(days - 12, 0) ** 2 + rng.normal(0, 0.02, n_days)

                hrs_above_65 = np.cumsum((rh_pct >= 65.0).astype(float) * 24.0)
                lab_label = np.full(n_days, "Safe", dtype=object)
                if level == "intermediate":
                    lab_label[days >= 35] = "At risk"
                    lab_label[days >= 65] = "Spoiling"
                elif level == "high":
                    lab_label[days >= 10] = "At risk"
                    lab_label[days >= 24] = "Spoiling"

                for d in range(n_days):
                    rows.append({
                        "container_id": cid, "crop": crop, "moisture_level": level,
                        "day": days[d], "temp_C": temp_C[d], "rh_pct": rh_pct[d],
                        "hrs_above_65rh": hrs_above_65[d], "mq135_delta_V": mq_delta_V[d],
                        "lab_class": lab_label[d],
                    })
    return pd.DataFrame(rows)


def load_live_sqlite_data() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM telemetry", conn)
    if df.empty:
        return df
    df["dt"] = pd.to_datetime(df["iso_time"])
    df["day"] = (df["dt"] - df.groupby("container_id")["dt"].transform("min")).dt.total_seconds() / 86400.0
    return df


def process_telemetry(df: pd.DataFrame, fallback_ctrl_mq_rate: float) -> pd.DataFrame:
    df = df.sort_values(["container_id", "day"]).copy()
    num_cols = ["temp_C", "rh_pct", "mq135_delta_V"]
    df[num_cols] = df.groupby("container_id")[num_cols].transform(lambda s: s.interpolate().bfill().ffill())

    def _smooth_and_rate(grp: pd.DataFrame) -> pd.DataFrame:
        n = len(grp)
        win = min(7, n if n % 2 == 1 else n - 1)
        grp["mq_smooth_V"] = savgol_filter(grp["mq135_delta_V"], win, 2) if win >= 3 else grp["mq135_delta_V"]
        if n >= 2 and grp["day"].nunique() > 1:
            grp["mq_rate_V_day"] = np.gradient(grp["mq_smooth_V"], grp["day"])
        else:
            grp["mq_rate_V_day"] = 0.0
        return grp

    df = df.groupby("container_id", group_keys=False).apply(_smooth_and_rate)

    ctrl = df[df["moisture_level"] == "dry_control"].groupby("crop")["mq_rate_V_day"].mean().to_dict()
    df["ctrl_mq_rate_V_day"] = df["crop"].map(ctrl).fillna(fallback_ctrl_mq_rate)

    cond_rh = df["rh_pct"] >= 65.0
    cond_fast = df["mq_rate_V_day"] > df["ctrl_mq_rate_V_day"]
    cond_double = df["mq_rate_V_day"] >= 2.0 * df["ctrl_mq_rate_V_day"]

    spoil_raw = (cond_rh & cond_double).astype(int)
    sustained = spoil_raw.groupby(df["container_id"]).transform(lambda s: s.rolling(3, min_periods=1).sum() >= 3)
    df["stage1_class"] = np.where(sustained, "Spoiling", np.where(cond_rh | cond_fast, "At risk", "Safe"))
    return df


@st.cache_data
def run_stage2_loco_rf(df: pd.DataFrame):
    d = df.copy()
    d["crop_encoded"] = (d["crop"] == "groundnut").astype(int)
    features = ["rh_pct", "temp_C", "hrs_above_65rh", "mq_smooth_V", "mq_rate_V_day", "crop_encoded"]
    X, y, groups = d[features].values, d["lab_class"].values, d["container_id"].values

    logo = LeaveOneGroupOut()
    oof_preds = np.empty_like(y)
    importances = []
    for tr, te in logo.split(X, y, groups):
        rf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")
        rf.fit(X[tr], y[tr])
        oof_preds[te] = rf.predict(X[te])
        importances.append(rf.feature_importances_)

    feat_imp = pd.Series(np.mean(importances, axis=0), index=features).sort_values(ascending=True)
    return pd.Series(oof_preds, index=d.index), feat_imp


# ==========================================
# 3. STREAMLIT UI
# ==========================================
endpoint_url = start_telemetry_server()

st.sidebar.title("Control Panel")
st.sidebar.success(f"Receiver Active:\n`{endpoint_url}`")
mode = st.sidebar.radio("Data Source", ["Live ESP32 Wi-Fi DB", "Simulated 18-Container Trial"])
fallback_ctrl_rate = st.sidebar.number_input(
    "Fallback Dry-Control MQ135 Rate (V/day)",
    min_value=0.0005, max_value=0.1, value=0.002, step=0.0005, format="%.4f"
)
if st.sidebar.button("Refresh Data"):
    st.rerun()

if mode == "Live ESP32 Wi-Fi DB":
    raw_df = load_live_sqlite_data()
    if raw_df.empty:
        st.info(f"Waiting for wireless packets at `{endpoint_url}`... Power on your ESP32 or switch to Simulated mode.")
        st.stop()
else:
    raw_df = generate_demo_trial_data(n_days=90)

df = process_telemetry(raw_df, fallback_ctrl_rate)
latest = df.groupby("container_id").tail(1).sort_values("container_id")

st.title("Grain Spoilage Detection Dashboard (DHT22 + MQ135)")
st.caption("Wireless ESP32 headspace monitoring of Temperature, Relative Humidity, and MQ135 odour/gas shift")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Monitored Containers", len(latest))
k2.metric("Safe", int((latest["stage1_class"] == "Safe").sum()))
k3.metric("At Risk", int((latest["stage1_class"] == "At risk").sum()))
k4.metric("Spoiling", int((latest["stage1_class"] == "Spoiling").sum()))

tab_overview, tab_inspect, tab_ml = st.tabs(["Container Status Board", "Container Telemetry", "Stage 1 vs Stage 2 ML"])

with tab_overview:
    crop_filter = st.multiselect("Filter by Crop", sorted(latest["crop"].unique()), default=sorted(latest["crop"].unique()))
    filtered = latest[latest["crop"].isin(crop_filter)]
    cols = st.columns(3)
    for idx, (_, row) in enumerate(filtered.iterrows()):
        status = row["stage1_class"]
        color = STATUS_COLORS[status]
        with cols[idx % 3]:
            st.markdown(
                f"""
                <div style="border-left: 6px solid {color}; padding: 12px 14px; margin-bottom: 12px;
                            border-radius: 6px; background-color: rgba(128,128,128,0.08);">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <strong>{row['container_id']}</strong>
                        <span style="background:{color}; color:white; padding:2px 10px;
                                     border-radius:12px; font-size:0.8rem; font-weight:600;">{status}</span>
                    </div>
                    <div style="font-size:0.85rem; opacity:0.8; margin:4px 0 8px 0;">
                        Crop: <b>{row['crop']}</b> | Level: {row['moisture_level']}
                    </div>
                    <div style="font-size:0.88rem; line-height:1.5;">
                        RH: <b>{row['rh_pct']:.1f}%</b> &nbsp;|&nbsp; Temp: <b>{row['temp_C']:.1f} °C</b><br/>
                        MQ135 ΔV: <b>{row['mq135_delta_V']:+.3f} V</b> &nbsp;|&nbsp; Rate: <b>{row['mq_rate_V_day']:.4f} V/day</b><br/>
                        Hrs ≥65% RH: <b>{row['hrs_above_65rh']:.0f} h</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_inspect:
    selected_cid = st.selectbox("Select Container", sorted(df["container_id"].unique()))
    cdf = df[df["container_id"] == selected_cid]
    ctrl_val = cdf["ctrl_mq_rate_V_day"].iloc[0]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
        subplot_titles=("DHT22 Relative Humidity (%) & Temperature (°C)", "MQ135 Odour Shift (ΔV) & Daily Rise Rate"),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]]
    )
    fig.add_trace(go.Scatter(x=cdf["day"], y=cdf["rh_pct"], name="RH (%)", line=dict(color="#10b981", width=2)), row=1, col=1, secondary_y=False)
    fig.add_hline(y=65.0, line_dash="dash", line_color="#f59e0b", annotation_text="65% Mould Risk", row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=cdf["day"], y=cdf["temp_C"], name="Temp (°C)", line=dict(color="#f97316")), row=1, col=1, secondary_y=True)

    fig.add_trace(go.Scatter(x=cdf["day"], y=cdf["mq_smooth_V"], name="MQ135 ΔV (V)", line=dict(color="#8b5cf6", width=2)), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=cdf["day"], y=cdf["mq_rate_V_day"], name="MQ135 Rate (V/day)", line=dict(color="#ef4444", dash="dot")), row=2, col=1, secondary_y=True)
    fig.add_hline(y=2.0 * ctrl_val, line_dash="dash", line_color="#ef4444", annotation_text="2× Dry Control Rate", row=2, col=1, secondary_y=True)

    fig.update_layout(height=600, hovermode="x unified", margin=dict(t=40, b=30))
    fig.update_xaxes(title_text="Storage Time (days)", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

with tab_ml:
    if "lab_class" not in df.columns:
        st.info("Stage 2 Random Forest validation requires `lab_class` labels. Switch to Simulated mode to preview.")
    else:
        rf_preds, feat_imp = run_stage2_loco_rf(df)
        df["stage2_class"] = rf_preds

        def _metrics(y_true, y_pred):
            cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
            return cm, cm[2, 2] / max(cm[2, :].sum(), 1) * 100.0, cm[0, 1:].sum() / max(cm[0, :].sum(), 1) * 100.0

        cm1, sc1, fa1 = _metrics(df["lab_class"], df["stage1_class"])
        cm2, sc2, fa2 = _metrics(df["lab_class"], df["stage2_class"])

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Stage 1: Transparent Rules")
            st.write(f"**Spoiling Caught:** {sc1:.1f}% | **False Alarm Rate:** {fa1:.1f}%")
            st.plotly_chart(px.imshow(cm1, x=CLASSES, y=CLASSES, text_auto=True, color_continuous_scale="Blues"), use_container_width=True)
        with c2:
            st.subheader("Stage 2: Random Forest (LOCO-CV)")
            st.write(f"**Spoiling Caught:** {sc2:.1f}% | **False Alarm Rate:** {fa2:.1f}%")
            st.plotly_chart(px.imshow(cm2, x=CLASSES, y=CLASSES, text_auto=True, color_continuous_scale="Greens"), use_container_width=True)

        st.subheader("Sensor Feature Importance")
        st.plotly_chart(px.bar(x=feat_imp.values, y=feat_imp.index, orientation="h",
                               labels={"x": "Mean Decrease in Impurity", "y": "Feature"}), use_container_width=True)