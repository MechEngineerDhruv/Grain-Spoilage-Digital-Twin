import socket
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from fastapi import Request
from fastapi.responses import JSONResponse
from nicegui import app, ui
from plotly.subplots import make_subplots
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

# --- Configuration ---
HOST = "0.0.0.0"
PORT = 5000
DB_PATH = Path("grain_spoilage.db")
CLASSES = ["Safe", "At risk", "Spoiling"]
FEATURES = ["rh_pct", "temp_C", "hrs_above_65rh", "mq_smooth_V", "mq_rate_V_day", "crop_encoded"]
STATUS_META = {
    "Safe": {"hex": "#10b981", "bg": "rgba(16,185,129,0.14)", "icon": "check_circle"},
    "At risk": {"hex": "#f59e0b", "bg": "rgba(245,158,11,0.14)", "icon": "warning"},
    "Spoiling": {"hex": "#ef4444", "bg": "rgba(239,68,68,0.16)", "icon": "dangerous"},
}

# ASABE D245.6 Modified Henderson Sorption Isotherm Constants & FAO Safe Limits (% wb)
CROP_PHYSICS = {
    "groundnut": {"A": 6.5041e-4, "B": 1.4984, "C": 50.561, "fao_safe_mc_wb": 7.0},
    "green_gram": {"A": 2.0899e-5, "B": 1.8812, "C": 254.23, "fao_safe_mc_wb": 15.0},
}

# Bidirectional Actuator State (returned to ESP32 on every POST /telemetry)
ACTUATOR_STATE = {
    "global_mute": False,
    "muted_containers": set(),
    "fan_auto": True,           # Closed-loop: auto-turn fan ON when RH >= 65%
    "fan_manual_on": False,     # Used when fan_auto is False (Override mode)
    "last_fan_cmd": {},         # Tracks last command sent per container_id
}


# ==========================================
# 1. DIGITAL TWIN PHYSICS ENGINE
# ==========================================
def calc_emc_wb(rh_pct: float, temp_C: float, crop: str) -> float:
    """Modified Henderson equation -> Equilibrium Moisture Content (% wet basis)."""
    p = CROP_PHYSICS.get(crop, CROP_PHYSICS["groundnut"])
    rh_dec = float(np.clip(rh_pct / 100.0, 0.01, 0.995))
    denom = max(p["A"] * (temp_C + p["C"]), 1e-9)
    mc_db = (-np.log(1.0 - rh_dec) / denom) ** (1.0 / p["B"])
    return float((100.0 * mc_db) / (100.0 + mc_db))


def calc_rssl_days(rh_pct: float, temp_C: float, hrs_above_65: float, mq_rate_V_day: float = 0.0) -> float:
    """Biophysical Remaining Safe Storage Life (days until mould onset)."""
    aw = float(np.clip(rh_pct / 100.0, 0.01, 0.999))
    if aw < 0.65:
        base_days = 180.0
    else:
        accel = np.exp(18.0 * (aw - 0.65) + 0.08 * max(0.0, temp_C - 20.0))
        base_days = 120.0 / accel
    odour_penalty = max(0.0, mq_rate_V_day) * 200.0
    return float(max(0.0, base_days - (hrs_above_65 / 24.0) - odour_penalty))


def make_3d_container_twin(rh_pct: float, temp_C: float, emc_wb: float,
                           status: str, fan_on: bool, crop: str) -> go.Figure:
    """Interactive 3D Digital Twin of the grain storage container."""
    color = STATUS_META[status]["hex"]
    theta = np.linspace(0, 2 * np.pi, 40)

    z_grain = np.linspace(0.0, 0.72, 12)
    T_g, Z_g = np.meshgrid(theta, z_grain)
    X_g, Y_g = np.cos(T_g), np.sin(T_g)

    z_air = np.linspace(0.72, 1.0, 6)
    T_a, Z_a = np.meshgrid(theta, z_air)
    X_a, Y_a = np.cos(T_a), np.sin(T_a)

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=X_g, y=Y_g, z=Z_g,
        surfacecolor=np.full_like(Z_g, emc_wb),
        colorscale=[[0, color], [1, color]],
        showscale=False, opacity=0.88, name="Grain Bed",
        hovertemplate=f"<b>{crop.title()} Grain Bed</b><br>Est. Kernel Moisture: {emc_wb:.1f}% wb<extra></extra>",
    ))
    fig.add_trace(go.Surface(
        x=X_a, y=Y_a, z=Z_a,
        surfacecolor=np.full_like(Z_a, rh_pct),
        colorscale=[[0, "#38bdf8"], [1, "#38bdf8"]],
        showscale=False, opacity=0.22, name="Headspace",
        hovertemplate=f"<b>Headspace Air</b><br>RH: {rh_pct:.1f}%<br>Temp: {temp_C:.1f} °C<extra></extra>",
    ))
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0.88], mode="markers+text",
        marker=dict(size=8, color="#f8fafc", line=dict(color=color, width=3)),
        text=[f"DHT22+MQ135 ({rh_pct:.1f}% RH)"],
        textposition="top center", textfont=dict(color="#e2e8f0", size=11),
        name="Sensor Node",
    ))

    if fan_on:
        fig.add_trace(go.Cone(
            x=[0, 0.35, -0.35], y=[0, 0, 0], z=[0.95, 0.85, 0.85],
            u=[0, 0, 0], v=[0, 0, 0], w=[0.25, 0.2, 0.2],
            colorscale=[[0, "#38bdf8"], [1, "#38bdf8"]], showscale=False,
            sizemode="absolute", sizeref=0.2, name="Aeration Airflow",
        ))

    fig.update_layout(
        height=360, template="plotly_dark",
        paper_bgcolor="#111827", margin=dict(t=10, b=10, l=10, r=10),
        showlegend=False,
        scene=dict(
            bgcolor="#0f172a",
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.05)),
        ),
    )
    return fig


# ==========================================
# 2. SQLITE STORAGE & WI-FI TELEMETRY API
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


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@app.post("/telemetry")
async def receive_telemetry(request: Request) -> JSONResponse:
    """Bidirectional HTTP POST endpoint: logs telemetry + sends buzzer/fan commands."""
    try:
        pkt = await request.json()
        now_iso = datetime.now().isoformat(timespec="seconds")
        cid = pkt["container_id"]
        rh_val = float(pkt.get("rh_pct", 0.0))

        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                INSERT INTO telemetry (
                    iso_time, timestamp_ms, container_id, crop, moisture_level,
                    temp_C, rh_pct, hrs_above_65rh, mq135_V, mq135_delta_V
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                now_iso, pkt.get("timestamp_ms"), cid,
                pkt["crop"], pkt.get("moisture_level", "unknown"),
                pkt.get("temp_C"), rh_val, pkt.get("hrs_above_65rh"),
                pkt.get("mq135_V"), pkt.get("mq135_delta_V"),
            ))
            conn.commit()

        is_muted = ACTUATOR_STATE["global_mute"] or (cid in ACTUATOR_STATE["muted_containers"])
        if ACTUATOR_STATE["fan_auto"]:
            fan_on = (rh_val >= 65.0) or (pkt.get("stage1_class") == "Spoiling")
        else:
            fan_on = ACTUATOR_STATE["fan_manual_on"]
        ACTUATOR_STATE["last_fan_cmd"][cid] = fan_on

        return JSONResponse({"status": "ok", "buzzer_muted": is_muted, "fan_on": fan_on}, status_code=200)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


# ==========================================
# 3. DATA PROCESSING & ML PIPELINE
# ==========================================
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
                        "hrs_above_65rh": hrs_above_65[d], "mq135_V": 1.2 + mq_delta_V[d],
                        "mq135_delta_V": mq_delta_V[d], "lab_class": lab_label[d],
                    })
    return pd.DataFrame(rows)


def load_live_sqlite_data() -> pd.DataFrame:
    """Loads the latest 500 telemetry rows to keep 1 Hz plotting fast."""
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM (SELECT * FROM telemetry ORDER BY id DESC LIMIT 500) ORDER BY id ASC",
            conn,
        )
    if df.empty:
        return df
    df["dt"] = pd.to_datetime(df["iso_time"])
    df["day"] = (df["dt"] - df.groupby("container_id")["dt"].transform("min")).dt.total_seconds() / 86400.0
    return df


def process_telemetry(df: pd.DataFrame, fallback_ctrl_mq_rate: float) -> pd.DataFrame:
    df = df.sort_values(["container_id", "day"]).copy()
    num_cols = ["temp_C", "rh_pct", "mq135_delta_V"]
    df[num_cols] = df.groupby("container_id")[num_cols].transform(lambda s: s.interpolate().bfill().ffill())
    if "mq135_V" not in df.columns:
        df["mq135_V"] = 1.2 + df["mq135_delta_V"]

    def _smooth_and_rate(grp: pd.DataFrame) -> pd.DataFrame:
        n = len(grp)
        win = min(7, n if n % 2 == 1 else n - 1)
        grp["mq_smooth_V"] = savgol_filter(grp["mq135_delta_V"], win, 2) if win >= 3 else grp["mq135_delta_V"]

        if n >= 2:
            y_vals = grp["mq_smooth_V"].to_numpy(dtype=float)
            t_vals = grp["day"].to_numpy(dtype=float)
            dt = np.diff(t_vals)
            dy = np.diff(y_vals)

            rates = np.zeros(n, dtype=float)
            valid = dt > 1e-7
            step_rate = np.zeros_like(dy)
            step_rate[valid] = dy[valid] / dt[valid]
            rates[1:] = step_rate
            rates[0] = step_rate[0] if len(step_rate) > 0 else 0.0
            grp["mq_rate_V_day"] = np.nan_to_num(rates, nan=0.0, posinf=0.0, neginf=0.0)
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
    df["crop_encoded"] = (df["crop"] == "groundnut").astype(int)

    df["water_activity"] = np.clip(df["rh_pct"] / 100.0, 0.01, 0.999)
    df["emc_wb_pct"] = [calc_emc_wb(r, t, c) for r, t, c in zip(df["rh_pct"], df["temp_C"], df["crop"])]
    df["rssl_days"] = [
        calc_rssl_days(r, t, h, mr)
        for r, t, h, mr in zip(df["rh_pct"], df["temp_C"], df["hrs_above_65rh"], df["mq_rate_V_day"])
    ]
    return df


DEMO_DF = generate_demo_trial_data(n_days=90)
DEMO_PROC = process_telemetry(DEMO_DF, fallback_ctrl_mq_rate=0.002)

REFERENCE_RF = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")
REFERENCE_RF.fit(DEMO_PROC[FEATURES].values, DEMO_PROC["lab_class"].values)
REFERENCE_FEAT_IMP = pd.Series(REFERENCE_RF.feature_importances_, index=FEATURES).sort_values(ascending=True)


def run_stage2_loco_rf(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    X = np.nan_to_num(df[FEATURES].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y, groups = df["lab_class"].values, df["container_id"].values
    logo = LeaveOneGroupOut()
    oof_preds = np.empty_like(y)
    importances = []
    for tr, te in logo.split(X, y, groups):
        rf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")
        rf.fit(X[tr], y[tr])
        oof_preds[te] = rf.predict(X[te])
        importances.append(rf.feature_importances_)
    feat_imp = pd.Series(np.mean(importances, axis=0), index=FEATURES).sort_values(ascending=True)
    return pd.Series(oof_preds, index=df.index), feat_imp


def make_gauge(title: str, value: float, vmin: float, vmax: float, suffix: str,
               bar_color: str, steps: list[dict], threshold: float | None = None) -> go.Figure:
    gauge_cfg = {
        "axis": {"range": [vmin, vmax], "tickcolor": "#94a3b8"},
        "bar": {"color": bar_color, "thickness": 0.28},
        "bgcolor": "#0f172a",
        "borderwidth": 1,
        "bordercolor": "#1e293b",
        "steps": steps,
    }
    if threshold is not None:
        gauge_cfg["threshold"] = {"line": {"color": "#ef4444", "width": 3}, "thickness": 0.8, "value": threshold}
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number={"suffix": suffix, "font": {"size": 26, "color": "#f1f5f9"}},
        title={"text": title, "font": {"size": 13, "color": "#94a3b8"}},
        gauge=gauge_cfg,
    ))
    fig.update_layout(height=210, template="plotly_dark", paper_bgcolor="#111827", margin=dict(t=35, b=10, l=22, r=22))
    return fig


# ==========================================
# 4. DIGITAL TWIN DESKTOP UI (NICEGUI)
# ==========================================
@ui.page("/")
def main_page() -> None:
    ui.dark_mode().enable()
    ui.add_head_html("""
        <style>
            body { background-color: #0b1120; font-family: 'Segoe UI', system-ui, sans-serif; }
            .hub-card { background: #111827; border: 1px solid #1f2937; border-radius: 12px; }
            .metric-box { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px; }
        </style>
    """)

    endpoint_url = f"http://{get_local_ip()}:{PORT}/telemetry"

    state = {
        "mode": "Live ESP32 Wi-Fi DB",
        "active_tab": "board",
        "fallback_ctrl_rate": 0.002,
        "selected_crop": "All",
        "selected_cid": None,
        "auto_refresh": True,
        "last_sync": "—",
        "sim_dT": 0.0,
        "sim_dRH": 0.0,
        "sim_aeration": False,
        "df": pd.DataFrame(),
    }

    def toggle_container_mute(cid: str) -> None:
        if cid in ACTUATOR_STATE["muted_containers"]:
            ACTUATOR_STATE["muted_containers"].remove(cid)
            ui.notify(f"{cid}: Buzzer unmuted", type="positive")
        else:
            ACTUATOR_STATE["muted_containers"].add(cid)
            ui.notify(f"{cid}: Buzzer muted", type="warning")
        render_dashboard.refresh()

    def toggle_relay_override() -> None:
        ACTUATOR_STATE["fan_auto"] = False
        ACTUATOR_STATE["fan_manual_on"] = not ACTUATOR_STATE["fan_manual_on"]
        auto_fan_switch.set_value(False)
        state_txt = "ON (Forced)" if ACTUATOR_STATE["fan_manual_on"] else "OFF (Forced)"
        ui.notify(f"Relay Override: {state_txt} — applies on next ESP32 packet", type="warning")
        render_dashboard.refresh()

    def refresh_data() -> None:
        raw = load_live_sqlite_data() if state["mode"] == "Live ESP32 Wi-Fi DB" else DEMO_DF
        state["df"] = process_telemetry(raw, state["fallback_ctrl_rate"]) if not raw.empty else pd.DataFrame()
        state["last_sync"] = datetime.now().strftime("%H:%M:%S")
        if not state["df"].empty:
            cids = sorted(state["df"]["container_id"].unique())
            if state["selected_cid"] not in cids:
                state["selected_cid"] = cids[0]
        sync_label.set_text(f"Last sync: {state['last_sync']}")
        render_dashboard.refresh()

    # --- Top Desktop Header ---
    with ui.header().classes("items-center justify-between bg-[#0f172a] border-b border-slate-800 px-6 py-2"):
        with ui.row().classes("items-center gap-3"):
            ui.icon("hub", size="28px").classes("text-emerald-400")
            with ui.column().classes("gap-0"):
                ui.label("GRAIN SPOILAGE DIGITAL TWIN HUB").classes("text-sm font-bold tracking-wider text-slate-100")
                ui.label("Cyber-Physical ESP32 Telemetry • EMC Physics • Closed-Loop Control").classes("text-xs text-slate-400")

        with ui.row().classes("items-center gap-3"):
            sync_label = ui.label("Last sync: —").classes("text-xs text-slate-400")
            with ui.row().classes("items-center gap-2 bg-slate-900 border border-slate-700 rounded-lg px-3 py-1"):
                ui.icon("wifi", size="16px").classes("text-emerald-400")
                ui.label(endpoint_url).classes("text-xs font-mono text-emerald-300")
                ui.button(
                    icon="content_copy",
                    on_click=lambda: (
                        ui.run_javascript(f"navigator.clipboard.writeText('{endpoint_url}')"),
                        ui.notify("Endpoint URL copied", type="positive"),
                    ),
                ).props("flat dense size=xs color=grey-4")

    # --- Left Control Sidebar ---
    with ui.left_drawer(value=True).classes("bg-[#0f172a] border-r border-slate-800 p-5 gap-4").props("width=270"):
        ui.label("DATA SOURCE").classes("text-xs font-bold tracking-widest text-slate-400")
        ui.radio(
            ["Live ESP32 Wi-Fi DB", "Simulated 18-Container Trial"],
            value=state["mode"],
            on_change=lambda e: (state.update(mode=e.value), refresh_data()),
        ).classes("text-sm")

        ui.separator().classes("bg-slate-800")

        ui.label("CLOSED-LOOP ACTUATORS").classes("text-xs font-bold tracking-widest text-slate-400")
        auto_fan_switch = ui.switch(
            "Auto Aeration Fan (RH ≥ 65%)",
            value=ACTUATOR_STATE["fan_auto"],
            on_change=lambda e: (ACTUATOR_STATE.update(fan_auto=e.value), render_dashboard.refresh()),
        ).classes("text-sm text-sky-300")

        ui.button(
            "Override Relay (Toggle ON/OFF)",
            icon="power_settings_new",
            on_click=toggle_relay_override,
        ).props("unelevated color=amber-8").classes("w-full")

        ui.switch(
            "Mute All Buzzers",
            value=ACTUATOR_STATE["global_mute"],
            on_change=lambda e: (
                ACTUATOR_STATE.update(global_mute=e.value),
                ui.notify("All buzzers muted" if e.value else "Buzzers unmuted", type="warning" if e.value else "positive"),
                render_dashboard.refresh(),
            ),
        ).classes("text-sm text-rose-300 font-semibold")

        ui.separator().classes("bg-slate-800")

        ui.label("CALIBRATION & SYNC").classes("text-xs font-bold tracking-widest text-slate-400")
        ui.number(
            label="Dry-Control MQ135 Rate (V/day)",
            value=state["fallback_ctrl_rate"],
            min=0.0005, max=0.1, step=0.0005, format="%.4f",
            on_change=lambda e: (state.update(fallback_ctrl_rate=float(e.value or 0.002)), refresh_data()),
        ).props("outlined dense dark").classes("w-full")
        ui.switch(
            "Auto-Refresh Live DB (1s)",
            value=state["auto_refresh"],
            on_change=lambda e: state.update(auto_refresh=e.value),
        ).classes("text-sm text-slate-300")

        ui.button("Refresh Now", icon="refresh", on_click=refresh_data).props("unelevated color=emerald-6").classes("w-full")
        ui.button(
            "Export Processed CSV", icon="download",
            on_click=lambda: ui.download(
                state["df"].to_csv(index=False).encode("utf-8"),
                "grain_spoilage_digital_twin.csv",
            ) if not state["df"].empty else ui.notify("No data to export", type="warning"),
        ).props("outline color=slate-4").classes("w-full")

    # --- Main Workspace ---
    @ui.refreshable
    def render_dashboard() -> None:
        df = state["df"]
        if df.empty:
            with ui.card().classes("hub-card w-full p-8 items-center text-center"):
                ui.icon("sensors", size="48px").classes("text-slate-500 mb-2")
                ui.label(f"Listening for ESP32 Telemetry at {endpoint_url}").classes("text-lg font-semibold text-slate-200")
                ui.label("Power on your ESP32 node or switch to 'Simulated 18-Container Trial' in the left panel.").classes("text-sm text-slate-400")
            return

        latest = df.groupby("container_id").tail(1).sort_values("container_id")

        # KPI Summary Strip
        with ui.grid(columns=4).classes("w-full gap-4 mb-5"):
            kpis = [
                ("Active Containers", len(latest), "inventory_2", "#38bdf8"),
                ("Safe", int((latest["stage1_class"] == "Safe").sum()), "check_circle", "#10b981"),
                ("At Risk", int((latest["stage1_class"] == "At risk").sum()), "warning", "#f59e0b"),
                ("Spoiling", int((latest["stage1_class"] == "Spoiling").sum()), "dangerous", "#ef4444"),
            ]
            for title, val, icon_name, accent in kpis:
                with ui.card().classes("hub-card p-4").style(f"border-top: 3px solid {accent};"):
                    with ui.row().classes("w-full items-center justify-between"):
                        with ui.column().classes("gap-0"):
                            ui.label(title).classes("text-xs uppercase tracking-wider text-slate-400")
                            ui.label(str(val)).classes("text-3xl font-bold text-slate-100 mt-1")
                        ui.icon(icon_name, size="32px").style(f"color: {accent}; opacity: 0.85;")

        # Persistent Navigation Tabs
        with ui.tabs(
            value=state["active_tab"],
            on_change=lambda e: state.update(active_tab=e.value),
        ).classes("w-full bg-[#0f172a] rounded-lg border border-slate-800 px-2").props("active-color=emerald-4 indicator-color=emerald-4 align=left") as tabs:
            ui.tab("board", label="Status Board", icon="grid_view")
            ui.tab("telemetry", label="Container Telemetry", icon="show_chart")
            ui.tab("twin", label="Digital Twin & What-If", icon="view_in_ar")
            ui.tab("ml", label="Stage 1 vs Stage 2 ML", icon="psychology")

        with ui.tab_panels(tabs, value=state["active_tab"]).classes("w-full bg-transparent p-0 pt-4"):
            # --- TAB 1: Status Board ---
            with ui.tab_panel("board").classes("p-0"):
                with ui.row().classes("w-full items-center justify-between mb-4"):
                    crops = ["All"] + sorted(latest["crop"].unique().tolist())
                    ui.select(
                        crops, label="Filter by Crop", value=state["selected_crop"],
                        on_change=lambda e: (state.update(selected_crop=e.value), render_dashboard.refresh()),
                    ).props("outlined dense dark").classes("w-56")
                    filtered = latest if state["selected_crop"] == "All" else latest[latest["crop"] == state["selected_crop"]]
                    ui.label(f"Showing {len(filtered)} containers").classes("text-xs text-slate-400")

                with ui.grid(columns=3).classes("w-full gap-4"):
                    for _, row in filtered.iterrows():
                        cid = row["container_id"]
                        status = row["stage1_class"]
                        meta = STATUS_META[status]
                        is_muted = ACTUATOR_STATE["global_mute"] or (cid in ACTUATOR_STATE["muted_containers"])

                        with ui.card().classes("hub-card p-4").style(f"border-left: 4px solid {meta['hex']};"):
                            with ui.row().classes("w-full items-center justify-between mb-1"):
                                ui.label(cid).classes("text-base font-bold text-slate-100")
                                with ui.row().classes("items-center gap-1"):
                                    ui.button(
                                        icon="volume_off" if is_muted else "volume_up",
                                        on_click=lambda c=cid: toggle_container_mute(c),
                                    ).props(f"flat round dense size=sm color={'rose-4' if is_muted else 'grey-4'}")
                                    with ui.row().classes("items-center gap-1 px-2.5 py-0.5 rounded-full").style(
                                        f"background:{meta['bg']}; color:{meta['hex']}; border: 1px solid {meta['hex']}44;"
                                    ):
                                        ui.icon(meta["icon"], size="14px")
                                        ui.label(status).classes("text-xs font-semibold")

                            ui.label(f"{row['crop'].replace('_', ' ').title()}  •  {row['moisture_level'].replace('_', ' ').title()}").classes("text-xs text-slate-400 mb-3")

                            with ui.grid(columns=2).classes("w-full gap-2"):
                                with ui.column().classes("metric-box gap-0"):
                                    ui.label("Humidity / Temp").classes("text-[11px] text-slate-400")
                                    ui.label(f"{row['rh_pct']:.1f}%  |  {row['temp_C']:.1f}°C").classes("text-sm font-semibold text-slate-100")
                                with ui.column().classes("metric-box gap-0"):
                                    ui.label("Est. Kernel Moisture").classes("text-[11px] text-slate-400")
                                    ui.label(f"{row['emc_wb_pct']:.1f}% wb").classes("text-sm font-semibold text-sky-300")
                                with ui.column().classes("metric-box gap-0"):
                                    ui.label("MQ135 Shift (ΔV)").classes("text-[11px] text-slate-400")
                                    ui.label(f"{row['mq135_delta_V']:+.3f} V").classes("text-sm font-semibold text-violet-300")
                                with ui.column().classes("metric-box gap-0"):
                                    ui.label("Est. Safe Life (RSSL)").classes("text-[11px] text-slate-400")
                                    ui.label(f"{row['rssl_days']:.0f} days").classes("text-sm font-semibold text-amber-300")

            # --- TAB 2: Container Telemetry ---
            with ui.tab_panel("telemetry").classes("p-0"):
                cids = sorted(df["container_id"].unique().tolist())
                sel_cid = state["selected_cid"]
                cdf = df[df["container_id"] == sel_cid]
                cur = cdf.iloc[-1]
                cur_meta = STATUS_META[cur["stage1_class"]]
                sel_muted = ACTUATOR_STATE["global_mute"] or (sel_cid in ACTUATOR_STATE["muted_containers"])

                with ui.row().classes("w-full items-center justify-between mb-4"):
                    ui.select(
                        cids, label="Select Container", value=sel_cid,
                        on_change=lambda e: (state.update(selected_cid=e.value), render_dashboard.refresh()),
                    ).props("outlined dense dark").classes("w-64")

                    with ui.row().classes("items-center gap-3"):
                        ui.button(
                            "Buzzer Muted" if sel_muted else "Mute Buzzer",
                            icon="volume_off" if sel_muted else "volume_up",
                            on_click=lambda c=sel_cid: toggle_container_mute(c),
                        ).props(f"{'unelevated color=rose-7' if sel_muted else 'outline color=slate-4'} dense")
                        with ui.row().classes("items-center gap-2 px-3 py-1 rounded-full").style(
                            f"background:{cur_meta['bg']}; color:{cur_meta['hex']}; border: 1px solid {cur_meta['hex']}55;"
                        ):
                            ui.icon(cur_meta["icon"], size="18px")
                            ui.label(f"Stage 1 Status: {cur['stage1_class']}").classes("text-sm font-bold")

                with ui.grid(columns=3).classes("w-full gap-4 mb-4"):
                    with ui.card().classes("hub-card p-2"):
                        ui.plotly(make_gauge(
                            "Relative Humidity (DHT22)", float(cur["rh_pct"]), 0, 100, "%", "#10b981",
                            [{"range": [0, 65], "color": "rgba(16,185,129,0.15)"},
                             {"range": [65, 75], "color": "rgba(245,158,11,0.20)"},
                             {"range": [75, 100], "color": "rgba(239,68,68,0.22)"}],
                            threshold=65.0,
                        )).classes("w-full")
                    with ui.card().classes("hub-card p-2"):
                        ui.plotly(make_gauge(
                            "Headspace Temperature (DHT22)", float(cur["temp_C"]), 0, 50, " °C", "#f97316",
                            [{"range": [0, 25], "color": "rgba(56,189,248,0.15)"},
                             {"range": [25, 35], "color": "rgba(249,115,22,0.18)"},
                             {"range": [35, 50], "color": "rgba(239,68,68,0.22)"}],
                        )).classes("w-full")
                    with ui.card().classes("hub-card p-2"):
                        ui.plotly(make_gauge(
                            "MQ135 Odour Shift (ΔV)", float(cur["mq135_delta_V"]), -0.2, 1.5, " V", "#a78bfa",
                            [{"range": [-0.2, 0.15], "color": "rgba(16,185,129,0.15)"},
                             {"range": [0.15, 0.45], "color": "rgba(245,158,11,0.20)"},
                             {"range": [0.45, 1.5], "color": "rgba(239,68,68,0.22)"}],
                        )).classes("w-full")

                with ui.grid(columns=5).classes("w-full gap-3 mb-4"):
                    stats = [
                        ("MQ135 Raw Voltage", f"{cur['mq135_V']:.3f} V", "text-violet-300"),
                        ("MQ135 Rise Rate", f"{cur['mq_rate_V_day']:+.4f} V/day", "text-rose-300"),
                        ("Exposure ≥65% RH", f"{cur['hrs_above_65rh']:.2f} hrs", "text-amber-300"),
                        ("RH Min / Max", f"{cdf['rh_pct'].min():.1f}% / {cdf['rh_pct'].max():.1f}%", "text-emerald-300"),
                        ("Logged Samples", f"{len(cdf)} pts", "text-sky-300"),
                    ]
                    for lbl, val, clr in stats:
                        with ui.column().classes("metric-box gap-0"):
                            ui.label(lbl).classes("text-[11px] uppercase tracking-wider text-slate-400")
                            ui.label(val).classes(f"text-base font-bold {clr}")

                is_live = "dt" in cdf.columns
                x_vals = cdf["dt"] if is_live else cdf["day"]
                x_title = "Timestamp (Local Time)" if is_live else "Storage Time (days)"
                ctrl_val = cdf["ctrl_mq_rate_V_day"].iloc[0]

                fig = make_subplots(
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                    subplot_titles=("DHT22 Relative Humidity (%) & Temperature (°C)", "MQ135 Odour Shift (ΔV) & Daily Rise Rate"),
                    specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
                )
                fig.add_trace(go.Scatter(x=x_vals, y=cdf["rh_pct"], name="RH (%)", mode="lines+markers" if len(cdf) < 40 else "lines", line=dict(color="#10b981", width=2.2)), row=1, col=1, secondary_y=False)
                fig.add_hline(y=65.0, line_dash="dash", line_color="#f59e0b", annotation_text="65% Mould Risk", row=1, col=1, secondary_y=False)
                fig.add_trace(go.Scatter(x=x_vals, y=cdf["temp_C"], name="Temp (°C)", mode="lines+markers" if len(cdf) < 40 else "lines", line=dict(color="#f97316", width=1.8)), row=1, col=1, secondary_y=True)
                fig.add_trace(go.Scatter(x=x_vals, y=cdf["mq_smooth_V"], name="MQ135 ΔV (V)", mode="lines+markers" if len(cdf) < 40 else "lines", line=dict(color="#a78bfa", width=2.2)), row=2, col=1, secondary_y=False)
                fig.add_trace(go.Scatter(x=x_vals, y=cdf["mq_rate_V_day"], name="MQ135 Rate (V/day)", line=dict(color="#ef4444", dash="dot", width=1.8)), row=2, col=1, secondary_y=True)
                fig.add_hline(y=2.0 * ctrl_val, line_dash="dash", line_color="#ef4444", annotation_text="2× Dry Control Rate", row=2, col=1, secondary_y=True)
                fig.update_layout(height=540, template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0f172a", hovermode="x unified", margin=dict(t=45, b=35, l=50, r=50))
                fig.update_xaxes(title_text=x_title, row=2, col=1)
                with ui.card().classes("hub-card w-full p-3"):
                    ui.plotly(fig).classes("w-full")

            # --- TAB 3: DIGITAL TWIN & WHAT-IF SIMULATOR ---
            with ui.tab_panel("twin").classes("p-0"):
                cids = sorted(df["container_id"].unique().tolist())
                sel_cid = state["selected_cid"]
                cur = df[df["container_id"] == sel_cid].iloc[-1]
                crop = cur["crop"]
                fao_limit = CROP_PHYSICS.get(crop, CROP_PHYSICS["groundnut"])["fao_safe_mc_wb"]

                aeration_rh_drop = -8.0 if state["sim_aeration"] else 0.0
                sim_T = float(np.clip(cur["temp_C"] + state["sim_dT"], 5.0, 55.0))
                sim_RH = float(np.clip(cur["rh_pct"] + state["sim_dRH"] + aeration_rh_drop, 10.0, 99.0))
                sim_aw = sim_RH / 100.0
                sim_emc = calc_emc_wb(sim_RH, sim_T, crop)
                sim_rssl = calc_rssl_days(sim_RH, sim_T, float(cur["hrs_above_65rh"]), float(cur["mq_rate_V_day"]))
                sim_status = "Spoiling" if (sim_RH >= 75.0 or sim_rssl < 7.0) else ("At risk" if sim_RH >= 65.0 else "Safe")

                fan_live_on = (
                    ACTUATOR_STATE["last_fan_cmd"].get(sel_cid, cur["rh_pct"] >= 65.0)
                    if ACTUATOR_STATE["fan_auto"]
                    else ACTUATOR_STATE["fan_manual_on"]
                )

                with ui.row().classes("w-full items-center justify-between mb-4"):
                    ui.select(
                        cids, label="Digital Twin Target Container", value=sel_cid,
                        on_change=lambda e: (state.update(selected_cid=e.value), render_dashboard.refresh()),
                    ).props("outlined dense dark").classes("w-64")

                    with ui.row().classes("items-center gap-3"):
                        mode_tag = "AUTO" if ACTUATOR_STATE["fan_auto"] else "OVERRIDE"
                        ui.badge(
                            f"Relay ({mode_tag}): {'ON' if fan_live_on else 'OFF'}",
                            color="sky" if fan_live_on else "grey",
                        ).classes("text-xs px-3 py-1")

                        override_is_on = (not ACTUATOR_STATE["fan_auto"]) and ACTUATOR_STATE["fan_manual_on"]
                        ui.button(
                            "Force Relay OFF" if override_is_on else "Force Relay ON",
                            icon="power_settings_new",
                            on_click=toggle_relay_override,
                        ).props(f"{'unelevated color=rose-7' if override_is_on else 'outline color=amber-4'} dense")

                with ui.grid(columns=2).classes("w-full gap-4"):
                    with ui.card().classes("hub-card p-4"):
                        ui.label("3D Cyber-Physical Container Twin").classes("text-base font-bold text-slate-100")
                        ui.label("Drag to rotate • Color reflects live/simulated spoilage risk").classes("text-xs text-slate-400 mb-2")
                        ui.plotly(make_3d_container_twin(
                            sim_RH, sim_T, sim_emc, sim_status,
                            fan_on=(fan_live_on or state["sim_aeration"]), crop=crop
                        )).classes("w-full")

                    with ui.card().classes("hub-card p-4 gap-4"):
                        ui.label("Biophysical State & What-If Simulator").classes("text-base font-bold text-slate-100")

                        with ui.grid(columns=2).classes("w-full gap-3"):
                            with ui.column().classes("metric-box gap-0"):
                                ui.label("Est. Kernel Moisture (EMC)").classes("text-[11px] text-slate-400")
                                mc_clr = "text-rose-400" if sim_emc > fao_limit else "text-emerald-400"
                                ui.label(f"{sim_emc:.2f}% wb").classes(f"text-xl font-bold {mc_clr}")
                                ui.label(f"FAO Safe Limit: ≤ {fao_limit:.1f}%").classes("text-[11px] text-slate-400")

                            with ui.column().classes("metric-box gap-0"):
                                ui.label("Remaining Safe Life (RSSL)").classes("text-[11px] text-slate-400")
                                rssl_clr = "text-rose-400" if sim_rssl < 14 else ("text-amber-400" if sim_rssl < 45 else "text-emerald-400")
                                ui.label(f"{sim_rssl:.1f} days").classes(f"text-xl font-bold {rssl_clr}")
                                ui.label(f"Water Activity (aw): {sim_aw:.3f}").classes("text-[11px] text-slate-400")

                        ui.separator().classes("bg-slate-800")

                        ui.label(f"What-If Ambient Temp Shift: {state['sim_dT']:+.1f} °C (Sim: {sim_T:.1f} °C)").classes("text-xs text-slate-300")
                        ui.slider(min=-10, max=15, step=0.5, value=state["sim_dT"],
                                  on_change=lambda e: (state.update(sim_dT=float(e.value)), render_dashboard.refresh())).props("color=orange")

                        ui.label(f"What-If Headspace RH Shift: {state['sim_dRH']:+.1f}% (Sim: {sim_RH:.1f}%)").classes("text-xs text-slate-300")
                        ui.slider(min=-20, max=25, step=1.0, value=state["sim_dRH"],
                                  on_change=lambda e: (state.update(sim_dRH=float(e.value)), render_dashboard.refresh())).props("color=emerald")

                        with ui.row().classes("w-full items-center justify-between"):
                            ui.switch(
                                "Simulate Aeration Fan Drying (-8% RH)",
                                value=state["sim_aeration"],
                                on_change=lambda e: (state.update(sim_aeration=e.value), render_dashboard.refresh()),
                            ).classes("text-sm text-sky-300")
                            ui.button(
                                "Reset Sliders", icon="restart_alt",
                                on_click=lambda: (state.update(sim_dT=0.0, sim_dRH=0.0, sim_aeration=False), render_dashboard.refresh()),
                            ).props("flat dense size=sm color=grey-4")

            # --- TAB 4: Stage 1 vs Stage 2 ML ---
            with ui.tab_panel("ml").classes("p-0"):
                if "lab_class" not in df.columns:
                    ui.label("Live Stage 1 (Rules) vs. Stage 2 (Random Forest Inference)").classes("text-base font-bold text-slate-100 mb-1")
                    ui.label("Using reference Random Forest trained on the 18-container trial baseline until laboratory ground-truth labels are logged.").classes("text-xs text-slate-400 mb-4")

                    X_live = np.nan_to_num(latest[FEATURES].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
                    rf_live_preds = REFERENCE_RF.predict(X_live)
                    rf_probs = REFERENCE_RF.predict_proba(X_live)
                    rf_classes = list(REFERENCE_RF.classes_)

                    with ui.grid(columns=2).classes("w-full gap-4 mb-4"):
                        for i, (_, row) in enumerate(latest.iterrows()):
                            s1 = row["stage1_class"]
                            s2 = rf_live_preds[i]
                            probs = {c: rf_probs[i][rf_classes.index(c)] * 100.0 for c in CLASSES}
                            with ui.card().classes("hub-card p-4"):
                                ui.label(f"{row['container_id']} ({row['crop']})").classes("text-base font-bold text-slate-100 mb-2")
                                with ui.grid(columns=2).classes("w-full gap-3 mb-3"):
                                    with ui.column().classes("metric-box gap-0"):
                                        ui.label("Stage 1: Rules").classes("text-[11px] text-slate-400")
                                        ui.label(s1).style(f"color:{STATUS_META[s1]['hex']};").classes("text-base font-bold")
                                    with ui.column().classes("metric-box gap-0"):
                                        ui.label("Stage 2: Random Forest").classes("text-[11px] text-slate-400")
                                        ui.label(s2).style(f"color:{STATUS_META[s2]['hex']};").classes("text-base font-bold")

                                p_fig = px.bar(
                                    x=[probs[c] for c in CLASSES], y=CLASSES, orientation="h",
                                    color=CLASSES, color_discrete_map={c: STATUS_META[c]["hex"] for c in CLASSES},
                                    labels={"x": "Confidence (%)", "y": ""},
                                )
                                p_fig.update_layout(height=170, showlegend=False, template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0f172a", xaxis_range=[0, 100], margin=dict(t=10, b=25, l=60, r=15))
                                ui.plotly(p_fig).classes("w-full")

                    f_imp = px.bar(
                        x=REFERENCE_FEAT_IMP.values, y=REFERENCE_FEAT_IMP.index, orientation="h",
                        title="Reference Random Forest Sensor Feature Importance",
                        labels={"x": "Mean Decrease in Impurity", "y": "Feature"},
                    )
                    f_imp.update_layout(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0f172a", height=320, margin=dict(t=45, b=25))
                    with ui.card().classes("hub-card w-full p-4"):
                        ui.plotly(f_imp).classes("w-full")
                else:
                    rf_preds, feat_imp = run_stage2_loco_rf(df)

                    def _metrics(y_true, y_pred):
                        cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
                        return cm, cm[2, 2] / max(cm[2, :].sum(), 1) * 100.0, cm[0, 1:].sum() / max(cm[0, :].sum(), 1) * 100.0

                    cm1, sc1, fa1 = _metrics(df["lab_class"], df["stage1_class"])
                    cm2, sc2, fa2 = _metrics(df["lab_class"], rf_preds)

                    with ui.grid(columns=2).classes("w-full gap-4"):
                        with ui.card().classes("hub-card p-4"):
                            ui.label("Stage 1: Transparent Rules").classes("text-base font-bold text-slate-100")
                            ui.label(f"Spoiling Caught: {sc1:.1f}%  |  False Alarm Rate: {fa1:.1f}%").classes("text-xs text-slate-400 mb-2")
                            f1 = px.imshow(cm1, x=CLASSES, y=CLASSES, text_auto=True, color_continuous_scale="Blues")
                            f1.update_layout(template="plotly_dark", paper_bgcolor="#111827", height=330, margin=dict(t=20, b=20))
                            ui.plotly(f1).classes("w-full")

                        with ui.card().classes("hub-card p-4"):
                            ui.label("Stage 2: Random Forest (LOCO-CV)").classes("text-base font-bold text-slate-100")
                            ui.label(f"Spoiling Caught: {sc2:.1f}%  |  False Alarm Rate: {fa2:.1f}%").classes("text-xs text-slate-400 mb-2")
                            f2 = px.imshow(cm2, x=CLASSES, y=CLASSES, text_auto=True, color_continuous_scale="Greens")
                            f2.update_layout(template="plotly_dark", paper_bgcolor="#111827", height=330, margin=dict(t=20, b=20))
                            ui.plotly(f2).classes("w-full")

                    f_imp = px.bar(
                        x=feat_imp.values, y=feat_imp.index, orientation="h",
                        title="Random Forest Sensor Feature Importance",
                        labels={"x": "Mean Decrease in Impurity", "y": "Feature"},
                    )
                    f_imp.update_layout(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0f172a", height=340, margin=dict(t=45, b=25))
                    with ui.card().classes("hub-card w-full p-4 mt-4"):
                        ui.plotly(f_imp).classes("w-full")

    render_dashboard()
    refresh_data()

    # 1-second auto-refresh for live ESP32 telemetry
    ui.timer(1.0, lambda: refresh_data() if (state["mode"] == "Live ESP32 Wi-Fi DB" and state["auto_refresh"]) else None)


if __name__ in {"__main__", "__mp_main__"}:
    init_db()
    ui.run(
        host=HOST,
        port=PORT,
        title="Grain Spoilage Digital Twin Hub",
        native=True,
        window_size=(1360, 880),
        reload=False,
    )