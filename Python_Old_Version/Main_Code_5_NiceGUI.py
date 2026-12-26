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

# Remote buzzer mute state (sent back to ESP32 on every POST /telemetry)
BUZZER_STATE = {
    "global_mute": False,
    "muted_containers": set(),
}


# ==========================================
# 1. SQLITE STORAGE & WI-FI TELEMETRY API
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
    """Wireless HTTP POST endpoint for ESP32 nodes with remote buzzer mute reply."""
    try:
        pkt = await request.json()
        now_iso = datetime.now().isoformat(timespec="seconds")
        cid = pkt["container_id"]

        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                INSERT INTO telemetry (
                    iso_time, timestamp_ms, container_id, crop, moisture_level,
                    temp_C, rh_pct, hrs_above_65rh, mq135_V, mq135_delta_V
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                now_iso, pkt.get("timestamp_ms"), cid,
                pkt["crop"], pkt.get("moisture_level", "unknown"),
                pkt.get("temp_C"), pkt.get("rh_pct"), pkt.get("hrs_above_65rh"),
                pkt.get("mq135_V"), pkt.get("mq135_delta_V"),
            ))
            conn.commit()

        is_muted = BUZZER_STATE["global_mute"] or (cid in BUZZER_STATE["muted_containers"])
        return JSONResponse({"status": "ok", "buzzer_muted": is_muted}, status_code=200)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


# ==========================================
# 2. DATA PROCESSING & ML PIPELINE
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

            # Prevent divide-by-zero when two packets share the same timestamp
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
    return df


DEMO_DF = generate_demo_trial_data(n_days=90)
DEMO_PROC = process_telemetry(DEMO_DF, fallback_ctrl_mq_rate=0.002)

# Pre-train reference Random Forest for live ESP32 inference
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
        gauge_cfg["threshold"] = {
            "line": {"color": "#ef4444", "width": 3},
            "thickness": 0.8,
            "value": threshold,
        }
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": suffix, "font": {"size": 26, "color": "#f1f5f9"}},
        title={"text": title, "font": {"size": 13, "color": "#94a3b8"}},
        gauge=gauge_cfg,
    ))
    fig.update_layout(
        height=210, template="plotly_dark",
        paper_bgcolor="#111827", margin=dict(t=35, b=10, l=22, r=22),
    )
    return fig


# ==========================================
# 3. PROFESSIONAL DESKTOP UI (NICEGUI)
# ==========================================
@ui.page("/")
def main_page() -> None:
    ui.dark_mode().enable()
    ui.add_head_html("""
        <style>
            body { background-color: #0b1120; font-family: 'Segoe UI', system-ui, sans-serif; }
            .hub-card {
                background: #111827;
                border: 1px solid #1f2937;
                border-radius: 12px;
            }
            .metric-box {
                background: #0f172a;
                border: 1px solid #1e293b;
                border-radius: 8px;
                padding: 8px 10px;
            }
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
        "df": pd.DataFrame(),
    }

    def toggle_container_mute(cid: str) -> None:
        if cid in BUZZER_STATE["muted_containers"]:
            BUZZER_STATE["muted_containers"].remove(cid)
            ui.notify(f"{cid}: Buzzer unmuted (applies on next packet)", type="positive")
        else:
            BUZZER_STATE["muted_containers"].add(cid)
            ui.notify(f"{cid}: Buzzer muted (applies on next packet)", type="warning")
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
                ui.label("GRAIN SPOILAGE CONTROL HUB").classes("text-sm font-bold tracking-wider text-slate-100")
                ui.label("ESP32 Wireless Telemetry • DHT22 + MQ135 + Alarm").classes("text-xs text-slate-400")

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
    with ui.left_drawer(value=True).classes("bg-[#0f172a] border-r border-slate-800 p-5 gap-5").props("width=270"):
        ui.label("DATA SOURCE").classes("text-xs font-bold tracking-widest text-slate-400")
        ui.radio(
            ["Live ESP32 Wi-Fi DB", "Simulated 18-Container Trial"],
            value=state["mode"],
            on_change=lambda e: (state.update(mode=e.value), refresh_data()),
        ).classes("text-sm")

        ui.separator().classes("bg-slate-800")

        ui.label("CALIBRATION").classes("text-xs font-bold tracking-widest text-slate-400")
        ui.number(
            label="Dry-Control MQ135 Rate (V/day)",
            value=state["fallback_ctrl_rate"],
            min=0.0005, max=0.1, step=0.0005, format="%.4f",
            on_change=lambda e: (state.update(fallback_ctrl_rate=float(e.value or 0.002)), refresh_data()),
        ).props("outlined dense dark").classes("w-full")

        ui.switch(
            "Auto-Refresh Live DB (10s)",
            value=state["auto_refresh"],
            on_change=lambda e: state.update(auto_refresh=e.value),
        ).classes("text-sm text-slate-300")

        ui.separator().classes("bg-slate-800")

        ui.label("ALARM & ACTIONS").classes("text-xs font-bold tracking-widest text-slate-400")
        ui.switch(
            "Mute All Buzzers",
            value=BUZZER_STATE["global_mute"],
            on_change=lambda e: (
                BUZZER_STATE.update(global_mute=e.value),
                ui.notify(
                    "All node buzzers muted (applies on next packet)" if e.value else "Global buzzer mute cleared",
                    type="warning" if e.value else "positive",
                ),
                render_dashboard.refresh(),
            ),
        ).classes("text-sm text-rose-300 font-semibold")

        ui.button("Refresh Now", icon="refresh", on_click=refresh_data).props("unelevated color=emerald-6").classes("w-full")
        ui.button(
            "Export Processed CSV",
            icon="download",
            on_click=lambda: ui.download(
                state["df"].to_csv(index=False).encode("utf-8"),
                "grain_spoilage_processed.csv",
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
                        is_muted = BUZZER_STATE["global_mute"] or (cid in BUZZER_STATE["muted_containers"])

                        with ui.card().classes("hub-card p-4").style(f"border-left: 4px solid {meta['hex']};"):
                            with ui.row().classes("w-full items-center justify-between mb-1"):
                                ui.label(cid).classes("text-base font-bold text-slate-100")
                                with ui.row().classes("items-center gap-1"):
                                    ui.button(
                                        icon="volume_off" if is_muted else "volume_up",
                                        on_click=lambda c=cid: toggle_container_mute(c),
                                    ).props(f"flat round dense size=sm color={'rose-4' if is_muted else 'grey-4'}").tooltip(
                                        "Buzzer Muted (click to unmute)" if is_muted else "Mute this container's buzzer"
                                    )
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
                                    ui.label("MQ135 Shift (ΔV)").classes("text-[11px] text-slate-400")
                                    ui.label(f"{row['mq135_delta_V']:+.3f} V").classes("text-sm font-semibold text-violet-300")
                                with ui.column().classes("metric-box gap-0"):
                                    ui.label("MQ135 Rise Rate").classes("text-[11px] text-slate-400")
                                    ui.label(f"{row['mq_rate_V_day']:.4f} V/day").classes("text-sm font-semibold text-slate-100")
                                with ui.column().classes("metric-box gap-0"):
                                    ui.label("Exposure ≥65% RH").classes("text-[11px] text-slate-400")
                                    ui.label(f"{row['hrs_above_65rh']:.0f} hrs").classes("text-sm font-semibold text-amber-300")

            # --- TAB 2: Container Telemetry (Gauges + Stats + Graphs) ---
            with ui.tab_panel("telemetry").classes("p-0"):
                cids = sorted(df["container_id"].unique().tolist())
                sel_cid = state["selected_cid"]
                cdf = df[df["container_id"] == sel_cid]
                cur = cdf.iloc[-1]
                cur_meta = STATUS_META[cur["stage1_class"]]
                sel_muted = BUZZER_STATE["global_mute"] or (sel_cid in BUZZER_STATE["muted_containers"])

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

                # Row 1: 3 Live Radial Gauges
                with ui.grid(columns=3).classes("w-full gap-4 mb-4"):
                    with ui.card().classes("hub-card p-2"):
                        g_rh = make_gauge(
                            "Relative Humidity (DHT22)", float(cur["rh_pct"]), 0, 100, "%", "#10b981",
                            steps=[
                                {"range": [0, 65], "color": "rgba(16,185,129,0.15)"},
                                {"range": [65, 75], "color": "rgba(245,158,11,0.20)"},
                                {"range": [75, 100], "color": "rgba(239,68,68,0.22)"},
                            ],
                            threshold=65.0,
                        )
                        ui.plotly(g_rh).classes("w-full")

                    with ui.card().classes("hub-card p-2"):
                        g_temp = make_gauge(
                            "Headspace Temperature (DHT22)", float(cur["temp_C"]), 0, 50, " °C", "#f97316",
                            steps=[
                                {"range": [0, 25], "color": "rgba(56,189,248,0.15)"},
                                {"range": [25, 35], "color": "rgba(249,115,22,0.18)"},
                                {"range": [35, 50], "color": "rgba(239,68,68,0.22)"},
                            ],
                        )
                        ui.plotly(g_temp).classes("w-full")

                    with ui.card().classes("hub-card p-2"):
                        g_mq = make_gauge(
                            "MQ135 Odour Shift (ΔV)", float(cur["mq135_delta_V"]), -0.2, 1.5, " V", "#a78bfa",
                            steps=[
                                {"range": [-0.2, 0.15], "color": "rgba(16,185,129,0.15)"},
                                {"range": [0.15, 0.45], "color": "rgba(245,158,11,0.20)"},
                                {"range": [0.45, 1.5], "color": "rgba(239,68,68,0.22)"},
                            ],
                        )
                        ui.plotly(g_mq).classes("w-full")

                # Row 2: Compact Live Readings Strip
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

                # Row 3: Dual-Panel Time-Series Charts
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

                fig.update_layout(
                    height=540, template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0f172a",
                    hovermode="x unified", margin=dict(t=45, b=35, l=50, r=50),
                )
                fig.update_xaxes(title_text=x_title, row=2, col=1)
                with ui.card().classes("hub-card w-full p-3"):
                    ui.plotly(fig).classes("w-full")

            # --- TAB 3: Stage 1 vs Stage 2 ML ---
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
                                p_fig.update_layout(
                                    height=170, showlegend=False, template="plotly_dark",
                                    paper_bgcolor="#111827", plot_bgcolor="#0f172a",
                                    xaxis_range=[0, 100], margin=dict(t=10, b=25, l=60, r=15),
                                )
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

    ui.timer(10.0, lambda: refresh_data() if (state["mode"] == "Live ESP32 Wi-Fi DB" and state["auto_refresh"]) else None)


if __name__ in {"__main__", "__mp_main__"}:
    init_db()
    ui.run(
        host=HOST,
        port=PORT,
        title="Grain Spoilage Control Hub",
        native=True,
        window_size=(1360, 860),
        reload=False,
    )