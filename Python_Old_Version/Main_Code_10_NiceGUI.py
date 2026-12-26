"""
================================================================================
PROJECT : Grain Spoilage Cyber-Physical Digital Twin Hub (ESP32 + ML + 3D CAD)
AUTHOR  : Dhruv UP — Dept. of Mechanical Engineering, Atria Institute of Technology
MODULE  : Main_Code_10_NiceGUI.py (Standalone Windows Desktop Application)
STACK   : Python 3.10+ | NiceGUI (WebView2) | FastAPI | SQLite (WAL) |
          Plotly 3D WebGL | NumPy | SciPy | Pandas | Scikit-Learn
================================================================================

ARCHITECTURAL OVERVIEW (FOR EVALUATORS)
---------------------------------------
This application serves as the cyber-physical Digital Twin host for post-harvest
grain storage monitoring (groundnut and green gram). It links physical ESP32
sensor nodes (DHT22 Temp/RH + MQ135 headspace gas + 5V aeration relay + buzzer)
to a local biophysical and machine-learning desktop hub across five subsystems:

  1. Bidirectional Wi-Fi Telemetry API (FastAPI + SQLite WAL):
     - Exposes POST /telemetry on LAN port 5000.
     - Persists incoming 1 Hz JSON packets in SQLite (Write-Ahead Logging mode
       for safe concurrent reads/writes) and returns closed-loop actuator JSON
       commands (`fan_on`, `buzzer_muted`) in the same HTTP 200 OK response.

  2. Biophysical Digital Twin Engine (ASABE D245.6 + RSSL):
     - Converts headspace Relative Humidity (%) and Temperature (°C) into
       estimated Kernel Equilibrium Moisture Content (% wet basis) using the
       Modified Henderson sorption isotherm with crop-specific constants.
     - Estimates Remaining Safe Storage Life (RSSL, days) from water activity
       (aw = RH / 100), thermal acceleration, cumulative exposure >= 65% RH,
       and headspace volatile odour rise rate (V/day).

  3. Persistent 3D CAD Digital Twin & Ansys Turbo Contour Engine (Pure-NumPy):
     - Parses user-uploaded Binary/ASCII .STL and Wavefront .OBJ CAD models
       without heavy external 3D libraries, normalizes bounding dimensions,
       applies vectorized XYZ Euler rotations, and projects an Ansys/Fluent-
       style Turbo scalar contour field (RH % or Temperature °C) across every
       mesh vertex with live aeration cooling and airflow vector cones.
     - Persists uploaded CAD files in `cad_assets/` and orientation/colormap
       preferences in `cad_config.json` across application restarts.

  4. Two-Stage Spoilage Detection Pipeline (Rules vs. Random Forest):
     - Stage 1 (Edge/Hub Transparent Rules): Savitzky-Golay smoothing of MQ135
       baseline shift (ΔV), daily derivative (V/day), and sustained >= 65% RH
       + 2x dry-control odour rate thresholds.
     - Stage 2 (Random Forest ML): 150-tree class-balanced Random Forest
       providing real-time confidence probabilities on live telemetry and
       Leave-One-Container-Out Cross-Validation (LOCO-CV) on trial datasets.

  5. Non-Flickering Native Desktop UI (NiceGUI + WebView2):
     - Separates the static navigation tab bar from `@ui.refreshable` workspace
       rendering so only the active tab redraws every 2 seconds while preserving
       3D WebGL camera orientation (`uirevision`).

CHANGELOG / REVISION HISTORY
----------------------------
  v1.0 - Initial web-based Streamlit prototype with simulated 18-container data.
  v4.0 - Migrated to standalone Windows Desktop Hub (NiceGUI / WebView2) with
         integrated FastAPI /telemetry endpoint and SQLite WAL persistence.
  v5.0 - Added Digital Twin physics (Modified Henderson EMC, RSSL forecasting),
         interactive 3D container twin, What-If simulator, and auto-fan logic.
  v6.0 - Added one-click manual Relay Override button (Auto vs. Forced ON/OFF).
  v7.0 - Upgraded to 1s ESP32 sync with 500-row rolling SQLite query; moved
         navigation tabs outside @ui.refreshable to eliminate UI flicker.
  v8.0 - Added persistent custom CAD (.stl/.obj) uploader, 3-axis orientation
         controls saved in cad_config.json, 3D camera uirevision lock, and
         evaluator-grade architecture documentation & inline comments.
  v8.1 - Added Ansys/Fluent-style Turbo 3D contour mapping (RH % and Temp °C)
         with live engineering colorbar and persistent colormap selection.
================================================================================
"""

import json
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

# ==============================================================================
# 0. GLOBAL CONFIGURATION & PERSISTENT STATE
# ==============================================================================
HOST = "0.0.0.0"
PORT = 5000
DB_PATH = Path("grain_spoilage.db")
CAD_DIR = Path("cad_assets")
CAD_CONFIG_PATH = Path("cad_config.json")

CLASSES = ["Safe", "At risk", "Spoiling"]
FEATURES = ["rh_pct", "temp_C", "hrs_above_65rh", "mq_smooth_V", "mq_rate_V_day", "crop_encoded"]

STATUS_META = {
    "Safe": {"hex": "#10b981", "bg": "rgba(16,185,129,0.14)", "icon": "check_circle"},
    "At risk": {"hex": "#f59e0b", "bg": "rgba(245,158,11,0.14)", "icon": "warning"},
    "Spoiling": {"hex": "#ef4444", "bg": "rgba(239,68,68,0.16)", "icon": "dangerous"},
}

# ASABE D245.6 Modified Henderson Sorption Isotherm constants & FAO safe moisture limits (% wet basis)
CROP_PHYSICS = {
    "groundnut": {"A": 6.5041e-4, "B": 1.4984, "C": 50.561, "fao_safe_mc_wb": 7.0},
    "green_gram": {"A": 2.0899e-5, "B": 1.8812, "C": 254.23, "fao_safe_mc_wb": 15.0},
}

# Bidirectional actuator state echoed to ESP32 nodes on every POST /telemetry response
ACTUATOR_STATE = {
    "global_mute": False,
    "muted_containers": set(),
    "fan_auto": True,           # Closed-loop mode: relay ON when RH >= 65% or Spoiling
    "fan_manual_on": False,     # Forced relay state when fan_auto is False
    "last_fan_cmd": {},         # Last commanded relay state per container_id
}

# In-memory cache of the persistent custom CAD mesh, orientation (deg), and colormap mode
CAD_STATE = {
    "file_path": None,          # Path string inside cad_assets/ (or None for default cylinder)
    "original_name": None,      # Original uploaded filename for UI display
    "rot_x_deg": 0.0,           # Roll rotation around X-axis (deg)
    "rot_y_deg": 0.0,           # Pitch rotation around Y-axis (deg)
    "rot_z_deg": 0.0,           # Yaw rotation around Z-axis (deg)
    "color_mode": "turbo_rh",   # "turbo_rh" | "turbo_temp" | "solid"
    "mesh": None,               # Cached tuple: (verts_norm [N,3], i, j, k)
}


# ==============================================================================
# 1. PERSISTENT CUSTOM CAD LOADER & 3D ORIENTATION ENGINE (PURE NUMPY)
# ==============================================================================
def _normalize_mesh_vertices(verts: np.ndarray) -> np.ndarray:
    """Center vertices at the origin (0,0,0) and scale max dimension to 2.0 units."""
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    span = float(np.max(vmax - vmin))
    scale = span if span > 1e-6 else 1.0
    return ((verts - center) * (2.0 / scale)).astype(np.float32)


def _parse_stl_bytes(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse Binary or ASCII .STL bytes into normalized (verts, i, j, k) arrays."""
    is_binary = False
    if len(data) >= 84:
        n_tri = int(np.frombuffer(data[80:84], dtype="<u4")[0])
        if n_tri > 0 and (84 + n_tri * 50 == len(data)):
            is_binary = True

    if is_binary:
        # Standard binary STL record: 12B normal + 3x12B vertices + 2B attribute = 50B
        stl_dtype = np.dtype([
            ("normal", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("v3", "<f4", (3,)),
            ("attr", "<u2"),
        ])
        records = np.frombuffer(data[84:], dtype=stl_dtype, count=n_tri)
        # Decimate very dense meshes (>20,000 triangles) to keep WebGL redraws smooth
        step = max(1, n_tri // 20000)
        records = records[::step]
        m = len(records)
        verts = np.empty((m * 3, 3), dtype=np.float32)
        verts[0::3] = records["v1"]
        verts[1::3] = records["v2"]
        verts[2::3] = records["v3"]
    else:
        # ASCII STL fallback parser
        text = data.decode("utf-8", errors="ignore")
        pts = []
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("vertex"):
                parts = s.split()
                if len(parts) >= 4:
                    pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        n_tri = len(pts) // 3
        if n_tri == 0:
            raise ValueError("Invalid STL file: no valid triangle vertices found.")
        verts = np.asarray(pts[: n_tri * 3], dtype=np.float32)
        step = max(1, n_tri // 20000)
        if step > 1:
            verts = verts.reshape(n_tri, 3, 3)[::step].reshape(-1, 3)
        m = len(verts) // 3

    verts = _normalize_mesh_vertices(verts)
    idx = np.arange(m * 3, dtype=np.int32)
    return verts, idx[0::3], idx[1::3], idx[2::3]


def _parse_obj_bytes(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse Wavefront .OBJ bytes (with polygon fan-triangulation) into (verts, i, j, k)."""
    text = data.decode("utf-8", errors="ignore")
    v_list, i_list, j_list, k_list = [], [], [], []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("v "):
            parts = s.split()
            if len(parts) >= 4:
                v_list.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif s.startswith("f "):
            tokens = s.split()[1:]
            face_idx = []
            for tok in tokens:
                if not tok:
                    continue
                raw_idx = int(tok.split("/")[0])
                face_idx.append(raw_idx - 1 if raw_idx > 0 else len(v_list) + raw_idx)
            for t_idx in range(1, len(face_idx) - 1):
                i_list.append(face_idx[0])
                j_list.append(face_idx[t_idx])
                k_list.append(face_idx[t_idx + 1])

    if not v_list or not i_list:
        raise ValueError("Invalid OBJ file: no vertices or faces found.")

    verts = _normalize_mesh_vertices(np.asarray(v_list, dtype=np.float32))
    i_arr = np.asarray(i_list, dtype=np.int32)
    j_arr = np.asarray(j_list, dtype=np.int32)
    k_arr = np.asarray(k_list, dtype=np.int32)
    step = max(1, len(i_arr) // 20000)
    return verts, i_arr[::step], j_arr[::step], k_arr[::step]


def load_cad_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch .stl or .obj file loading from disk."""
    raw = path.read_bytes()
    ext = path.suffix.lower()
    if ext == ".stl":
        return _parse_stl_bytes(raw)
    if ext == ".obj":
        return _parse_obj_bytes(raw)
    raise ValueError(f"Unsupported CAD format '{ext}'. Use .stl or .obj.")


def rotate_vertices_deg(verts: np.ndarray, rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Vectorized 3D Euler rotation (R = Rz @ Ry @ Rx) applied to (N, 3) vertices."""
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    R_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    R_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    R_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    R_total = R_z @ R_y @ R_x
    return verts @ R_total.T


def save_cad_config() -> None:
    """Persist custom CAD path, orientation angles, and colormap mode to cad_config.json."""
    cfg = {
        "file_path": CAD_STATE["file_path"],
        "original_name": CAD_STATE["original_name"],
        "rot_x_deg": float(CAD_STATE["rot_x_deg"]),
        "rot_y_deg": float(CAD_STATE["rot_y_deg"]),
        "rot_z_deg": float(CAD_STATE["rot_z_deg"]),
        "color_mode": CAD_STATE["color_mode"],
    }
    CAD_CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def init_cad_state() -> None:
    """Reload previously saved CAD model, orientation, and contour settings on startup."""
    CAD_DIR.mkdir(exist_ok=True)
    if not CAD_CONFIG_PATH.exists():
        return
    try:
        cfg = json.loads(CAD_CONFIG_PATH.read_text(encoding="utf-8"))
        CAD_STATE["rot_x_deg"] = float(cfg.get("rot_x_deg", 0.0))
        CAD_STATE["rot_y_deg"] = float(cfg.get("rot_y_deg", 0.0))
        CAD_STATE["rot_z_deg"] = float(cfg.get("rot_z_deg", 0.0))
        CAD_STATE["color_mode"] = cfg.get("color_mode", "turbo_rh")
        CAD_STATE["original_name"] = cfg.get("original_name")
        saved_path = cfg.get("file_path")
        if saved_path and Path(saved_path).exists():
            CAD_STATE["file_path"] = saved_path
            CAD_STATE["mesh"] = load_cad_mesh(Path(saved_path))
    except Exception:
        # Fall back cleanly to default procedural cylinder if config is corrupt
        CAD_STATE["file_path"] = None
        CAD_STATE["mesh"] = None


# ==============================================================================
# 2. BIOPHYSICAL DIGITAL TWIN ENGINE (EMC + RSSL + ANSYS TURBO 3D SCENE)
# ==============================================================================
def calc_emc_wb(rh_pct: float, temp_C: float, crop: str) -> float:
    """Modified Henderson sorption isotherm -> Kernel Moisture Content (% wet basis)."""
    p = CROP_PHYSICS.get(crop, CROP_PHYSICS["groundnut"])
    rh_dec = float(np.clip(rh_pct / 100.0, 0.01, 0.995))
    denom = max(p["A"] * (temp_C + p["C"]), 1e-9)
    mc_db = (-np.log(1.0 - rh_dec) / denom) ** (1.0 / p["B"])
    return float((100.0 * mc_db) / (100.0 + mc_db))


def calc_rssl_days(rh_pct: float, temp_C: float, hrs_above_65: float, mq_rate_V_day: float = 0.0) -> float:
    """Biophysical Remaining Safe Storage Life (days until fungal spoilage onset)."""
    aw = float(np.clip(rh_pct / 100.0, 0.01, 0.999))
    if aw < 0.65:
        base_days = 180.0
    else:
        accel = np.exp(18.0 * (aw - 0.65) + 0.08 * max(0.0, temp_C - 20.0))
        base_days = 120.0 / accel
    odour_penalty_days = max(0.0, mq_rate_V_day) * 200.0
    return float(max(0.0, base_days - (hrs_above_65 / 24.0) - odour_penalty_days))


def make_3d_container_twin(rh_pct: float, temp_C: float, emc_wb: float,
                           status: str, fan_on: bool, crop: str) -> go.Figure:
    """Render the 3D CAD mesh or default cylinder with Ansys Turbo CFD-style contours."""
    status_hex = STATUS_META[status]["hex"]
    mode = CAD_STATE.get("color_mode", "turbo_rh")
    fig = go.Figure()

    def _compute_ansys_field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, float, float, str]:
        """Vectorized 3D thermal/moisture contour field (core hotspot + vertical buoyancy)."""
        z_min, z_max = float(np.min(z)), float(np.max(z))
        z_norm = (z - z_min) / max(z_max - z_min, 1e-6)          # 0 = base, 1 = top headspace
        r = np.sqrt(x**2 + y**2)
        r_norm = r / max(float(np.max(r)), 1e-6)                  # 0 = core, 1 = outer wall

        # Respiration/moisture hotspot peaks in the core and upper-middle grain bed
        core_profile = (1.0 - 0.55 * r_norm**2) * (0.45 + 0.55 * np.sin(np.pi * np.clip(z_norm, 0.0, 1.0)))
        fan_cooling = -0.35 * z_norm if fan_on else 0.0

        if mode == "turbo_temp":
            field = temp_C + 4.5 * (core_profile - 0.5) + 4.0 * fan_cooling
            return field, 18.0, 42.0, "Temp (°C)"
        else:  # "turbo_rh"
            field = rh_pct + 9.0 * (core_profile - 0.5) + 8.0 * fan_cooling
            return field, 45.0, 85.0, "RH (%)"

    colorbar_cfg = dict(
        thickness=14, len=0.78, x=1.02,
        tickfont=dict(color="#cbd5e1", size=10),
        title_font=dict(color="#e2e8f0", size=11),
    )

    if CAD_STATE["mesh"] is not None:
        # --- Custom User CAD Mesh Mode (.STL / .OBJ) ---
        verts_base, i_idx, j_idx, k_idx = CAD_STATE["mesh"]
        verts_rot = rotate_vertices_deg(
            verts_base,
            CAD_STATE["rot_x_deg"],
            CAD_STATE["rot_y_deg"],
            CAD_STATE["rot_z_deg"],
        )
        vx, vy, vz = verts_rot[:, 0], verts_rot[:, 1], verts_rot[:, 2]
        z_top = float(vz.max())

        mesh_kwargs = dict(
            x=vx, y=vy, z=vz, i=i_idx, j=j_idx, k=k_idx,
            opacity=0.92, flatshading=False,
            lighting=dict(ambient=0.55, diffuse=0.80, specular=0.35, roughness=0.45),
            lightposition=dict(x=100, y=200, z=150),
            name=CAD_STATE["original_name"] or "Custom CAD Twin",
        )

        if mode == "solid":
            mesh_kwargs["color"] = status_hex
            mesh_kwargs["hovertemplate"] = (
                f"<b>{CAD_STATE['original_name'] or 'Custom CAD'}</b><br>"
                f"Status: {status}<br>RH: {rh_pct:.1f}% | Temp: {temp_C:.1f} °C<extra></extra>"
            )
        else:
            field_vals, cmin, cmax, unit_lbl = _compute_ansys_field(vx, vy, vz)
            mesh_kwargs.update(
                intensity=field_vals,
                intensitymode="vertex",
                colorscale="Turbo",
                cmin=cmin, cmax=cmax,
                showscale=True,
                colorbar={**colorbar_cfg, "title": unit_lbl},
                hovertemplate=(
                    f"<b>{CAD_STATE['original_name'] or 'Custom CAD'}</b><br>"
                    f"Local {unit_lbl}: %{{intensity:.1f}}<br>"
                    f"Est. EMC: {emc_wb:.1f}% wb<extra></extra>"
                ),
            )

        fig.add_trace(go.Mesh3d(**mesh_kwargs))
        probe_z, cone_z = z_top + 0.18, z_top + 0.30
    else:
        # --- Default Procedural Cylinder Container Mode ---
        theta = np.linspace(0, 2 * np.pi, 40)
        z_grain = np.linspace(0.0, 0.72, 16)
        T_g, Z_g = np.meshgrid(theta, z_grain)
        X_g, Y_g = np.cos(T_g), np.sin(T_g)

        z_air = np.linspace(0.72, 1.0, 6)
        T_a, Z_a = np.meshgrid(theta, z_air)
        X_a, Y_a = np.cos(T_a), np.sin(T_a)

        if mode == "solid":
            fig.add_trace(go.Surface(
                x=X_g, y=Y_g, z=Z_g, surfacecolor=np.full_like(Z_g, emc_wb),
                colorscale=[[0, status_hex], [1, status_hex]], showscale=False, opacity=0.88,
                hovertemplate=f"<b>{crop.title()} Grain Bed</b><br>Est. EMC: {emc_wb:.1f}% wb<extra></extra>",
            ))
        else:
            field_g, cmin, cmax, unit_lbl = _compute_ansys_field(X_g, Y_g, Z_g)
            fig.add_trace(go.Surface(
                x=X_g, y=Y_g, z=Z_g, surfacecolor=field_g,
                colorscale="Turbo", cmin=cmin, cmax=cmax, showscale=True,
                colorbar={**colorbar_cfg, "title": unit_lbl}, opacity=0.92,
                hovertemplate=f"<b>{crop.title()} Grain Bed</b><br>Local {unit_lbl}: %{{surfacecolor:.1f}}<extra></extra>",
            ))

        fig.add_trace(go.Surface(
            x=X_a, y=Y_a, z=Z_a, surfacecolor=np.full_like(Z_a, rh_pct),
            colorscale=[[0, "#38bdf8"], [1, "#38bdf8"]], showscale=False, opacity=0.20,
            hovertemplate=f"<b>Headspace Air</b><br>RH: {rh_pct:.1f}% | Temp: {temp_C:.1f} °C<extra></extra>",
        ))
        probe_z, cone_z = 0.88, 0.95

    # Sensor probe telemetry marker anchored above headspace / CAD top
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[probe_z], mode="markers+text",
        marker=dict(size=7, color="#f8fafc", line=dict(color=status_hex, width=3)),
        text=[f"DHT22+MQ135 ({rh_pct:.1f}% RH)"],
        textposition="top center", textfont=dict(color="#e2e8f0", size=11),
        name="Sensor Node",
    ))

    # Closed-loop aeration airflow vectors when fan relay is active
    if fan_on:
        fig.add_trace(go.Cone(
            x=[0, 0.35, -0.35], y=[0, 0, 0], z=[cone_z, cone_z - 0.1, cone_z - 0.1],
            u=[0, 0, 0], v=[0, 0, 0], w=[0.25, 0.2, 0.2],
            colorscale=[[0, "#38bdf8"], [1, "#38bdf8"]], showscale=False,
            sizemode="absolute", sizeref=0.2, name="Aeration Airflow",
        ))

    fig.update_layout(
        height=390, template="plotly_dark",
        paper_bgcolor="#111827", margin=dict(t=10, b=10, l=10, r=55),
        showlegend=False,
        uirevision="cad-twin-camera",  # Locks user's mouse-orbit camera across 2s refreshes
        scene=dict(
            bgcolor="#0f172a", aspectmode="data",
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.65, y=1.65, z=1.10)),
        ),
    )
    return fig


# ==============================================================================
# 3. SQLITE STORAGE & BIDIRECTIONAL ESP32 WI-FI API
# ==============================================================================
def init_db() -> None:
    """Initialize SQLite telemetry table with WAL journaling for concurrent reads/writes."""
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
    """Resolve active LAN IPv4 address for ESP32 SERVER_URL configuration."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@app.post("/telemetry")
async def receive_telemetry(request: Request) -> JSONResponse:
    """Ingest ESP32 JSON packet, log to SQLite, and return closed-loop actuator commands."""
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

        # Closed-loop relay & buzzer decision sent back inside HTTP 200 OK body
        is_muted = ACTUATOR_STATE["global_mute"] or (cid in ACTUATOR_STATE["muted_containers"])
        if ACTUATOR_STATE["fan_auto"]:
            fan_on = (rh_val >= 65.0) or (pkt.get("stage1_class") == "Spoiling")
        else:
            fan_on = ACTUATOR_STATE["fan_manual_on"]
        ACTUATOR_STATE["last_fan_cmd"][cid] = fan_on

        return JSONResponse({"status": "ok", "buzzer_muted": is_muted, "fan_on": fan_on}, status_code=200)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


# ==============================================================================
# 4. SIGNAL PROCESSING & TWO-STAGE ML PIPELINE
# ==============================================================================
def generate_demo_trial_data(n_days: int = 90) -> pd.DataFrame:
    """Generate synthetic 18-container (2 crops x 3 moisture x 3 reps) 90-day trial dataset."""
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
    """Fetch the latest 500 telemetry rows so 2-second UI redraws stay responsive."""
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
    """Apply Savitzky-Golay smoothing, daily MQ135 derivative, Stage 1 rules, and EMC/RSSL physics."""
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

    # Compare MQ135 odour rise rate against dry-control baseline
    ctrl = df[df["moisture_level"] == "dry_control"].groupby("crop")["mq_rate_V_day"].mean().to_dict()
    df["ctrl_mq_rate_V_day"] = df["crop"].map(ctrl).fillna(fallback_ctrl_mq_rate)

    cond_rh = df["rh_pct"] >= 65.0
    cond_fast = df["mq_rate_V_day"] > df["ctrl_mq_rate_V_day"]
    cond_double = df["mq_rate_V_day"] >= 2.0 * df["ctrl_mq_rate_V_day"]

    # Require 3 consecutive high-RH + 2x-rate samples before declaring Spoiling
    spoil_raw = (cond_rh & cond_double).astype(int)
    sustained = spoil_raw.groupby(df["container_id"]).transform(lambda s: s.rolling(3, min_periods=1).sum() >= 3)
    df["stage1_class"] = np.where(sustained, "Spoiling", np.where(cond_rh | cond_fast, "At risk", "Safe"))
    df["crop_encoded"] = (df["crop"] == "groundnut").astype(int)

    # Biophysical Digital Twin derived metrics
    df["water_activity"] = np.clip(df["rh_pct"] / 100.0, 0.01, 0.999)
    df["emc_wb_pct"] = [calc_emc_wb(r, t, c) for r, t, c in zip(df["rh_pct"], df["temp_C"], df["crop"])]
    df["rssl_days"] = [
        calc_rssl_days(r, t, h, mr)
        for r, t, h, mr in zip(df["rh_pct"], df["temp_C"], df["hrs_above_65rh"], df["mq_rate_V_day"])
    ]
    return df


# Pre-fit reference Random Forest on the 18-container baseline for live inference
DEMO_DF = generate_demo_trial_data(n_days=90)
DEMO_PROC = process_telemetry(DEMO_DF, fallback_ctrl_mq_rate=0.002)

REFERENCE_RF = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")
REFERENCE_RF.fit(DEMO_PROC[FEATURES].values, DEMO_PROC["lab_class"].values)
REFERENCE_FEAT_IMP = pd.Series(REFERENCE_RF.feature_importances_, index=FEATURES).sort_values(ascending=True)


def run_stage2_loco_rf(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Evaluate Stage 2 Random Forest via Leave-One-Container-Out Cross-Validation."""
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
    """Create a dark-themed Plotly dial gauge for real-time telemetry KPIs."""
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


# ==============================================================================
# 5. STANDALONE WINDOWS DESKTOP UI (NICEGUI / WEBVIEW2)
# ==============================================================================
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

    # --- UI Action Handlers ---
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

    async def handle_cad_upload(e) -> None:
        """Persist uploaded .stl/.obj CAD file to cad_assets/ and reload 3D viewport."""
        try:
            # Compatible with both NiceGUI 2.x (e.content) and 3.x (e.file)
            if hasattr(e, "file"):
                filename = e.file.name
                raw_bytes = await e.file.read()
            else:
                filename = e.name
                raw_bytes = e.content.read()

            ext = Path(filename).suffix.lower()
            if ext not in {".stl", ".obj"}:
                ui.notify("Unsupported format. Please upload a .stl or .obj CAD file.", type="negative")
                return

            CAD_DIR.mkdir(exist_ok=True)
            saved_path = CAD_DIR / f"custom_cad_model{ext}"
            saved_path.write_bytes(raw_bytes)

            mesh = load_cad_mesh(saved_path)
            CAD_STATE["file_path"] = str(saved_path)
            CAD_STATE["original_name"] = filename
            CAD_STATE["mesh"] = mesh
            save_cad_config()
            ui.notify(f"Saved CAD '{filename}' ({len(mesh[1]):,} faces)", type="positive")
            render_dashboard.refresh()
        except Exception as exc:
            ui.notify(f"CAD load failed: {exc}", type="negative")

    def set_cad_rotation(axis_key: str, deg_val: float) -> None:
        """Update X/Y/Z CAD orientation angle, wrap to [-180, 180], and persist."""
        wrapped = ((float(deg_val) + 180.0) % 360.0) - 180.0
        CAD_STATE[axis_key] = wrapped
        save_cad_config()
        render_dashboard.refresh()

    def reset_cad_orientation() -> None:
        CAD_STATE["rot_x_deg"] = 0.0
        CAD_STATE["rot_y_deg"] = 0.0
        CAD_STATE["rot_z_deg"] = 0.0
        save_cad_config()
        render_dashboard.refresh()

    def revert_to_default_cylinder() -> None:
        CAD_STATE["file_path"] = None
        CAD_STATE["original_name"] = None
        CAD_STATE["mesh"] = None
        save_cad_config()
        ui.notify("Reverted to default 3D grain bin cylinder", type="info")
        render_dashboard.refresh()

    def on_tab_change(e) -> None:
        state["active_tab"] = e.value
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
                ui.label("Cyber-Physical ESP32 Telemetry • EMC Physics • Ansys Turbo 3D CAD • Closed-Loop Control").classes("text-xs text-slate-400")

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
            "Auto-Refresh Live DB (2s)",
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

    # --- Static Navigation Tab Bar (Outside @ui.refreshable to Prevent Flicker) ---
    with ui.tabs(
        value=state["active_tab"],
        on_change=on_tab_change,
    ).classes("w-full bg-[#0f172a] rounded-lg border border-slate-800 px-2 mb-4").props("active-color=emerald-4 indicator-color=emerald-4 align=left"):
        ui.tab("board", label="Status Board", icon="grid_view")
        ui.tab("telemetry", label="Container Telemetry", icon="show_chart")
        ui.tab("twin", label="Digital Twin & What-If", icon="view_in_ar")
        ui.tab("ml", label="Stage 1 vs Stage 2 ML", icon="psychology")

    # --- Main Refreshable Workspace (Renders ONLY the Currently Active Tab) ---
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

        tab = state["active_tab"]

        # ----------------------------------------------------------------------
        # TAB 1: Fleet Status Board
        # ----------------------------------------------------------------------
        if tab == "board":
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

        # ----------------------------------------------------------------------
        # TAB 2: Container Telemetry (Gauges + Synchronized Time-Series)
        # ----------------------------------------------------------------------
        elif tab == "telemetry":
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

        # ----------------------------------------------------------------------
        # TAB 3: Digital Twin, Persistent Custom CAD & What-If Simulator
        # ----------------------------------------------------------------------
        elif tab == "twin":
            cids = sorted(df["container_id"].unique().tolist())
            sel_cid = state["selected_cid"]
            cur = df[df["container_id"] == sel_cid].iloc[-1]
            crop = cur["crop"]
            fao_limit = CROP_PHYSICS.get(crop, CROP_PHYSICS["groundnut"])["fao_safe_mc_wb"]

            # Compute live + What-If biophysical state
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
                # Left Column: 3D Viewport + Ansys Turbo Selector + Persistent CAD & Orientation
                with ui.card().classes("hub-card p-4 gap-3"):
                    with ui.row().classes("w-full items-center justify-between"):
                        with ui.column().classes("gap-0"):
                            ui.label("3D Cyber-Physical Container Twin").classes("text-base font-bold text-slate-100")
                            active_cad_lbl = (
                                f"Custom CAD: {CAD_STATE['original_name']} ({len(CAD_STATE['mesh'][1]):,} faces)"
                                if CAD_STATE["mesh"] is not None
                                else "Default Procedural Cylinder (upload .STL / .OBJ below)"
                            )
                            ui.label(active_cad_lbl).classes("text-xs text-emerald-400" if CAD_STATE["mesh"] is not None else "text-xs text-slate-400")
                        if CAD_STATE["mesh"] is not None:
                            ui.button(
                                "Default Bin", icon="restore",
                                on_click=revert_to_default_cylinder,
                            ).props("flat dense size=sm color=grey-4")

                    # Ansys Turbo / Solid Contour Selector (Saved between runs)
                    ui.select(
                        {
                            "turbo_rh": "Ansys Turbo — Humidity Contour (45–85% RH)",
                            "turbo_temp": "Ansys Turbo — Thermal Contour (18–42 °C)",
                            "solid": "Solid Spoilage Status Color",
                        },
                        label="3D Contour Map",
                        value=CAD_STATE["color_mode"],
                        on_change=lambda e: (
                            CAD_STATE.update(color_mode=e.value),
                            save_cad_config(),
                            render_dashboard.refresh(),
                        ),
                    ).props("outlined dense dark").classes("w-full")

                    ui.plotly(make_3d_container_twin(
                        sim_RH, sim_T, sim_emc, sim_status,
                        fan_on=(fan_live_on or state["sim_aeration"]), crop=crop
                    )).classes("w-full")

                    ui.separator().classes("bg-slate-800")

                    # Persistent Custom CAD Uploader
                    ui.upload(
                        label="Upload Custom CAD Model (.stl or .obj — saved automatically between runs)",
                        auto_upload=True,
                        on_upload=handle_cad_upload,
                    ).props('accept=".stl,.obj" dark flat bordered color=emerald-6').classes("w-full")

                    # 3-Axis CAD Orientation Controls (Saved to cad_config.json)
                    if CAD_STATE["mesh"] is not None:
                        with ui.row().classes("w-full items-center justify-between mt-1"):
                            ui.label("CAD ORIENTATION (SAVED BETWEEN RUNS)").classes("text-[11px] font-bold tracking-wider text-slate-400")
                            ui.button("Reset Angles", icon="restart_alt", on_click=reset_cad_orientation).props("flat dense size=xs color=grey-4")

                        for axis_lbl, axis_key, color_name in [
                            ("X-Axis (Roll)", "rot_x_deg", "red"),
                            ("Y-Axis (Pitch)", "rot_y_deg", "green"),
                            ("Z-Axis (Yaw)", "rot_z_deg", "blue"),
                        ]:
                            cur_deg = CAD_STATE[axis_key]
                            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                                ui.label(f"{axis_lbl}: {cur_deg:+.0f}°").classes("text-xs text-slate-300 w-32")
                                ui.slider(
                                    min=-180, max=180, step=15, value=cur_deg,
                                    on_change=lambda e, k=axis_key: set_cad_rotation(k, e.value),
                                ).props(f"color={color_name} dense").classes("flex-grow")
                                ui.button(
                                    "+90°",
                                    on_click=lambda k=axis_key: set_cad_rotation(k, CAD_STATE[k] + 90.0),
                                ).props("outline dense size=xs color=slate-4")

                # Right Column: Biophysical State & Interactive What-If Simulator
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

        # ----------------------------------------------------------------------
        # TAB 4: Stage 1 (Rules) vs. Stage 2 (Random Forest ML)
        # ----------------------------------------------------------------------
        elif tab == "ml":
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

    # 2-second UI redraw (ESP32 continues logging at 1-second intervals in the background)
    ui.timer(2.0, lambda: refresh_data() if (state["mode"] == "Live ESP32 Wi-Fi DB" and state["auto_refresh"]) else None)


if __name__ in {"__main__", "__mp_main__"}:
    init_db()
    init_cad_state()
    ui.run(
        host=HOST,
        port=PORT,
        title="Grain Spoilage Digital Twin Hub",
        native=True,
        window_size=(1360, 880),
        reload=False,
    )