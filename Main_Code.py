"""
================================================================================
PROJECT : Grain Spoilage Cyber-Physical Digital Twin Hub (ESP32 + ML + 3D CAD)
AUTHOR  : Dhruv UP — Dept. of Mechanical Engineering, Atria Institute of Technology
MODULE  : Main_Code_11_NiceGUI.py (Stabilized Standalone Windows Desktop App)
STACK   : Python 3.10+ | NiceGUI (WebView2) | FastAPI | SQLite (WAL) |
          Plotly 3D WebGL | NumPy | SciPy | Pandas | Scikit-Learn
================================================================================

ARCHITECTURAL OVERVIEW (FOR EVALUATORS)
---------------------------------------
This application serves as the cyber-physical Digital Twin host for post-harvest
grain storage monitoring (groundnut and green gram). It links physical ESP32
sensor nodes (DHT22 Temp/RH + MQ135 headspace gas + 5V aeration relay + buzzer)
to a local biophysical and machine-learning desktop hub across five subsystems:

1. Non-Blocking Bidirectional Wi-Fi Telemetry API (FastAPI + SQLite WAL):
  - Exposes POST /telemetry on LAN port 5000.
  - Executes SQLite writes off the asyncio event loop (`run.io_bound`) with
       WAL journaling and a 10 s busy timeout so 1 Hz ESP32 packets receive
       sub-50 ms HTTP 200 OK responses containing closed-loop actuator commands
       (`fan_on`, `buzzer_muted`).

2. Vectorized Biophysical Digital Twin Engine (ASABE D245.6 + RSSL):
- Converts headspace Relative Humidity (%) and Temperature (°C) into
       estimated Kernel Equilibrium Moisture Content (% wet basis) using the
       Modified Henderson sorption isotherm with crop-specific constants.
- Computes Remaining Safe Storage Life (RSSL, days) from water activity
       (aw = RH / 100), thermal acceleration, cumulative exposure >= 65% RH,
       and headspace volatile odour rise rate (V/day).

3. Persistent 3D CAD Digital Twin & Live Ansys Turbo Contour Engine:
- Parses Binary/ASCII .STL (with vertex welding) and Wavefront .OBJ CAD
       models without external 3D libraries, caps display density at 8,000
       triangles, applies vectorized XYZ Euler rotations to both custom CAD
       and closed triangulated default cylinders, and maps live ESP32 RH %,
       Temp °C, or MQ135 ΔV onto an Ansys/Fluent-style Turbo contour updated
       in place via 1D `go.Mesh3d` vertex `hovertext`.
- Anchors `cad_assets/` and `cad_config.json` to the script directory so
       uploaded CAD models, 3-axis orientations, and contour settings always
       persist across restarts.

4. Cached Two-Stage Spoilage Detection Pipeline (Rules vs. Random Forest):
- Stage 1 (Transparent Rules): Savitzky-Golay smoothing of MQ135 shift
       (ΔV), daily derivative (V/day), and sustained >= 65% RH + 2x dry-control
       odour rate thresholds.
- Stage 2 (Random Forest ML): 150-tree class-balanced Random Forest for
       live confidence probabilities, plus cached Leave-One-Container-Out
       Cross-Validation (LOCO-CV) executed off the main UI loop.

5. In-Place Native Desktop UI (Zero WebGL Leaks / Zero Flicker):
- Builds all Plotly figures, sliders, dropdowns, and the CAD uploader once
       and updates them in place (`update_figure`).
- Tracks SQLite `MAX(id)` and render-state keys to skip idle redraws while
       preserving 3D camera orbit (`uirevision`) and uninterrupted slider drags.

CHANGELOG / REVISION HISTORY
----------------------------
  v1.0  - Initial web-based Streamlit prototype with simulated 18-container data.
  v4.0  - Migrated to standalone Windows Desktop Hub (NiceGUI / WebView2) with
          integrated FastAPI /telemetry endpoint and SQLite WAL persistence.
  v5.0  - Added Digital Twin physics (Modified Henderson EMC, RSSL forecasting),
          interactive 3D container twin, What-If simulator, and auto-fan logic.
  v6.0  - Added one-click manual Relay Override button (Auto vs. Forced ON/OFF).
  v7.0  - Upgraded to 1s ESP32 sync with 500-row rolling SQLite query; moved
          navigation tabs outside @ui.refreshable to eliminate tab flicker.
  v8.0  - Added persistent custom CAD (.stl/.obj) uploader, 3-axis orientation
          controls saved in cad_config.json, and evaluator architecture header.
  v8.1  - Added Ansys/Fluent-style Turbo 3D contour mapping (RH % and Temp °C)
          with live engineering colorbar and persistent colormap selection.
  v11.0 - Stability & live-3D overhaul: static in-place Plotly updates (zero
          WebGL leaks), STL vertex welding (8k-triangle cap), non-blocking
          SQLite/CAD/ML execution, LOCO-CV caching, live 3D contour status
          strip + bench-sensitivity scale + MQ135 contour, always-visible
          3-axis orientation for both custom CAD and default bin, and
          script-anchored config persistence.
  v11.1 (2027-01-01) - Fixed literal `%{surfacecolor:.2f}` hover tooltip bug in
          3D Digital Twin viewport by passing pre-formatted per-vertex/grid
          string arrays via `text` and referencing `%{text}` in `hovertemplate`
          for both default `go.Surface` and custom `go.Mesh3d` CAD views.
  v11.2 (2027-01-01) - Replaced `hovertemplate` with `hoverinfo="text"` and
          pre-rendered per-vertex / 2D-grid HTML tooltip strings on 3D contour
          traces (`go.Surface` and `go.Mesh3d`) to bypass Plotly.js `gl3d`
          leaving `%{text}` unexpanded.
  v11.3 (2027-01-01) - Replaced `go.Surface` default cylinder with a closed
          triangulated `go.Mesh3d` builder (`_build_cylinder_mesh`) and unified
          1D per-vertex `hovertext` + `hoverinfo="text"` across default and
          custom CAD meshes to eliminate 2D-list string flattening (random
          single-letter hover tooltips).
================================================================================
"""

import json
import socket
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from fastapi import Request
from fastapi.responses import JSONResponse
from nicegui import app, run, ui
from plotly.subplots import make_subplots
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

# ==============================================================================
# 0. GLOBAL CONFIGURATION & SCRIPT-ANCHORED PERSISTENT PATHS
# ==============================================================================
HOST = "0.0.0.0"
PORT = 5000
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "grain_spoilage.db"
CAD_DIR = BASE_DIR / "cad_assets"
CAD_CONFIG_PATH = BASE_DIR / "cad_config.json"
MAX_CAD_TRIANGLES = 8000  # Keeps WebGL frames crisp and WebSocket payloads small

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
ACTUATOR_STATE: dict[str, Any] = {
    "global_mute": False,
    "muted_containers": set(),
    "fan_auto": True,           # Closed-loop mode: relay ON when RH >= 65% or Spoiling
    "fan_manual_on": False,     # Forced relay state when fan_auto is False
    "last_fan_cmd": {},         # Last commanded relay state per container_id
}

# Persistent custom CAD mesh, 3-axis orientation (deg), and Ansys Turbo contour settings
CAD_STATE: dict[str, Any] = {
    "file_name": None,          # Stored filename inside cad_assets/ (or None for default cylinder)
    "original_name": None,      # Original uploaded filename for UI display
    "rot_x_deg": 0.0,           # Roll rotation around X-axis (deg)
    "rot_y_deg": 0.0,           # Pitch rotation around Y-axis (deg)
    "rot_z_deg": 0.0,           # Yaw rotation around Z-axis (deg)
    "color_mode": "turbo_rh",   # "turbo_rh" | "turbo_temp" | "turbo_mq" | "solid"
    "bench_scale": False,       # True -> tighter colorbar span to accentuate live bench shifts
    "mesh": None,               # Cached tuple: (verts_norm [N,3], i, j, k)
}

# Cache for heavy 18-fold LOCO-CV Random Forest evaluation (keyed by fallback_ctrl_rate)
LOCO_CACHE: dict[float, dict[str, Any]] = {}


# ==============================================================================
# 1. PERSISTENT CUSTOM CAD LOADER & 3D ORIENTATION ENGINE (PURE NUMPY)
# ==============================================================================
def _normalize_mesh_vertices(verts: np.ndarray) -> np.ndarray:
    """Center vertices at origin (0,0,0), scale max span to 2.0, and round for compact JSON."""
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    span = float(np.max(vmax - vmin))
    scale = span if span > 1e-6 else 1.0
    norm = (verts - center) * (2.0 / scale)
    return np.round(norm, 4).astype(np.float32)


def _weld_triangle_soup(verts_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weld shared vertices in an STL triangle soup to cut WebSocket payload ~4-6x."""
    verts_rounded = np.round(verts_raw, 5)
    verts_unique, inv = np.unique(verts_rounded, axis=0, return_inverse=True)
    verts = _normalize_mesh_vertices(verts_unique)
    inv_i32 = inv.astype(np.int32)
    return verts, inv_i32[0::3], inv_i32[1::3], inv_i32[2::3]


def _parse_stl_bytes(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse Binary or ASCII .STL bytes into welded, normalized (verts, i, j, k) arrays."""
    is_binary = False
    if len(data) >= 84:
        n_tri = int(np.frombuffer(data[80:84], dtype="<u4")[0])
        if n_tri > 0 and (84 + n_tri * 50 == len(data)):
            is_binary = True

    if is_binary:
        stl_dtype = np.dtype([
            ("normal", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("v3", "<f4", (3,)),
            ("attr", "<u2"),
        ])
        records = np.frombuffer(data[84:], dtype=stl_dtype, count=n_tri)
        step = max(1, n_tri // MAX_CAD_TRIANGLES)
        records = records[::step]
        m = len(records)
        verts_raw = np.empty((m * 3, 3), dtype=np.float32)
        verts_raw[0::3] = records["v1"]
        verts_raw[1::3] = records["v2"]
        verts_raw[2::3] = records["v3"]
    else:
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
        verts_raw = np.asarray(pts[: n_tri * 3], dtype=np.float32)
        step = max(1, n_tri // MAX_CAD_TRIANGLES)
        if step > 1:
            verts_raw = verts_raw.reshape(n_tri, 3, 3)[::step].reshape(-1, 3)

    return _weld_triangle_soup(verts_raw)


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
            n_v = len(v_list)
            for tok in tokens:
                if not tok:
                    continue
                raw_idx = int(tok.split("/")[0])
                idx = raw_idx - 1 if raw_idx > 0 else n_v + raw_idx
                if 0 <= idx < n_v:
                    face_idx.append(idx)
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
    step = max(1, len(i_arr) // MAX_CAD_TRIANGLES)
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
    if rx_deg == 0.0 and ry_deg == 0.0 and rz_deg == 0.0:
        return verts
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    R_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    R_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    R_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    R_total = R_z @ R_y @ R_x
    return np.round(verts @ R_total.T, 4)


def save_cad_config() -> None:
    """Persist custom CAD filename, orientation angles, and colormap settings to cad_config.json."""
    cfg = {
        "file_name": CAD_STATE["file_name"],
        "original_name": CAD_STATE["original_name"],
        "rot_x_deg": float(CAD_STATE["rot_x_deg"]),
        "rot_y_deg": float(CAD_STATE["rot_y_deg"]),
        "rot_z_deg": float(CAD_STATE["rot_z_deg"]),
        "color_mode": CAD_STATE["color_mode"],
        "bench_scale": bool(CAD_STATE["bench_scale"]),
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
        CAD_STATE["bench_scale"] = bool(cfg.get("bench_scale", False))
        CAD_STATE["original_name"] = cfg.get("original_name")

        saved_name = cfg.get("file_name")
        legacy_path = cfg.get("file_path")
        candidate = (CAD_DIR / saved_name) if saved_name else (Path(legacy_path) if legacy_path else None)
        if candidate and not candidate.exists() and legacy_path:
            candidate = CAD_DIR / Path(legacy_path).name

        if candidate and candidate.exists():
            CAD_STATE["file_name"] = candidate.name
            CAD_STATE["mesh"] = load_cad_mesh(candidate)
    except Exception as exc:
        print(f"[CAD Init Warning] Could not reload saved CAD config: {exc}")
        CAD_STATE["file_name"] = None
        CAD_STATE["mesh"] = None


# ==============================================================================
# 2. VECTORIZED BIOPHYSICAL DIGITAL TWIN ENGINE (EMC + RSSL + LIVE 3D SCENE)
# ==============================================================================
def calc_emc_wb(rh_pct: float, temp_C: float, crop: str) -> float:
    """Scalar Modified Henderson sorption isotherm -> Kernel Moisture Content (% wb)."""
    p = CROP_PHYSICS.get(crop, CROP_PHYSICS["groundnut"])
    rh_dec = float(np.clip(rh_pct / 100.0, 0.01, 0.995))
    denom = max(p["A"] * (temp_C + p["C"]), 1e-9)
    mc_db = (-np.log(1.0 - rh_dec) / denom) ** (1.0 / p["B"])
    return float((100.0 * mc_db) / (100.0 + mc_db))


def calc_emc_wb_vec(rh_pct: np.ndarray, temp_C: np.ndarray, crops: np.ndarray) -> np.ndarray:
    """Vectorized Modified Henderson sorption isotherm (% wet basis)."""
    rh_dec = np.clip(rh_pct / 100.0, 0.01, 0.995)
    is_gg = crops == "green_gram"
    A = np.where(is_gg, CROP_PHYSICS["green_gram"]["A"], CROP_PHYSICS["groundnut"]["A"])
    B = np.where(is_gg, CROP_PHYSICS["green_gram"]["B"], CROP_PHYSICS["groundnut"]["B"])
    C = np.where(is_gg, CROP_PHYSICS["green_gram"]["C"], CROP_PHYSICS["groundnut"]["C"])
    denom = np.maximum(A * (temp_C + C), 1e-9)
    mc_db = np.power(-np.log(1.0 - rh_dec) / denom, 1.0 / B)
    return (100.0 * mc_db) / (100.0 + mc_db)


def calc_rssl_days(rh_pct: float, temp_C: float, hrs_above_65: float, mq_rate_V_day: float = 0.0) -> float:
    """Scalar Biophysical Remaining Safe Storage Life (days until fungal spoilage onset)."""
    aw = float(np.clip(rh_pct / 100.0, 0.01, 0.999))
    if aw < 0.65:
        base_days = 180.0
    else:
        accel = np.exp(18.0 * (aw - 0.65) + 0.08 * max(0.0, temp_C - 20.0))
        base_days = 120.0 / accel
    odour_penalty_days = max(0.0, mq_rate_V_day) * 200.0
    return float(max(0.0, base_days - (hrs_above_65 / 24.0) - odour_penalty_days))


def calc_rssl_days_vec(
    rh_pct: np.ndarray, temp_C: np.ndarray, hrs_above_65: np.ndarray, mq_rate_V_day: np.ndarray
) -> np.ndarray:
    """Vectorized Biophysical Remaining Safe Storage Life (days)."""
    aw = np.clip(rh_pct / 100.0, 0.01, 0.999)
    accel = np.exp(18.0 * np.maximum(0.0, aw - 0.65) + 0.08 * np.maximum(0.0, temp_C - 20.0))
    base_days = np.where(aw < 0.65, 180.0, 120.0 / accel)
    odour_penalty_days = np.maximum(0.0, mq_rate_V_day) * 200.0
    return np.maximum(0.0, base_days - (hrs_above_65 / 24.0) - odour_penalty_days)


def make_empty_dark_figure(height: int = 210) -> go.Figure:
    """Placeholder dark figure used at initial static widget mount."""
    fig = go.Figure()
    fig.update_layout(
        height=height, template="plotly_dark",
        paper_bgcolor="#111827", plot_bgcolor="#0f172a",
        margin=dict(t=10, b=10, l=10, r=10),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


def _build_cylinder_mesh(
    radius: float, z_min: float, z_max: float, n_theta: int = 36, n_z: int = 14
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a closed triangulated 3D cylinder (verts, i, j, k) for 1D go.Mesh3d rendering."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float32)
    z_vals = np.linspace(z_min, z_max, n_z, dtype=np.float32)
    T, Z = np.meshgrid(theta, z_vals)

    # Side-wall vertices plus bottom/top cap centers so radial contours show across the top face
    wall_verts = np.column_stack([
        (radius * np.cos(T)).ravel(),
        (radius * np.sin(T)).ravel(),
        Z.ravel(),
    ]).astype(np.float32)
    cap_centers = np.array([[0.0, 0.0, z_min], [0.0, 0.0, z_max]], dtype=np.float32)
    verts = np.vstack([wall_verts, cap_centers])

    i_idx, j_idx, k_idx = [], [], []
    for r in range(n_z - 1):
        row0 = r * n_theta
        row1 = (r + 1) * n_theta
        for c in range(n_theta):
            c_next = (c + 1) % n_theta
            v00, v01 = row0 + c, row0 + c_next
            v10, v11 = row1 + c, row1 + c_next
            i_idx.extend([v00, v00])
            j_idx.extend([v01, v11])
            k_idx.extend([v11, v10])

    # Cap bottom and top faces with outward-facing triangle winding
    bot_center = n_z * n_theta
    top_center = bot_center + 1
    top_row = (n_z - 1) * n_theta
    for c in range(n_theta):
        c_next = (c + 1) % n_theta
        i_idx.append(bot_center); j_idx.append(c_next);      k_idx.append(c)
        i_idx.append(top_center); j_idx.append(top_row + c); k_idx.append(top_row + c_next)

    return (
        verts,
        np.asarray(i_idx, dtype=np.int32),
        np.asarray(j_idx, dtype=np.int32),
        np.asarray(k_idx, dtype=np.int32),
    )


def make_3d_container_twin(rh_pct: float, temp_C: float, mq_delta_V: float, emc_wb: float,
                           status: str, fan_on: bool, crop: str) -> go.Figure:
    """Render rotated 3D CAD mesh or closed default cylinder using unified 1D Mesh3d hovertext."""
    status_hex = STATUS_META[status]["hex"]
    mode = CAD_STATE.get("color_mode", "turbo_rh")
    bench = bool(CAD_STATE.get("bench_scale", False))
    rx, ry, rz = CAD_STATE["rot_x_deg"], CAD_STATE["rot_y_deg"], CAD_STATE["rot_z_deg"]
    # Match decimal precision to the active scalar field (3 decimals for MQ135 ΔV, 2 for RH/Temp)
    val_fmt = ".3f" if mode == "turbo_mq" else ".2f"
    fig = go.Figure()

    def _compute_ansys_field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, float, float, str]:
        """Vectorized 3D scalar contour field (core hotspot + vertical buoyancy + fan cooling)."""
        z_min, z_max = float(np.min(z)), float(np.max(z))
        z_norm = (z - z_min) / max(z_max - z_min, 1e-6)
        r = np.sqrt(x**2 + y**2)
        r_norm = r / max(float(np.max(r)), 1e-6)

        core_profile = (1.0 - 0.55 * r_norm**2) * (0.45 + 0.55 * np.sin(np.pi * np.clip(z_norm, 0.0, 1.0)))
        fan_cooling = -0.35 * z_norm if fan_on else 0.0

        if mode == "turbo_temp":
            field = np.round(temp_C + 4.5 * (core_profile - 0.5) + 4.0 * fan_cooling, 2)
            return (field, 22.0, 34.0, "Temp (°C)") if bench else (field, 18.0, 42.0, "Temp (°C)")
        if mode == "turbo_mq":
            plume = 0.65 * z_norm + 0.35 * (1.0 - 0.4 * r_norm**2)
            field = np.round(mq_delta_V + 0.12 * (plume - 0.5) + 0.10 * fan_cooling, 3)
            return (field, -0.05, 0.25, "MQ135 ΔV (V)") if bench else (field, 0.0, 0.6, "MQ135 ΔV (V)")
        field = np.round(rh_pct + 9.0 * (core_profile - 0.5) + 8.0 * fan_cooling, 2)
        return (field, 55.0, 75.0, "RH (%)") if bench else (field, 45.0, 85.0, "RH (%)")

    colorbar_cfg = dict(
        thickness=14, len=0.78, x=1.02,
        tickfont=dict(color="#cbd5e1", size=10),
        title_font=dict(color="#e2e8f0", size=11),
    )

    if CAD_STATE["mesh"] is not None:
        verts_base, i_idx, j_idx, k_idx = CAD_STATE["mesh"]
        verts_rot = rotate_vertices_deg(verts_base, rx, ry, rz)
        vx, vy, vz = verts_rot[:, 0], verts_rot[:, 1], verts_rot[:, 2]
        z_top = float(vz.max())
        cad_name = CAD_STATE["original_name"] or "Custom CAD"

        mesh_kwargs: dict[str, Any] = dict(
            x=vx, y=vy, z=vz, i=i_idx, j=j_idx, k=k_idx,
            opacity=0.92, flatshading=False,
            lighting=dict(ambient=0.55, diffuse=0.80, specular=0.35, roughness=0.45),
            lightposition=dict(x=100, y=200, z=150),
            hoverinfo="text",
            name=cad_name,
        )

        if mode == "solid":
            solid_lbl = f"<b>{cad_name}</b><br>Status: {status}<br>RH: {rh_pct:.1f}% | Temp: {temp_C:.1f} °C"
            mesh_kwargs["color"] = status_hex
            mesh_kwargs["hovertext"] = [solid_lbl] * len(vx)
        else:
            field_vals, cmin, cmax, unit_lbl = _compute_ansys_field(vx, vy, vz)
            # 1D per-vertex hovertext avoids Plotly.js gl3d hovertemplate & 2D-grid flattening bugs
            mesh_kwargs.update(
                intensity=field_vals,
                intensitymode="vertex",
                hovertext=[
                    f"<b>{cad_name}</b><br>Local {unit_lbl}: {v:{val_fmt}}<br>Est. EMC: {emc_wb:.1f}% wb"
                    for v in field_vals
                ],
                colorscale="Turbo",
                cmin=cmin, cmax=cmax,
                showscale=True,
                colorbar={**colorbar_cfg, "title": unit_lbl},
            )

        fig.add_trace(go.Mesh3d(**mesh_kwargs))
        probe_z, cone_z = z_top + 0.18, z_top + 0.30
    else:
        # Closed triangulated grain bed + translucent headspace rendered as 1D Mesh3d
        v_grain_base, i_g, j_g, k_g = _build_cylinder_mesh(1.0, -0.50, 0.22, n_theta=36, n_z=14)
        v_grain = rotate_vertices_deg(v_grain_base, rx, ry, rz)
        gx, gy, gz = v_grain[:, 0], v_grain[:, 1], v_grain[:, 2]

        v_air_base, i_a, j_a, k_a = _build_cylinder_mesh(1.0, 0.22, 0.50, n_theta=36, n_z=4)
        v_air = rotate_vertices_deg(v_air_base, rx, ry, rz)
        ax, ay, az = v_air[:, 0], v_air[:, 1], v_air[:, 2]

        grain_kwargs: dict[str, Any] = dict(
            x=gx, y=gy, z=gz, i=i_g, j=j_g, k=k_g,
            opacity=0.92, flatshading=False,
            lighting=dict(ambient=0.55, diffuse=0.80, specular=0.35, roughness=0.45),
            lightposition=dict(x=100, y=200, z=150),
            hoverinfo="text",
            name=f"{crop.title()} Grain Bed",
        )

        if mode == "solid":
            solid_lbl = f"<b>{crop.title()} Grain Bed</b><br>Est. EMC: {emc_wb:.1f}% wb"
            grain_kwargs["color"] = status_hex
            grain_kwargs["hovertext"] = [solid_lbl] * len(gx)
        else:
            field_g, cmin, cmax, unit_lbl = _compute_ansys_field(gx, gy, gz)
            grain_kwargs.update(
                intensity=field_g,
                intensitymode="vertex",
                hovertext=[
                    f"<b>{crop.title()} Grain Bed</b><br>Local {unit_lbl}: {v:{val_fmt}}<br>Est. EMC: {emc_wb:.1f}% wb"
                    for v in field_g
                ],
                colorscale="Turbo",
                cmin=cmin, cmax=cmax,
                showscale=True,
                colorbar={**colorbar_cfg, "title": unit_lbl},
            )

        fig.add_trace(go.Mesh3d(**grain_kwargs))

        air_lbl = f"<b>Headspace Air</b><br>RH: {rh_pct:.1f}% | Temp: {temp_C:.1f} °C"
        fig.add_trace(go.Mesh3d(
            x=ax, y=ay, z=az, i=i_a, j=j_a, k=k_a,
            color="#38bdf8", opacity=0.20,
            hovertext=[air_lbl] * len(ax), hoverinfo="text",
            name="Headspace Air",
        ))

        z_top = float(max(gz.max(), az.max()))
        probe_z, cone_z = z_top + 0.16, z_top + 0.28

    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[probe_z], mode="markers+text",
        marker=dict(size=7, color="#f8fafc", line=dict(color=status_hex, width=3)),
        text=[f"DHT22+MQ135 ({rh_pct:.1f}% RH | {temp_C:.1f}°C)"],
        textposition="top center", textfont=dict(color="#e2e8f0", size=11),
        hoverinfo="text",
        name="Sensor Node",
    ))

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
        uirevision="cad-twin-camera",  # Preserves user orbit camera on live updates
        scene=dict(
            bgcolor="#0f172a", aspectmode="data",
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.65, y=1.65, z=1.10)),
        ),
    )
    return fig


# ==============================================================================
# 3. NON-BLOCKING SQLITE STORAGE & BIDIRECTIONAL ESP32 WI-FI API
# ==============================================================================
def _connect_db() -> sqlite3.Connection:
    """Open SQLite connection with a 10 s busy timeout for safe concurrent access."""
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.execute("PRAGMA busy_timeout=10000;")
    return conn


def init_db() -> None:
    """Initialize SQLite telemetry table with WAL journaling for concurrent reads/writes."""
    with _connect_db() as conn:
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


def _insert_telemetry_row(row_tuple: tuple) -> None:
    """Insert one telemetry packet into SQLite (invoked off the asyncio loop via run.io_bound)."""
    with _connect_db() as conn:
        conn.execute("""
            INSERT INTO telemetry (
                iso_time, timestamp_ms, container_id, crop, moisture_level,
                temp_C, rh_pct, hrs_above_65rh, mq135_V, mq135_delta_V
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, row_tuple)
        conn.commit()


def get_latest_db_id() -> int:
    """Fast O(1) check of newest SQLite row ID to skip idle dashboard redraws."""
    if not DB_PATH.exists():
        return 0
    with _connect_db() as conn:
        row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM telemetry").fetchone()
        return int(row[0]) if row else 0


def load_live_sqlite_data() -> pd.DataFrame:
    """Fetch the latest 500 telemetry rows so 2-second UI updates stay responsive."""
    if not DB_PATH.exists():
        return pd.DataFrame()
    with _connect_db() as conn:
        df = pd.read_sql_query(
            "SELECT * FROM (SELECT * FROM telemetry ORDER BY id DESC LIMIT 500) ORDER BY id ASC",
            conn,
        )
    if df.empty:
        return df
    df["dt"] = pd.to_datetime(df["iso_time"], errors="coerce")
    df["day"] = (df["dt"] - df.groupby("container_id")["dt"].transform("min")).dt.total_seconds().fillna(0.0) / 86400.0
    return df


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
    """Ingest ESP32 JSON packet (off-loop SQLite write) and return closed-loop commands."""
    try:
        pkt = await request.json()
        now_iso = datetime.now().isoformat(timespec="seconds")
        cid = str(pkt["container_id"])
        crop = str(pkt["crop"])
        rh_val = float(pkt.get("rh_pct", 0.0))

        row_tuple = (
            now_iso, pkt.get("timestamp_ms"), cid,
            crop, pkt.get("moisture_level", "unknown"),
            pkt.get("temp_C"), rh_val, pkt.get("hrs_above_65rh", 0.0),
            pkt.get("mq135_V"), pkt.get("mq135_delta_V", 0.0),
        )
        await run.io_bound(_insert_telemetry_row, row_tuple)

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
# 4. SIGNAL PROCESSING & CACHED TWO-STAGE ML PIPELINE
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


def process_telemetry(df: pd.DataFrame, fallback_ctrl_mq_rate: float) -> pd.DataFrame:
    """Apply safe Savitzky-Golay smoothing, daily MQ135 derivative, Stage 1 rules, and EMC/RSSL."""
    df = df.sort_values(["container_id", "day"]).reset_index(drop=True).copy()
    for col, default_val in [("temp_C", 25.0), ("rh_pct", 50.0), ("mq135_delta_V", 0.0), ("hrs_above_65rh", 0.0)]:
        if col not in df.columns:
            df[col] = default_val
        df[col] = pd.to_numeric(df[col], errors="coerce")

    num_cols = ["temp_C", "rh_pct", "mq135_delta_V", "hrs_above_65rh"]
    df[num_cols] = df.groupby("container_id")[num_cols].transform(lambda s: s.interpolate().bfill().ffill())
    df["temp_C"] = df["temp_C"].fillna(25.0)
    df["rh_pct"] = df["rh_pct"].fillna(50.0)
    df["mq135_delta_V"] = df["mq135_delta_V"].fillna(0.0)
    df["hrs_above_65rh"] = df["hrs_above_65rh"].fillna(0.0)
    if "mq135_V" not in df.columns:
        df["mq135_V"] = 1.2 + df["mq135_delta_V"]
    else:
        df["mq135_V"] = pd.to_numeric(df["mq135_V"], errors="coerce").fillna(1.2 + df["mq135_delta_V"])

    n_total = len(df)
    mq_smooth_arr = np.zeros(n_total, dtype=float)
    mq_rate_arr = np.zeros(n_total, dtype=float)

    for _, pos in df.groupby("container_id").indices.items():
        y_raw = np.nan_to_num(df["mq135_delta_V"].to_numpy(dtype=float)[pos], nan=0.0, posinf=0.0, neginf=0.0)
        t_vals = np.nan_to_num(df["day"].to_numpy(dtype=float)[pos], nan=0.0, posinf=0.0, neginf=0.0)
        n = len(pos)
        win = min(7, n if n % 2 == 1 else n - 1)
        y_smooth = savgol_filter(y_raw, win, 2) if win >= 3 else y_raw
        mq_smooth_arr[pos] = y_smooth

        if n >= 2:
            dt = np.diff(t_vals)
            dy = np.diff(y_smooth)
            rates = np.zeros(n, dtype=float)
            valid = dt > 1e-7
            step_rate = np.zeros_like(dy)
            step_rate[valid] = dy[valid] / dt[valid]
            rates[1:] = step_rate
            rates[0] = step_rate[0] if len(step_rate) > 0 else 0.0
            mq_rate_arr[pos] = np.nan_to_num(rates, nan=0.0, posinf=0.0, neginf=0.0)

    df["mq_smooth_V"] = mq_smooth_arr
    df["mq_rate_V_day"] = mq_rate_arr

    ctrl = df[df["moisture_level"] == "dry_control"].groupby("crop")["mq_rate_V_day"].mean().to_dict()
    df["ctrl_mq_rate_V_day"] = df["crop"].map(ctrl).fillna(fallback_ctrl_mq_rate)

    cond_rh = df["rh_pct"] >= 65.0
    cond_fast = df["mq_rate_V_day"] > df["ctrl_mq_rate_V_day"]
    cond_double = df["mq_rate_V_day"] >= 2.0 * df["ctrl_mq_rate_V_day"]

    spoil_raw = (cond_rh & cond_double).astype(int)
    sustained = spoil_raw.groupby(df["container_id"]).transform(lambda s: s.rolling(3, min_periods=1).sum() >= 3)
    df["stage1_class"] = np.where(sustained, "Spoiling", np.where(cond_rh | cond_fast, "At risk", "Safe"))
    df["crop_encoded"] = (df["crop"] == "groundnut").astype(int)

    rh_np = df["rh_pct"].to_numpy(dtype=float)
    temp_np = df["temp_C"].to_numpy(dtype=float)
    hrs_np = df["hrs_above_65rh"].to_numpy(dtype=float)
    rate_np = df["mq_rate_V_day"].to_numpy(dtype=float)
    crop_np = df["crop"].to_numpy(dtype=str)

    df["water_activity"] = np.clip(rh_np / 100.0, 0.01, 0.999)
    df["emc_wb_pct"] = calc_emc_wb_vec(rh_np, temp_np, crop_np)
    df["rssl_days"] = calc_rssl_days_vec(rh_np, temp_np, hrs_np, rate_np)
    return df


# Pre-fit reference Random Forest on the 18-container baseline for live inference
DEMO_DF = generate_demo_trial_data(n_days=90)
DEMO_PROC = process_telemetry(DEMO_DF, fallback_ctrl_mq_rate=0.002)

REFERENCE_RF = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")
REFERENCE_RF.fit(DEMO_PROC[FEATURES].values, DEMO_PROC["lab_class"].values)
REFERENCE_FEAT_IMP = pd.Series(REFERENCE_RF.feature_importances_, index=FEATURES).sort_values(ascending=True)


def compute_loco_rf_bundle(df: pd.DataFrame, cache_key: float) -> dict[str, Any]:
    """Run and cache 18-fold Leave-One-Container-Out Random Forest evaluation."""
    if cache_key in LOCO_CACHE:
        return LOCO_CACHE[cache_key]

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

    def _metrics(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
        return cm, cm[2, 2] / max(cm[2, :].sum(), 1) * 100.0, cm[0, 1:].sum() / max(cm[0, :].sum(), 1) * 100.0

    cm1, sc1, fa1 = _metrics(df["lab_class"], df["stage1_class"])
    cm2, sc2, fa2 = _metrics(df["lab_class"], oof_preds)

    bundle = {
        "cm1": cm1, "sc1": sc1, "fa1": fa1,
        "cm2": cm2, "sc2": sc2, "fa2": fa2,
        "feat_imp": feat_imp,
    }
    LOCO_CACHE[cache_key] = bundle
    return bundle


def make_gauge(title: str, value: float, vmin: float, vmax: float, suffix: str,
               bar_color: str, steps: list[dict], threshold: float | None = None) -> go.Figure:
    """Create a dark-themed Plotly dial gauge for real-time telemetry KPIs."""
    gauge_cfg: dict[str, Any] = {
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


def make_telemetry_subplots(cdf: pd.DataFrame) -> go.Figure:
    """Build synchronized RH/Temp + MQ135 time-series figure for Tab 2."""
    is_live = "dt" in cdf.columns
    x_vals = cdf["dt"] if is_live else cdf["day"]
    x_title = "Timestamp (Local Time)" if is_live else "Storage Time (days)"
    ctrl_val = float(cdf["ctrl_mq_rate_V_day"].iloc[0])

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
        subplot_titles=("DHT22 Relative Humidity (%) & Temperature (°C)", "MQ135 Odour Shift (ΔV) & Daily Rise Rate"),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
    )
    mode = "lines+markers" if len(cdf) < 40 else "lines"
    fig.add_trace(go.Scatter(x=x_vals, y=cdf["rh_pct"], name="RH (%)", mode=mode, line=dict(color="#10b981", width=2.2)), row=1, col=1, secondary_y=False)
    fig.add_hline(y=65.0, line_dash="dash", line_color="#f59e0b", annotation_text="65% Mould Risk", row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=x_vals, y=cdf["temp_C"], name="Temp (°C)", mode=mode, line=dict(color="#f97316", width=1.8)), row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(x=x_vals, y=cdf["mq_smooth_V"], name="MQ135 ΔV (V)", mode=mode, line=dict(color="#a78bfa", width=2.2)), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=x_vals, y=cdf["mq_rate_V_day"], name="MQ135 Rate (V/day)", line=dict(color="#ef4444", dash="dot", width=1.8)), row=2, col=1, secondary_y=True)
    fig.add_hline(y=2.0 * ctrl_val, line_dash="dash", line_color="#ef4444", annotation_text="2× Dry Control Rate", row=2, col=1, secondary_y=True)
    fig.update_layout(
        height=540, template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0f172a",
        hovermode="x unified", margin=dict(t=45, b=35, l=50, r=50), uirevision="telemetry-ts",
    )
    fig.update_xaxes(title_text=x_title, row=2, col=1)
    return fig


def _update_plot(plot_el: ui.plotly, fig: go.Figure) -> None:
    """In-place Plotly update compatible across NiceGUI 1.x/2.x/3.x."""
    if hasattr(plot_el, "update_figure"):
        plot_el.update_figure(fig)
    else:
        plot_el.figure = fig
        plot_el.update()


# ==============================================================================
# 5. STABILIZED STANDALONE WINDOWS DESKTOP UI (STATIC WIDGETS + IN-PLACE UPDATES)
# ==============================================================================
@ui.page("/")
def main_page() -> None:
    """Build static native desktop layout and wire non-blocking in-place live updates."""
    ui.dark_mode().enable()
    ui.add_head_html("""
        <style>
            body { background-color: #0b1120; font-family: 'Segoe UI', system-ui, sans-serif; }
            .hub-card { background: #111827; border: 1px solid #1f2937; border-radius: 12px; }
            .metric-box { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px; }
        </style>
    """)

    endpoint_url = f"http://{get_local_ip()}:{PORT}/telemetry"

    state: dict[str, Any] = {
        "mode": "Live ESP32 Wi-Fi DB",
        "active_tab": "board",
        "fallback_ctrl_rate": 0.002,
        "selected_crop": "All",
        "selected_cid": None,
        "auto_refresh": True,
        "last_sync": "—",
        "last_row_id": -1,
        "data_version": 0,
        "refreshing": False,
        "syncing_ui": False,
        "sim_dT": 0.0,
        "sim_dRH": 0.0,
        "sim_aeration": False,
        "df": pd.DataFrame(),
        "latest": pd.DataFrame(),
        "last_board_key": None,
        "last_tel_key": None,
        "last_twin_3d_key": None,
        "last_ml_live_key": None,
        "last_ml_trial_key": None,
        "twin_debounce_timer": None,
    }

    async def _upload_proxy(e) -> None:
        await handle_cad_upload(e)

    # --- Top Desktop Header ---
    with ui.header().classes("items-center justify-between bg-[#0f172a] border-b border-slate-800 px-6 py-2"):
        with ui.row().classes("items-center gap-3"):
            ui.icon("hub", size="28px").classes("text-emerald-400")
            with ui.column().classes("gap-0"):
                ui.label("GRAIN SPOILAGE DIGITAL TWIN HUB").classes("text-sm font-bold tracking-wider text-slate-100")
                ui.label("Cyber-Physical ESP32 Telemetry • EMC Physics • Live Ansys Turbo 3D CAD • Closed-Loop Control").classes("text-xs text-slate-400")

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
        mode_radio = ui.radio(
            ["Live ESP32 Wi-Fi DB", "Simulated 18-Container Trial"],
            value=state["mode"],
        ).classes("text-sm")

        ui.separator().classes("bg-slate-800")

        ui.label("CLOSED-LOOP ACTUATORS").classes("text-xs font-bold tracking-widest text-slate-400")
        auto_fan_switch = ui.switch(
            "Auto Aeration Fan (RH ≥ 65%)",
            value=ACTUATOR_STATE["fan_auto"],
        ).classes("text-sm text-sky-300")

        sidebar_override_btn = ui.button(
            "Override Relay (Toggle ON/OFF)",
            icon="power_settings_new",
        ).props("unelevated color=amber-8").classes("w-full")

        global_mute_switch = ui.switch(
            "Mute All Buzzers",
            value=ACTUATOR_STATE["global_mute"],
        ).classes("text-sm text-rose-300 font-semibold")

        ui.separator().classes("bg-slate-800")

        ui.label("CALIBRATION & SYNC").classes("text-xs font-bold tracking-widest text-slate-400")
        ctrl_rate_input = ui.number(
            label="Dry-Control MQ135 Rate (V/day)",
            value=state["fallback_ctrl_rate"],
            min=0.0005, max=0.1, step=0.0005, format="%.4f",
        ).props("outlined dense dark").classes("w-full")

        ui.switch(
            "Auto-Refresh Live DB (2s)",
            value=state["auto_refresh"],
            on_change=lambda e: state.update(auto_refresh=e.value),
        ).classes("text-sm text-slate-300")

        refresh_now_btn = ui.button("Refresh Now", icon="refresh").props("unelevated color=emerald-6").classes("w-full")
        ui.button(
            "Export Processed CSV", icon="download",
            on_click=lambda: ui.download(
                state["df"].to_csv(index=False).encode("utf-8"),
                "grain_spoilage_digital_twin.csv",
            ) if not state["df"].empty else ui.notify("No data to export", type="warning"),
        ).props("outline color=slate-4").classes("w-full")

    # --- Static Navigation Tab Bar ---
    nav_tabs = ui.tabs(value=state["active_tab"]).classes(
        "w-full bg-[#0f172a] rounded-lg border border-slate-800 px-2 mb-4"
    ).props("active-color=emerald-4 indicator-color=emerald-4 align=left")
    with nav_tabs:
        ui.tab("board", label="Status Board", icon="grid_view")
        ui.tab("telemetry", label="Container Telemetry", icon="show_chart")
        ui.tab("twin", label="Digital Twin & What-If", icon="view_in_ar")
        ui.tab("ml", label="Stage 1 vs Stage 2 ML", icon="psychology")

    # --- Empty-State Banner ---
    empty_banner = ui.card().classes("hub-card w-full p-8 items-center text-center")
    with empty_banner:
        ui.icon("sensors", size="48px").classes("text-slate-500 mb-2")
        ui.label(f"Listening for ESP32 Telemetry at {endpoint_url}").classes("text-lg font-semibold text-slate-200")
        ui.label("Power on your ESP32 node or switch to 'Simulated 18-Container Trial' in the left panel.").classes("text-sm text-slate-400")

    # --- Static Content Wrapper ---
    content_wrapper = ui.column().classes("w-full gap-0")
    content_wrapper.set_visibility(False)

    with content_wrapper:
        # Static KPI Summary Strip
        kpi_labels: dict[str, ui.label] = {}
        with ui.grid(columns=4).classes("w-full gap-4 mb-5"):
            for key, title, icon_name, accent in [
                ("total", "Active Containers", "inventory_2", "#38bdf8"),
                ("safe", "Safe", "check_circle", "#10b981"),
                ("risk", "At Risk", "warning", "#f59e0b"),
                ("spoil", "Spoiling", "dangerous", "#ef4444"),
            ]:
                with ui.card().classes("hub-card p-4").style(f"border-top: 3px solid {accent};"):
                    with ui.row().classes("w-full items-center justify-between"):
                        with ui.column().classes("gap-0"):
                            ui.label(title).classes("text-xs uppercase tracking-wider text-slate-400")
                            kpi_labels[key] = ui.label("0").classes("text-3xl font-bold text-slate-100 mt-1")
                        ui.icon(icon_name, size="32px").style(f"color: {accent}; opacity: 0.85;")

        # ======================================================================
        # TAB 1: Fleet Status Board
        # ======================================================================
        panel_board = ui.column().classes("w-full gap-0")
        with panel_board:
            with ui.row().classes("w-full items-center justify-between mb-4"):
                crop_select = ui.select(["All"], label="Filter by Crop", value="All").props("outlined dense dark").classes("w-56")
                board_count_lbl = ui.label("Showing 0 containers").classes("text-xs text-slate-400")

            @ui.refreshable
            def render_board_cards() -> None:
                latest = state["latest"]
                if latest.empty:
                    return
                filtered = latest if state["selected_crop"] == "All" else latest[latest["crop"] == state["selected_crop"]]
                board_count_lbl.set_text(f"Showing {len(filtered)} containers")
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

            render_board_cards()

        # ======================================================================
        # TAB 2: Container Telemetry (Static Gauges + Static Time-Series)
        # ======================================================================
        panel_telemetry = ui.column().classes("w-full gap-0")
        panel_telemetry.set_visibility(False)
        with panel_telemetry:
            with ui.row().classes("w-full items-center justify-between mb-4"):
                tel_cid_select = ui.select([], label="Select Container").props("outlined dense dark").classes("w-64")
                with ui.row().classes("items-center gap-3"):
                    tel_mute_btn = ui.button("Mute Buzzer", icon="volume_up").props("outline color=slate-4 dense")
                    tel_status_pill = ui.row().classes("items-center gap-2 px-3 py-1 rounded-full")
                    with tel_status_pill:
                        tel_status_icon = ui.icon("check_circle", size="18px")
                        tel_status_lbl = ui.label("Stage 1 Status: Safe").classes("text-sm font-bold")

            with ui.grid(columns=3).classes("w-full gap-4 mb-4"):
                with ui.card().classes("hub-card p-2"):
                    gauge_rh = ui.plotly(make_empty_dark_figure(210)).classes("w-full")
                with ui.card().classes("hub-card p-2"):
                    gauge_temp = ui.plotly(make_empty_dark_figure(210)).classes("w-full")
                with ui.card().classes("hub-card p-2"):
                    gauge_mq = ui.plotly(make_empty_dark_figure(210)).classes("w-full")

            tel_stats: dict[str, ui.label] = {}
            with ui.grid(columns=5).classes("w-full gap-3 mb-4"):
                for key, lbl, clr in [
                    ("mq_raw", "MQ135 Raw Voltage", "text-violet-300"),
                    ("mq_rate", "MQ135 Rise Rate", "text-rose-300"),
                    ("hrs65", "Exposure ≥65% RH", "text-amber-300"),
                    ("rh_mm", "RH Min / Max", "text-emerald-300"),
                    ("pts", "Logged Samples", "text-sky-300"),
                ]:
                    with ui.column().classes("metric-box gap-0"):
                        ui.label(lbl).classes("text-[11px] uppercase tracking-wider text-slate-400")
                        tel_stats[key] = ui.label("—").classes(f"text-base font-bold {clr}")

            with ui.card().classes("hub-card w-full p-3"):
                tel_ts_plot = ui.plotly(make_empty_dark_figure(540)).classes("w-full")

        # ======================================================================
        # TAB 3: Digital Twin, Live 3D Contour, Custom CAD & Saved Orientation
        # ======================================================================
        panel_twin = ui.column().classes("w-full gap-0")
        panel_twin.set_visibility(False)
        with panel_twin:
            with ui.row().classes("w-full items-center justify-between mb-4"):
                twin_cid_select = ui.select([], label="Digital Twin Target Container").props("outlined dense dark").classes("w-64")
                with ui.row().classes("items-center gap-3"):
                    twin_relay_badge = ui.badge("Relay (AUTO): OFF", color="grey").classes("text-xs px-3 py-1")
                    twin_override_btn = ui.button("Force Relay ON", icon="power_settings_new").props("outline color=amber-4 dense")

            with ui.grid(columns=2).classes("w-full gap-4"):
                # Left Column: Persistent 3D WebGL Viewport + Live Contour + CAD + Orientation
                with ui.card().classes("hub-card p-4 gap-3"):
                    with ui.row().classes("w-full items-center justify-between"):
                        with ui.column().classes("gap-0"):
                            ui.label("3D Cyber-Physical Container Twin").classes("text-base font-bold text-slate-100")
                            cad_status_lbl = ui.label("Default Procedural Cylinder (upload .STL / .OBJ below)").classes("text-xs text-slate-400")
                        cad_default_btn = ui.button("Default Bin", icon="restore").props("flat dense size=sm color=grey-4")

                    with ui.row().classes("w-full items-center gap-3 no-wrap"):
                        color_mode_select = ui.select(
                            {
                                "turbo_rh": "Ansys Turbo — Live Humidity Contour",
                                "turbo_temp": "Ansys Turbo — Live Thermal Contour",
                                "turbo_mq": "Ansys Turbo — Live MQ135 Odour Plume",
                                "solid": "Solid Spoilage Status Color",
                            },
                            label="Live 3D Contour Map (Saved)",
                            value=CAD_STATE["color_mode"],
                        ).props("outlined dense dark").classes("flex-grow")

                        bench_scale_switch = ui.switch(
                            "High-Sensitivity Scale",
                            value=CAD_STATE["bench_scale"],
                        ).classes("text-xs text-amber-300")

                    # Live 3D mapping telemetry indicator
                    twin_live_strip = ui.label("Live 3D Field: waiting for telemetry...").classes(
                        "text-[11px] font-mono text-sky-300 bg-slate-900/80 border border-slate-800 rounded px-2.5 py-1"
                    )

                    # Static 3D WebGL Plotly widget (never destroyed -> zero context leak)
                    twin_3d_plot = ui.plotly(make_empty_dark_figure(390)).classes("w-full")

                    ui.separator().classes("bg-slate-800")

                    # Uploader with constructor-bound on_upload handler
                    ui.upload(
                        label="Upload Custom CAD Model (.stl or .obj — saved automatically between runs)",
                        auto_upload=True,
                        on_upload=_upload_proxy,
                    ).props('accept=".stl,.obj" dark flat bordered color=emerald-6').classes("w-full")

                    # Always-visible 3-Axis Orientation Controls (works on Custom CAD & Default Cylinder)
                    rot_labels: dict[str, ui.label] = {}
                    rot_sliders: dict[str, ui.slider] = {}
                    with ui.column().classes("w-full gap-1"):
                        with ui.row().classes("w-full items-center justify-between mt-1"):
                            ui.label("3D MODEL ORIENTATION (SAVED BETWEEN RUNS)").classes("text-[11px] font-bold tracking-wider text-slate-400")
                            cad_reset_btn = ui.button("Reset Angles", icon="restart_alt").props("flat dense size=xs color=grey-4")

                        for axis_lbl, axis_key, color_name in [
                            ("X-Axis (Roll)", "rot_x_deg", "red"),
                            ("Y-Axis (Pitch)", "rot_y_deg", "green"),
                            ("Z-Axis (Yaw)", "rot_z_deg", "blue"),
                        ]:
                            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                                rot_labels[axis_key] = ui.label(f"{axis_lbl}: {CAD_STATE[axis_key]:+.0f}°").classes("text-xs text-slate-300 w-32")
                                rot_sliders[axis_key] = ui.slider(
                                    min=-180, max=180, step=15, value=CAD_STATE[axis_key],
                                ).props(f"color={color_name} dense").classes("flex-grow")
                                ui.button(
                                    "+90°",
                                    on_click=lambda k=axis_key: nudge_cad_rotation(k, 90.0),
                                ).props("outline dense size=xs color=slate-4")

                # Right Column: Biophysical State & Static What-If Simulator
                with ui.card().classes("hub-card p-4 gap-4"):
                    ui.label("Biophysical State & What-If Simulator").classes("text-base font-bold text-slate-100")

                    with ui.grid(columns=2).classes("w-full gap-3"):
                        with ui.column().classes("metric-box gap-0"):
                            ui.label("Est. Kernel Moisture (EMC)").classes("text-[11px] text-slate-400")
                            emc_val_lbl = ui.label("—").classes("text-xl font-bold text-emerald-400")
                            emc_lim_lbl = ui.label("FAO Safe Limit: —").classes("text-[11px] text-slate-400")

                        with ui.column().classes("metric-box gap-0"):
                            ui.label("Remaining Safe Life (RSSL)").classes("text-[11px] text-slate-400")
                            rssl_val_lbl = ui.label("—").classes("text-xl font-bold text-emerald-400")
                            aw_val_lbl = ui.label("Water Activity (aw): —").classes("text-[11px] text-slate-400")

                    ui.separator().classes("bg-slate-800")

                    sim_dt_lbl = ui.label("What-If Ambient Temp Shift: +0.0 °C").classes("text-xs text-slate-300")
                    sim_dt_slider = ui.slider(min=-10, max=15, step=0.5, value=0.0).props("color=orange")

                    sim_drh_lbl = ui.label("What-If Headspace RH Shift: +0.0%").classes("text-xs text-slate-300")
                    sim_drh_slider = ui.slider(min=-20, max=25, step=1.0, value=0.0).props("color=emerald")

                    with ui.row().classes("w-full items-center justify-between"):
                        sim_aer_switch = ui.switch("Simulate Aeration Fan Drying (-8% RH)", value=False).classes("text-sm text-sky-300")
                        reset_sim_btn = ui.button("Reset Sliders", icon="restart_alt").props("flat dense size=sm color=grey-4")

        # ======================================================================
        # TAB 4: Stage 1 (Rules) vs. Stage 2 (Random Forest ML)
        # ======================================================================
        panel_ml = ui.column().classes("w-full gap-0")
        panel_ml.set_visibility(False)
        with panel_ml:
            ml_live_box = ui.column().classes("w-full gap-0")
            with ml_live_box:
                ui.label("Live Stage 1 (Rules) vs. Stage 2 (Random Forest Inference)").classes("text-base font-bold text-slate-100 mb-1")
                ui.label("Using reference Random Forest trained on the 18-container trial baseline until laboratory ground-truth labels are logged.").classes("text-xs text-slate-400 mb-4")

                @ui.refreshable
                def render_ml_live_cards() -> None:
                    latest = state["latest"]
                    if latest.empty or "lab_class" in state["df"].columns:
                        return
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

                render_ml_live_cards()

                f_ref_imp = px.bar(
                    x=REFERENCE_FEAT_IMP.values, y=REFERENCE_FEAT_IMP.index, orientation="h",
                    title="Reference Random Forest Sensor Feature Importance",
                    labels={"x": "Mean Decrease in Impurity", "y": "Feature"},
                )
                f_ref_imp.update_layout(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0f172a", height=320, margin=dict(t=45, b=25))
                with ui.card().classes("hub-card w-full p-4"):
                    ui.plotly(f_ref_imp).classes("w-full")

            ml_trial_box = ui.column().classes("w-full gap-0")
            ml_trial_box.set_visibility(False)
            with ml_trial_box:
                ml_loading_lbl = ui.label("Computing 18-fold LOCO-CV Random Forest (cached after first run)...").classes("text-xs text-amber-300 mb-3")
                ml_loading_lbl.set_visibility(False)
                with ui.grid(columns=2).classes("w-full gap-4"):
                    with ui.card().classes("hub-card p-4"):
                        ui.label("Stage 1: Transparent Rules").classes("text-base font-bold text-slate-100")
                        ml_s1_metrics_lbl = ui.label("—").classes("text-xs text-slate-400 mb-2")
                        ml_cm1_plot = ui.plotly(make_empty_dark_figure(330)).classes("w-full")

                    with ui.card().classes("hub-card p-4"):
                        ui.label("Stage 2: Random Forest (LOCO-CV)").classes("text-base font-bold text-slate-100")
                        ml_s2_metrics_lbl = ui.label("—").classes("text-xs text-slate-400 mb-2")
                        ml_cm2_plot = ui.plotly(make_empty_dark_figure(330)).classes("w-full")

                with ui.card().classes("hub-card w-full p-4 mt-4"):
                    ml_loco_imp_plot = ui.plotly(make_empty_dark_figure(340)).classes("w-full")

    # ==========================================================================
    # 6. IN-PLACE UPDATE FUNCTIONS & EVENT WIRING
    # ==========================================================================
    def _sync_select_options(sel: ui.select, new_opts: list[str], target_val: str) -> None:
        """Update dropdown options/value without re-triggering user change handlers."""
        if list(sel.options) != new_opts or sel.value != target_val:
            state["syncing_ui"] = True
            try:
                sel.set_options(new_opts, value=target_val)
            finally:
                state["syncing_ui"] = False

    def update_board_tab(force: bool = False) -> None:
        """Refresh fleet cards only when telemetry version, crop filter, or mute state changes."""
        latest = state["latest"]
        if latest.empty:
            return
        crops = ["All"] + sorted(latest["crop"].unique().tolist())
        if state["selected_crop"] not in crops:
            state["selected_crop"] = "All"
        _sync_select_options(crop_select, crops, state["selected_crop"])

        board_key = (
            state["data_version"],
            state["selected_crop"],
            ACTUATOR_STATE["global_mute"],
            frozenset(ACTUATOR_STATE["muted_containers"]),
        )
        if force or board_key != state["last_board_key"]:
            state["last_board_key"] = board_key
            render_board_cards.refresh()

    def update_telemetry_tab(force: bool = False) -> None:
        """Update gauges, summary metrics, and synchronized time-series plot in place."""
        df = state["df"]
        if df.empty:
            return
        cids = sorted(df["container_id"].unique().tolist())
        if state["selected_cid"] not in cids:
            state["selected_cid"] = cids[0]
        sel_cid = state["selected_cid"]
        _sync_select_options(tel_cid_select, cids, sel_cid)

        cdf = df[df["container_id"] == sel_cid]
        if cdf.empty:
            return
        cur = cdf.iloc[-1]
        cur_status = str(cur["stage1_class"])
        cur_meta = STATUS_META[cur_status]
        sel_muted = ACTUATOR_STATE["global_mute"] or (sel_cid in ACTUATOR_STATE["muted_containers"])

        tel_mute_btn.set_text("Buzzer Muted" if sel_muted else "Mute Buzzer")
        tel_mute_btn.props(
            f"icon={'volume_off' if sel_muted else 'volume_up'} "
            f"{'unelevated color=rose-7' if sel_muted else 'outline color=slate-4'} dense",
            remove="unelevated outline color",
        )
        tel_status_pill.style(
            f"background:{cur_meta['bg']}; color:{cur_meta['hex']}; border: 1px solid {cur_meta['hex']}55;"
        )
        tel_status_icon.props(f"name={cur_meta['icon']}")
        tel_status_lbl.set_text(f"Stage 1 Status: {cur_status}")

        tel_key = (state["data_version"], sel_cid)
        if not force and tel_key == state["last_tel_key"]:
            return
        state["last_tel_key"] = tel_key

        _update_plot(gauge_rh, make_gauge(
            "Relative Humidity (DHT22)", float(cur["rh_pct"]), 0, 100, "%", "#10b981",
            [{"range": [0, 65], "color": "rgba(16,185,129,0.15)"},
             {"range": [65, 75], "color": "rgba(245,158,11,0.20)"},
             {"range": [75, 100], "color": "rgba(239,68,68,0.22)"}],
            threshold=65.0,
        ))
        _update_plot(gauge_temp, make_gauge(
            "Headspace Temperature (DHT22)", float(cur["temp_C"]), 0, 50, " °C", "#f97316",
            [{"range": [0, 25], "color": "rgba(56,189,248,0.15)"},
             {"range": [25, 35], "color": "rgba(249,115,22,0.18)"},
             {"range": [35, 50], "color": "rgba(239,68,68,0.22)"}],
        ))
        _update_plot(gauge_mq, make_gauge(
            "MQ135 Odour Shift (ΔV)", float(cur["mq135_delta_V"]), -0.2, 1.5, " V", "#a78bfa",
            [{"range": [-0.2, 0.15], "color": "rgba(16,185,129,0.15)"},
             {"range": [0.15, 0.45], "color": "rgba(245,158,11,0.20)"},
             {"range": [0.45, 1.5], "color": "rgba(239,68,68,0.22)"}],
        ))

        tel_stats["mq_raw"].set_text(f"{cur['mq135_V']:.3f} V")
        tel_stats["mq_rate"].set_text(f"{cur['mq_rate_V_day']:+.4f} V/day")
        tel_stats["hrs65"].set_text(f"{cur['hrs_above_65rh']:.2f} hrs")
        tel_stats["rh_mm"].set_text(f"{cdf['rh_pct'].min():.1f}% / {cdf['rh_pct'].max():.1f}%")
        tel_stats["pts"].set_text(f"{len(cdf)} pts")

        _update_plot(tel_ts_plot, make_telemetry_subplots(cdf))

    def update_twin_metrics_and_controls() -> tuple[float, float, float, float, str, bool, str] | None:
        """Fast (<1 ms) in-place update of Tab 3 numeric labels, badges, and CAD status."""
        df = state["df"]
        if df.empty:
            return None
        cids = sorted(df["container_id"].unique().tolist())
        if state["selected_cid"] not in cids:
            state["selected_cid"] = cids[0]
        sel_cid = state["selected_cid"]
        _sync_select_options(twin_cid_select, cids, sel_cid)

        cdf = df[df["container_id"] == sel_cid]
        if cdf.empty:
            return None
        cur = cdf.iloc[-1]
        crop = str(cur["crop"])
        fao_limit = CROP_PHYSICS.get(crop, CROP_PHYSICS["groundnut"])["fao_safe_mc_wb"]

        aeration_rh_drop = -8.0 if state["sim_aeration"] else 0.0
        sim_T = float(np.clip(cur["temp_C"] + state["sim_dT"], 5.0, 55.0))
        sim_RH = float(np.clip(cur["rh_pct"] + state["sim_dRH"] + aeration_rh_drop, 10.0, 99.0))
        mq_delta_V = float(cur["mq135_delta_V"])
        sim_aw = sim_RH / 100.0
        sim_emc = calc_emc_wb(sim_RH, sim_T, crop)
        sim_rssl = calc_rssl_days(sim_RH, sim_T, float(cur["hrs_above_65rh"]), float(cur["mq_rate_V_day"]))
        sim_status = "Spoiling" if (sim_RH >= 75.0 or sim_rssl < 7.0) else ("At risk" if sim_RH >= 65.0 else "Safe")

        fan_live_on = (
            ACTUATOR_STATE["last_fan_cmd"].get(sel_cid, float(cur["rh_pct"]) >= 65.0)
            if ACTUATOR_STATE["fan_auto"]
            else ACTUATOR_STATE["fan_manual_on"]
        )

        mode_tag = "AUTO" if ACTUATOR_STATE["fan_auto"] else "OVERRIDE"
        twin_relay_badge.set_text(f"Relay ({mode_tag}): {'ON' if fan_live_on else 'OFF'}")
        twin_relay_badge.props(f"color={'sky' if fan_live_on else 'grey'}")

        override_is_on = (not ACTUATOR_STATE["fan_auto"]) and ACTUATOR_STATE["fan_manual_on"]
        twin_override_btn.set_text("Force Relay OFF" if override_is_on else "Force Relay ON")
        twin_override_btn.props(
            f"{'unelevated color=rose-7' if override_is_on else 'outline color=amber-4'} dense",
            remove="unelevated outline color",
        )

        has_cad = CAD_STATE["mesh"] is not None
        cad_default_btn.set_visibility(has_cad)
        if has_cad:
            cad_status_lbl.set_text(f"Custom CAD: {CAD_STATE['original_name']} ({len(CAD_STATE['mesh'][1]):,} faces)")
            cad_status_lbl.classes(replace="text-xs text-emerald-400")
        else:
            cad_status_lbl.set_text("Default Procedural Cylinder (upload .STL / .OBJ below)")
            cad_status_lbl.classes(replace="text-xs text-slate-400")

        twin_live_strip.set_text(
            f"Live 3D Field ({state['last_sync']}): RH {sim_RH:.1f}% | Temp {sim_T:.1f}°C | "
            f"MQ135 ΔV {mq_delta_V:+.3f}V | Rot ({CAD_STATE['rot_x_deg']:+.0f}°, {CAD_STATE['rot_y_deg']:+.0f}°, {CAD_STATE['rot_z_deg']:+.0f}°)"
        )

        mc_clr = "text-rose-400" if sim_emc > fao_limit else "text-emerald-400"
        emc_val_lbl.set_text(f"{sim_emc:.2f}% wb")
        emc_val_lbl.classes(replace=f"text-xl font-bold {mc_clr}")
        emc_lim_lbl.set_text(f"FAO Safe Limit: ≤ {fao_limit:.1f}%")

        rssl_clr = "text-rose-400" if sim_rssl < 14 else ("text-amber-400" if sim_rssl < 45 else "text-emerald-400")
        rssl_val_lbl.set_text(f"{sim_rssl:.1f} days")
        rssl_val_lbl.classes(replace=f"text-xl font-bold {rssl_clr}")
        aw_val_lbl.set_text(f"Water Activity (aw): {sim_aw:.3f}")

        sim_dt_lbl.set_text(f"What-If Ambient Temp Shift: {state['sim_dT']:+.1f} °C (Sim: {sim_T:.1f} °C)")
        sim_drh_lbl.set_text(f"What-If Headspace RH Shift: {state['sim_dRH']:+.1f}% (Sim: {sim_RH:.1f}%)")

        return sim_RH, sim_T, mq_delta_V, sim_emc, sim_status, (fan_live_on or state["sim_aeration"]), crop

    def update_twin_tab(force_3d: bool = False) -> None:
        """Redraw the 3D Digital Twin WebGL plot only when sensor state, CAD, or angles change."""
        res = update_twin_metrics_and_controls()
        if res is None:
            return
        sim_RH, sim_T, mq_delta_V, sim_emc, sim_status, fan_vis, crop = res
        twin_3d_key = (
            state["selected_cid"],
            round(sim_RH, 2),
            round(sim_T, 2),
            round(mq_delta_V, 3),
            sim_status,
            fan_vis,
            CAD_STATE["file_name"],
            CAD_STATE["rot_x_deg"],
            CAD_STATE["rot_y_deg"],
            CAD_STATE["rot_z_deg"],
            CAD_STATE["color_mode"],
            CAD_STATE["bench_scale"],
        )
        if force_3d or twin_3d_key != state["last_twin_3d_key"]:
            state["last_twin_3d_key"] = twin_3d_key
            _update_plot(
                twin_3d_plot,
                make_3d_container_twin(sim_RH, sim_T, mq_delta_V, sim_emc, sim_status, fan_vis, crop),
            )

    def schedule_twin_3d_update(save_cfg: bool = False) -> None:
        """150 ms debounce so continuous slider drags stay fluid without flooding WebView2."""
        if state["twin_debounce_timer"] is not None:
            state["twin_debounce_timer"].cancel()

        def _fire() -> None:
            state["twin_debounce_timer"] = None
            if save_cfg:
                save_cad_config()
            update_twin_tab(force_3d=True)

        state["twin_debounce_timer"] = ui.timer(0.15, _fire, once=True)

    async def update_ml_tab(force: bool = False) -> None:
        """Update Live RF inference cards or cached 18-fold LOCO-CV confusion matrices."""
        df = state["df"]
        if df.empty:
            return
        is_trial = "lab_class" in df.columns
        ml_live_box.set_visibility(not is_trial)
        ml_trial_box.set_visibility(is_trial)

        if not is_trial:
            live_key = state["data_version"]
            if force or live_key != state["last_ml_live_key"]:
                state["last_ml_live_key"] = live_key
                render_ml_live_cards.refresh()
        else:
            trial_key = round(float(state["fallback_ctrl_rate"]), 5)
            if not force and trial_key == state["last_ml_trial_key"]:
                return
            state["last_ml_trial_key"] = trial_key

            if trial_key not in LOCO_CACHE:
                ml_loading_lbl.set_visibility(True)
            bundle = await run.io_bound(compute_loco_rf_bundle, df, trial_key)
            ml_loading_lbl.set_visibility(False)

            ml_s1_metrics_lbl.set_text(f"Spoiling Caught: {bundle['sc1']:.1f}%  |  False Alarm Rate: {bundle['fa1']:.1f}%")
            ml_s2_metrics_lbl.set_text(f"Spoiling Caught: {bundle['sc2']:.1f}%  |  False Alarm Rate: {bundle['fa2']:.1f}%")

            f1 = px.imshow(bundle["cm1"], x=CLASSES, y=CLASSES, text_auto=True, color_continuous_scale="Blues")
            f1.update_layout(template="plotly_dark", paper_bgcolor="#111827", height=330, margin=dict(t=20, b=20))
            _update_plot(ml_cm1_plot, f1)

            f2 = px.imshow(bundle["cm2"], x=CLASSES, y=CLASSES, text_auto=True, color_continuous_scale="Greens")
            f2.update_layout(template="plotly_dark", paper_bgcolor="#111827", height=330, margin=dict(t=20, b=20))
            _update_plot(ml_cm2_plot, f2)

            f_imp = px.bar(
                x=bundle["feat_imp"].values, y=bundle["feat_imp"].index, orientation="h",
                title="Random Forest Sensor Feature Importance",
                labels={"x": "Mean Decrease in Impurity", "y": "Feature"},
            )
            f_imp.update_layout(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0f172a", height=340, margin=dict(t=45, b=25))
            _update_plot(ml_loco_imp_plot, f_imp)

    async def update_active_tab(force: bool = False) -> None:
        """Dispatch update only to the currently visible tab."""
        tab = state["active_tab"]
        if tab == "board":
            update_board_tab(force=force)
        elif tab == "telemetry":
            update_telemetry_tab(force=force)
        elif tab == "twin":
            update_twin_tab(force_3d=force)
        elif tab == "ml":
            await update_ml_tab(force=force)

    async def refresh_data(force: bool = False) -> None:
        """Non-blocking, exception-safe telemetry refresh with SQLite MAX(id) change detection."""
        if state["refreshing"]:
            return
        state["refreshing"] = True
        try:
            if state["mode"] == "Live ESP32 Wi-Fi DB":
                max_id = await run.io_bound(get_latest_db_id)
                if not force and max_id == state["last_row_id"]:
                    return
                state["last_row_id"] = max_id
                raw = await run.io_bound(load_live_sqlite_data)
                proc = await run.io_bound(process_telemetry, raw, state["fallback_ctrl_rate"]) if not raw.empty else pd.DataFrame()
            else:
                if not force and state["last_row_id"] == -999:
                    return
                state["last_row_id"] = -999
                if abs(state["fallback_ctrl_rate"] - 0.002) < 1e-9:
                    proc = DEMO_PROC
                else:
                    proc = await run.io_bound(process_telemetry, DEMO_DF, state["fallback_ctrl_rate"])

            state["df"] = proc
            state["latest"] = proc.groupby("container_id").tail(1).sort_values("container_id") if not proc.empty else pd.DataFrame()
            state["data_version"] += 1
            state["last_sync"] = datetime.now().strftime("%H:%M:%S")
            sync_label.set_text(f"Last sync: {state['last_sync']}")

            has_data = not state["latest"].empty
            empty_banner.set_visibility(not has_data)
            content_wrapper.set_visibility(has_data)

            if has_data:
                latest = state["latest"]
                cids = sorted(latest["container_id"].unique().tolist())
                if state["selected_cid"] not in cids:
                    state["selected_cid"] = cids[0]

                kpi_labels["total"].set_text(str(len(latest)))
                kpi_labels["safe"].set_text(str(int((latest["stage1_class"] == "Safe").sum())))
                kpi_labels["risk"].set_text(str(int((latest["stage1_class"] == "At risk").sum())))
                kpi_labels["spoil"].set_text(str(int((latest["stage1_class"] == "Spoiling").sum())))

                await update_active_tab(force=force)
        except Exception as exc:
            print(f"[Refresh Error] {exc}")
        finally:
            state["refreshing"] = False

    # --- Action Handlers ---
    async def on_mode_change(e) -> None:
        state["mode"] = e.value
        state["last_row_id"] = -1
        await refresh_data(force=True)

    async def on_ctrl_rate_change(e) -> None:
        state["fallback_ctrl_rate"] = float(e.value or 0.002)
        await refresh_data(force=True)

    async def on_refresh_click() -> None:
        await refresh_data(force=True)

    def toggle_container_mute(cid: str) -> None:
        if cid in ACTUATOR_STATE["muted_containers"]:
            ACTUATOR_STATE["muted_containers"].remove(cid)
            ui.notify(f"{cid}: Buzzer unmuted", type="positive")
        else:
            ACTUATOR_STATE["muted_containers"].add(cid)
            ui.notify(f"{cid}: Buzzer muted", type="warning")
        update_board_tab(force=True)
        if state["active_tab"] == "telemetry":
            update_telemetry_tab(force=False)

    def toggle_relay_override() -> None:
        ACTUATOR_STATE["fan_auto"] = False
        ACTUATOR_STATE["fan_manual_on"] = not ACTUATOR_STATE["fan_manual_on"]
        state["syncing_ui"] = True
        try:
            auto_fan_switch.set_value(False)
        finally:
            state["syncing_ui"] = False
        state_txt = "ON (Forced)" if ACTUATOR_STATE["fan_manual_on"] else "OFF (Forced)"
        ui.notify(f"Relay Override: {state_txt} — applies on next ESP32 packet", type="warning")
        if state["active_tab"] == "twin":
            update_twin_tab(force_3d=True)

    def on_auto_fan_change(e) -> None:
        if state["syncing_ui"]:
            return
        ACTUATOR_STATE["fan_auto"] = bool(e.value)
        if state["active_tab"] == "twin":
            update_twin_tab(force_3d=True)

    def on_global_mute_change(e) -> None:
        ACTUATOR_STATE["global_mute"] = bool(e.value)
        ui.notify("All buzzers muted" if e.value else "Buzzers unmuted", type="warning" if e.value else "positive")
        update_board_tab(force=True)
        if state["active_tab"] == "telemetry":
            update_telemetry_tab(force=False)

    async def on_tab_change(e) -> None:
        new_tab = e.value
        state["active_tab"] = new_tab
        panel_board.set_visibility(new_tab == "board")
        panel_telemetry.set_visibility(new_tab == "telemetry")
        panel_twin.set_visibility(new_tab == "twin")
        panel_ml.set_visibility(new_tab == "ml")
        await update_active_tab(force=False)
        ui.run_javascript("setTimeout(() => window.dispatchEvent(new Event('resize')), 50);")

    def on_cid_change(e) -> None:
        if state["syncing_ui"] or not e.value:
            return
        state["selected_cid"] = e.value
        if state["active_tab"] == "telemetry":
            update_telemetry_tab(force=True)
        elif state["active_tab"] == "twin":
            update_twin_tab(force_3d=True)

    def on_crop_change(e) -> None:
        if state["syncing_ui"] or not e.value:
            return
        state["selected_crop"] = e.value
        update_board_tab(force=True)

    async def handle_cad_upload(e) -> None:
        """Persist uploaded .stl/.obj CAD file off the UI loop and update 3D viewport in place."""
        try:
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
            await run.io_bound(saved_path.write_bytes, raw_bytes)
            mesh = await run.io_bound(load_cad_mesh, saved_path)

            CAD_STATE["file_name"] = saved_path.name
            CAD_STATE["original_name"] = filename
            CAD_STATE["mesh"] = mesh
            await run.io_bound(save_cad_config)
            ui.notify(f"Saved CAD '{filename}' ({len(mesh[1]):,} faces, {len(mesh[0]):,} welded verts)", type="positive")
            update_twin_tab(force_3d=True)
        except Exception as exc:
            ui.notify(f"CAD load failed: {exc}", type="negative")

    def _update_rot_label(axis_key: str) -> None:
        names = {"rot_x_deg": "X-Axis (Roll)", "rot_y_deg": "Y-Axis (Pitch)", "rot_z_deg": "Z-Axis (Yaw)"}
        rot_labels[axis_key].set_text(f"{names[axis_key]}: {CAD_STATE[axis_key]:+.0f}°")

    def on_rot_slider_change(axis_key: str, deg_val: float) -> None:
        if state["syncing_ui"]:
            return
        CAD_STATE[axis_key] = ((float(deg_val) + 180.0) % 360.0) - 180.0
        _update_rot_label(axis_key)
        update_twin_metrics_and_controls()
        schedule_twin_3d_update(save_cfg=True)

    def nudge_cad_rotation(axis_key: str, delta_deg: float) -> None:
        wrapped = ((float(CAD_STATE[axis_key]) + delta_deg + 180.0) % 360.0) - 180.0
        CAD_STATE[axis_key] = wrapped
        state["syncing_ui"] = True
        try:
            rot_sliders[axis_key].set_value(wrapped)
        finally:
            state["syncing_ui"] = False
        _update_rot_label(axis_key)
        save_cad_config()
        update_twin_tab(force_3d=True)

    def reset_cad_orientation() -> None:
        state["syncing_ui"] = True
        try:
            for k in ("rot_x_deg", "rot_y_deg", "rot_z_deg"):
                CAD_STATE[k] = 0.0
                rot_sliders[k].set_value(0.0)
                _update_rot_label(k)
        finally:
            state["syncing_ui"] = False
        save_cad_config()
        update_twin_tab(force_3d=True)

    def revert_to_default_cylinder() -> None:
        CAD_STATE["file_name"] = None
        CAD_STATE["original_name"] = None
        CAD_STATE["mesh"] = None
        save_cad_config()
        ui.notify("Reverted to default 3D grain bin cylinder", type="info")
        update_twin_tab(force_3d=True)

    def on_sim_slider_change(key: str, val: float) -> None:
        if state["syncing_ui"]:
            return
        state[key] = float(val)
        update_twin_metrics_and_controls()
        schedule_twin_3d_update(save_cfg=False)

    def on_sim_aeration_change(e) -> None:
        if state["syncing_ui"]:
            return
        state["sim_aeration"] = bool(e.value)
        update_twin_tab(force_3d=True)

    def reset_what_if() -> None:
        state["syncing_ui"] = True
        try:
            state["sim_dT"] = 0.0
            state["sim_dRH"] = 0.0
            state["sim_aeration"] = False
            sim_dt_slider.set_value(0.0)
            sim_drh_slider.set_value(0.0)
            sim_aer_switch.set_value(False)
        finally:
            state["syncing_ui"] = False
        update_twin_tab(force_3d=True)

    # --- Wire All Static Widget Events ---
    mode_radio.on_value_change(on_mode_change)
    auto_fan_switch.on_value_change(on_auto_fan_change)
    sidebar_override_btn.on_click(toggle_relay_override)
    global_mute_switch.on_value_change(on_global_mute_change)
    ctrl_rate_input.on_value_change(on_ctrl_rate_change)
    refresh_now_btn.on_click(on_refresh_click)

    nav_tabs.on_value_change(on_tab_change)
    crop_select.on_value_change(on_crop_change)
    tel_cid_select.on_value_change(on_cid_change)
    tel_mute_btn.on_click(lambda: toggle_container_mute(state["selected_cid"]) if state["selected_cid"] else None)

    twin_cid_select.on_value_change(on_cid_change)
    twin_override_btn.on_click(toggle_relay_override)
    cad_default_btn.on_click(revert_to_default_cylinder)
    color_mode_select.on_value_change(lambda e: (CAD_STATE.update(color_mode=e.value), save_cad_config(), update_twin_tab(force_3d=True)))
    bench_scale_switch.on_value_change(lambda e: (CAD_STATE.update(bench_scale=bool(e.value)), save_cad_config(), update_twin_tab(force_3d=True)))
    cad_reset_btn.on_click(reset_cad_orientation)

    for k in ("rot_x_deg", "rot_y_deg", "rot_z_deg"):
        rot_sliders[k].on_value_change(lambda e, key=k: on_rot_slider_change(key, e.value))

    sim_dt_slider.on_value_change(lambda e: on_sim_slider_change("sim_dT", e.value))
    sim_drh_slider.on_value_change(lambda e: on_sim_slider_change("sim_dRH", e.value))
    sim_aer_switch.on_value_change(on_sim_aeration_change)
    reset_sim_btn.on_click(reset_what_if)

    # Initial load + 2-second non-blocking live polling timer
    async def _initial_load() -> None:
        await refresh_data(force=True)

    async def _poll_tick() -> None:
        if state["mode"] == "Live ESP32 Wi-Fi DB" and state["auto_refresh"]:
            await refresh_data(force=False)

    ui.timer(0.05, _initial_load, once=True)
    ui.timer(2.0, _poll_tick)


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