<h1 align="center">Grain Spoilage Cyber-Physical Digital Twin Hub</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Edge-ESP32%20%2B%20FreeRTOS-E7352C?logo=espressif&logoColor=white" alt="ESP32" />
  <img src="https://img.shields.io/badge/3D%20Twin-Plotly%20WebGL%20%2F%20Ansys%20Turbo-3F4F75" alt="Plotly 3D" />
  <img src="https://img.shields.io/badge/ML-Random%20Forest%20(LOCO--CV)-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <br>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/UI-NiceGUI%20%2F%20WebView2-10b981" alt="NiceGUI" />
  <img src="https://img.shields.io/badge/API-FastAPI%20%2B%20SQLite%20WAL-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
</p>

A bidirectional **cyber-physical Digital Twin** for post-harvest grain storage monitoring and automated spoilage mitigation—engineered for **groundnut** and **green gram**. The system links an ESP32 hardware sensor/actuator edge node to a standalone Windows desktop hub featuring ASABE D245.6 moisture sorption physics, live 3D CAD Ansys Turbo contour mapping, two-stage spoilage classification (transparent rules vs. Random Forest ML), and closed-loop aeration fan control.

<p align="center">
  <img src="Real_Hardware_1.jpg" width="45%" alt="Real Prototype Hardware View 1" />
  <img src="Real_Hardware_2.jpg" width="45%" alt="Real Prototype Hardware View 2" />
</p>

---

## Table of Contents

1. [Executive Summary & Engineering Rationale](#1-executive-summary--engineering-rationale)
2. [System Architecture & Data Flow](#2-system-architecture--data-flow)
3. [Hardware Schematic, BOM & Pinout](#3-hardware-schematic-bom--pinout)
4. [Biophysical Digital Twin & ML Formulation](#4-biophysical-digital-twin--ml-formulation)
5. [Bidirectional Telemetry API & Database Schema](#5-bidirectional-telemetry-api--database-schema)
6. [ESP32 Edge Firmware Architecture](#6-esp32-edge-firmware-architecture)
7. [Desktop Digital Twin Hub Interface](#7-desktop-digital-twin-hub-interface)
8. [Repository Structure](#8-repository-structure)
9. [Installation, Flashing & Setup](#9-installation-flashing--setup)
10. [Troubleshooting & Diagnostics](#10-troubleshooting--diagnostics)
11. [Changelog / Revision History](#11-changelog--revision-history)
12. [Author & Affiliation](#12-author--affiliation)

---

## 1. Executive Summary & Engineering Rationale

Post-harvest fungal spoilage and aflatoxin contamination in stored legumes and oilseeds (such as groundnut and green gram) are driven by coupled **intergranular relative humidity (water activity)**, **temperature**, and **microbial respiration volatiles**. Waiting for visible mould means the batch is already lost.

Conventional approaches fall short in two ways:
- **Passive IoT loggers** display raw sensor numbers without translating headspace conditions into kernel moisture content, remaining shelf life, or automated corrective actuation.
- **Standalone numerical simulations** assume idealized boundary conditions and miss real hardware transients, ambient humidity spikes, and headspace gas drift.

This project bridges physical sensing and virtual modeling inside a closed-loop cyber-physical architecture:

| Capability | Passive Sensor Dashboard | Pure Numerical Simulation | Grain Spoilage Digital Twin Hub |
| :--- | :--- | :--- | :--- |
| **Live Hardware Grounding** | Displays raw Temp/RH only | None (idealized inputs) | Ingests 1 Hz ESP32 DHT22 + MQ135 telemetry over LAN Wi-Fi |
| **Biophysical Translation** | None | Static offline estimates | Real-time ASABE D245.6 Equilibrium Moisture Content (EMC) & RSSL forecasting |
| **3D Spatial Visualization** | 2D charts only | Offline CFD post-processing | Live Ansys Turbo 3D contour mapping on custom `.stl`/`.obj` CAD geometry |
| **Spoilage Detection** | Fixed single-variable thresholds | Not applicable | Two-stage pipeline: Savitzky-Golay derivative rules + Random Forest ML |
| **Corrective Control** | Manual inspection only | None | Bidirectional closed-loop relay actuation (`fan_on`) + remote buzzer mute |

---

## 2. System Architecture & Data Flow

![System Architecture & Data Flow Block Diagram](Block_Diagram.jpg)

---

## 3. Hardware Schematic, BOM & Pinout

### 3D CAD Model

![Full_Assembled_Model_Rendering](Full_Assembled_Model_Rendering.jpg)

### System Wiring Schematic

![Main System Schematic](Main_Schematics.jpg)

### Bill of Materials (BOM)

| Component | Specification | Qty | Role |
| :--- | :--- | :---: | :--- |
| **Microcontroller** | ESP32 DEVKIT V1 (DOIT 30-Pin, CP2102) | 1 | Edge sensing, Wi-Fi HTTP client, FreeRTOS alert control |
| **Temp & Humidity Sensor** | DHT22 (AM2302) | 1 | Headspace temperature (°C) and relative humidity (%) |
| **Volatile Gas Sensor** | MQ135 Air Quality / Gas Module | 1 | Detects respiration/spoilage volatile off-gassing ($\Delta V$) |
| **Relay Module** | 5V 1-Channel Active-LOW Relay | 1 | Switches aeration fan based on closed-loop commands |
| **NPN Transistor** | BC547 or 2N2222 | 1 | Low-side 3.3V-to-5V relay driver stage |
| **Aeration Fan** | 5V DC Axial Fan (40 mm / 50 mm) | 1 | Active headspace drying & thermal relief |
| **Status Indicators** | Green, Blue, Red 5 mm LEDs | 3 | Live risk class (`Safe`/`At risk`/`Spoiling`) + fault chaser |
| **Audio Alarm** | 3.3V Active Buzzer | 1 | Spoilage alarm (500 ms) and fault chirp (40 ms) |
| **Resistors** | 10 kΩ (×2), 15 kΩ (×1), 1 kΩ (×1), 220 Ω (×3) | 7 | DHT22 pull-up, MQ135 divider, NPN base, LED limiting |
| **Decoupling Capacitors** | 100 µF Electrolytic + 0.1 µF Ceramic | 2 | Stabilizes 5V rail against MQ135 heater / Wi-Fi TX dips |

### Pinout & Wiring Map (ESP32 DEVKIT V1 30-Pin)

| Source / Component | ESP32 Pin | Circuit / Interface Specification | Purpose |
| :--- | :--- | :--- | :--- |
| **DHT22 DATA** | `D4` (GPIO 4) | 10 kΩ pull-up resistor to `3.3V` | Digital temperature & humidity (polled $\ge 2000\text{ ms}$) |
| **MQ135 AO** | `D34` (GPIO 34 / ADC1_CH6) | **10 kΩ series + 15 kΩ to GND** voltage divider | Input-only ADC1 channel (safe while Wi-Fi is active) |
| **5V Relay `IN`** | `D23` (GPIO 23) | `D23` → 1 kΩ → NPN Base; Collector → Relay `IN`; Emitter → `GND` | Boot-safe closed-loop aeration fan actuation |
| **Green LED** | `D25` (GPIO 25) | 220 Ω series resistor to LED anode | `Safe` indicator / Fault Chaser Step 1 |
| **Blue LED** | `D26` (GPIO 26) | 220 Ω series resistor to LED anode | `At risk` indicator / Fault Chaser Step 2 |
| **Red LED** | `D27` (GPIO 27) | 220 Ω series resistor to LED anode | `Spoiling` indicator / Fault Chaser Step 3 |
| **Active Buzzer** | `D33` (GPIO 33) | Direct 3.3V active drive (`BUZZER_ACTIVE_LOW = false`) | Spoilage alarm & diagnostic fault chirps |
| **Power & Ground** | `VIN` / `GND` | Common ground across ESP32, MQ135, NPN emitter, and 5V relay | Prevents floating logic references and brownouts |

### Electrical Safety & Design Protections

- **3.3V ADC Voltage Scaling:** ESP32 GPIOs are strictly **3.3V logic** and not 5V-tolerant. The MQ135 analog output (0–5V) passes through a $10\text{ k}\Omega / 15\text{ k}\Omega$ divider: $V_{\text{ADC}} = V_{\text{MQ135}} \times \frac{15}{10 + 15} = 0.6 \cdot V_{\text{MQ135}} \le 3.0\text{ V}$. The firmware reverses this ratio ($V_{\text{MQ135}} = V_{\text{ADC}} \times \frac{25}{15}$) after reading factory-calibrated millivolts via `analogReadMilliVolts()`.
- **ADC1 Selection:** `GPIO 34` belongs to **ADC1**, avoiding ADC2 hardware conflicts that occur when the ESP32 Wi-Fi radio is active.
- **Boot-Safe Relay Latching:** `digitalWrite(PIN_RELAY_FAN, LOW)` is executed *before* `pinMode(PIN_RELAY_FAN, OUTPUT)` so the NPN transistor stays OFF during power-on reset, eliminating startup relay chatter.

---

## 4. Biophysical Digital Twin & ML Formulation

### A. Kernel Equilibrium Moisture Content (ASABE D245.6 Modified Henderson Isotherm)
Headspace relative humidity ($\text{RH} \in [0.01, 0.995]$) and temperature ($T$ in °C) are converted into dry-basis ($M_{\text{db}}$) and wet-basis ($M_{\text{wb}}$, % wb) kernel moisture content:

$$M_{\text{db}} = \left(\frac{-\ln(1 - \text{RH})}{A\,(T + C)}\right)^{1/B}, \qquad M_{\text{wb}} = \frac{100\,M_{\text{db}}}{100 + M_{\text{db}}}$$

| Crop | $A$ | $B$ | $C$ | FAO Safe Storage Limit (% wb) |
| :--- | :---: | :---: | :---: | :---: |
| **Groundnut** | $6.5041 \times 10^{-4}$ | $1.4984$ | $50.561$ | $\le 7.0\%$ |
| **Green Gram** | $2.0899 \times 10^{-5}$ | $1.8812$ | $254.23$ | $\le 15.0\%$ |

### B. Remaining Safe Storage Life (RSSL)
Using water activity $a_w = \text{RH}/100$:
- For $a_w < 0.65$: baseline safe storage life is $D_{\text{base}} = 180\text{ days}$.
- For $a_w \ge 0.65$: fungal growth accelerates exponentially with moisture and temperature above $20^\circ\text{C}$:
  $$D_{\text{base}} = \frac{120}{\exp\!\bigl(18(a_w - 0.65) + 0.08\max(0,\,T - 20)\bigr)}$$
- Cumulative high-humidity exposure and positive volatile odour rise rate reduce the forecast:
  $$\text{RSSL} = \max\!\left(0,\; D_{\text{base}} - \frac{\text{hrs}_{\ge 65\%\text{RH}}}{24} - 200\max\!\left(0,\,\frac{dV_{\text{MQ}}}{dt}\right)\right)$$

### C. Live 3D CAD Engine & Ansys Turbo Contour Mapping
- **Pure-NumPy CAD Loader:** Parses Binary/ASCII `.stl` and Wavefront `.obj` files with zero external 3D dependencies. STL triangle soups are vertex-welded (`np.unique`) and capped at **8,000 triangles** to keep WebView2 WebSocket payloads lightweight and smooth.
- **Persistent 3-Axis Orientation:** Applies vectorized XYZ Euler rotations ($R = R_z R_y R_x$) to both custom CAD meshes and the default cylindrical container, saving angles (`rot_x_deg`, `rot_y_deg`, `rot_z_deg`) to `cad_config.json`.
- **Ansys/Fluent-Style `Turbo` Field:** Projects live sensor states onto every mesh vertex using a radial core hotspot and vertical buoyancy profile, with active top-down cooling and 3D airflow vector cones when the fan relay is active. Supports four persistent modes:
  1. **Ansys Turbo — Humidity Contour** (`45–85% RH`, or `55–75% RH` in High-Sensitivity Bench Scale)
  2. **Ansys Turbo — Thermal Contour** (`18–42 °C`, or `22–34 °C` in Bench Scale)
  3. **Ansys Turbo — MQ135 Odour Plume** (`0.0–0.6 V`, or `-0.05–0.25 V` in Bench Scale)
  4. **Solid Spoilage Status Color** (Green / Amber / Red)

### D. Two-Stage Spoilage Detection Pipeline
1. **Stage 1 — Transparent Rule Engine (Edge + Hub):**
   - Applies a **15 mV noise deadband** on the ESP32 and a **Savitzky-Golay filter** (window $\le 7$, polynomial order 2) on the desktop hub to compute smooth volatile shift (`mq_smooth_V`) and daily rise rate (`mq_rate_V_day`).
   - Compares each container against the crop's dry-control baseline (`0.002 V/day` fallback):
     - **`Safe`**: $\text{RH} < 65\%$ and odour rate $\le$ dry control.
     - **`At risk`**: $\text{RH} \ge 65\%$ or odour rate $>$ dry control.
     - **`Spoiling`**: $\text{RH} \ge 65\%$ and odour rate $\ge 2\times$ dry control sustained for **3 consecutive samples**.
2. **Stage 2 — Random Forest Classifier (`scikit-learn`):**
   - **Parameters:** `n_estimators=150`, `max_depth=8`, `class_weight="balanced"`, `random_state=42`.
   - **Input Features (6):** `rh_pct`, `temp_C`, `hrs_above_65rh`, `mq_smooth_V`, `mq_rate_V_day`, `crop_encoded`.
   - **Live Mode:** Runs real-time probability inference using a reference forest trained on the 18-container 90-day baseline trial.
   - **Trial Evaluation Mode:** Runs **18-fold Leave-One-Container-Out Cross-Validation (LOCO-CV)** off the main UI loop (`run.io_bound`), caches confusion matrices and feature importances, and benchmarks *Spoiling Caught (%)* and *False Alarm Rate (%)* against Stage 1 rules.

---

## 5. Bidirectional Telemetry API & Database Schema

### Endpoint: `POST http://<HUB_LAN_IP>:5000/telemetry`

**ESP32 Uplink JSON Payload (every 1000 ms):**
```json
{
  "timestamp_ms": 142500,
  "container_id": "GN_HIGH_01",
  "crop": "groundnut",
  "moisture_level": "high",
  "temp_C": 29.40,
  "rh_pct": 68.20,
  "hrs_above_65rh": 0.417,
  "mq135_V": 1.385,
  "mq135_delta_V": 0.142,
  "stage1_class": "At risk",
  "buzzer_muted": false,
  "fan_on": true
}
```

**Desktop Hub Downlink Response (`HTTP 200 OK`):**
```json
{
  "status": "ok",
  "buzzer_muted": false,
  "fan_on": true
}
```

### SQLite Storage (`grain_spoilage.db`)
SQLite runs in **Write-Ahead Logging (`PRAGMA journal_mode=WAL`)** mode with a 10 s busy timeout and off-loop thread execution (`run.io_bound`) so concurrent 1 Hz writes never lock UI reads. The UI polls `SELECT COALESCE(MAX(id), 0) FROM telemetry` every 2 seconds and only reloads the newest 500 rows when new packets arrive.

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `INTEGER PRIMARY KEY` | Auto-incrementing packet index (used for O(1) change detection) |
| `iso_time` | `TEXT` | Local ISO-8601 server timestamp |
| `timestamp_ms` | `INTEGER` | ESP32 `millis()` uptime |
| `container_id` | `TEXT` | Unique node identifier (e.g., `GN_HIGH_01`) |
| `crop` | `TEXT` | `groundnut` or `green_gram` |
| `moisture_level` | `TEXT` | `dry_control`, `intermediate`, or `high` |
| `temp_C` / `rh_pct` | `REAL` | DHT22 headspace temperature and relative humidity |
| `hrs_above_65rh` | `REAL` | Cumulative exposure time at $\text{RH} \ge 65\%$ |
| `mq135_V` / `mq135_delta_V` | `REAL` | Divider-corrected MQ135 voltage and shift from startup baseline |

---

## 6. ESP32 Edge Firmware Architecture

The firmware inside `Arduino_Code/` separates network I/O from real-time visual/audio alerting using ESP32 FreeRTOS:

- **Main `loop()` (Telemetry & Sensing):**
  - Enforces a `2000 ms` minimum read interval on the DHT22 while transmitting cached readings at `1000 ms`.
  - Averages 16 calibrated ADC samples on `GPIO 34` and suppresses `< 15 mV` ADC jitter.
  - Uses bounded HTTP timeouts (`400 ms` TCP connect, `800 ms` response) and tracks true integration time (`lastCalcMs`) independently of post-retry pacing (`lastPostDoneMs`).
- **Core 1 `alertTask` (FreeRTOS, Priority 2, 10 ms Tick):**
  - Reads `volatile` status flags (`currentRisk`, `buzzerMuted`, `faultPostFailed`, `faultSensor`) and controls all three LEDs and the active buzzer without ever stalling during Wi-Fi drops or offline server timeouts.

### On-Device Diagnostic Patterns

| LED Indicator | Buzzer Pattern | System State |
| :--- | :--- | :--- |
| **Solid Green (`D25`)** | Silent | `Safe` — normal storage conditions |
| **Solid Blue (`D26`)** | Silent | `At risk` — $\text{RH} \ge 65\%$ or volatile rise rate above dry control |
| **Solid Red (`D27`)** | **500 ms ON / 1500 ms OFF** | `Spoiling` — sustained high RH and $\ge 2\times$ dry-control gas rate |
| **Rapid Green → Blue → Red (100 ms/step)** | **40 ms Chirp / 1960 ms OFF** | **Fault Mode** — Wi-Fi disconnected, HTTP `POST` failed, or DHT22 `NaN` error |

---

## 7. Desktop Digital Twin Hub Interface

Built with **NiceGUI (native WebView2 window)** using static widget mounts and in-place Plotly updates (`update_figure` + `uirevision`) to prevent WebGL context leaks, slider drops, and camera resets:

- **Left Control Sidebar:** Switch between **Live ESP32 Wi-Fi DB** and **Simulated 18-Container Trial**, toggle **Auto Aeration Fan ($\text{RH} \ge 65\%$)** or **Override Relay (Forced ON/OFF)**, **Mute All Buzzers**, tune dry-control calibration rate, toggle 2 s auto-refresh, and **Export Processed CSV**.
- **Tab 1 — Status Board:** Fleet KPI strip (Active, Safe, At Risk, Spoiling), crop filter, per-container risk cards with live EMC/RSSL metrics, and per-container buzzer mute toggles.
- **Tab 2 — Container Telemetry:** Live RH, Temperature, and MQ135 $\Delta V$ dial gauges, summary metrics strip, and dual-panel synchronized time-series charts with 65% RH and $2\times$ dry-control reference thresholds.
- **Tab 3 — Digital Twin & What-If Simulator:**
  - Interactive 3D WebGL viewport with live Ansys Turbo contour mapping, High-Sensitivity Bench Scale toggle, and sensor/airflow overlays.
  - Persistent `.stl`/`.obj` uploader (saved to `cad_assets/`) and always-visible **X / Y / Z orientation controls** (`-180°` to `+180°` sliders + `+90°` snap buttons), automatically persisted to `cad_config.json`.
  - Interactive **What-If Simulator** sliders for Ambient Temp Shift, Headspace RH Shift, and simulated aeration drying (`-8% RH`).
- **Tab 4 — Stage 1 vs. Stage 2 ML:** Live Random Forest class confidence bars and feature importance (in Live mode), or cached 18-fold LOCO-CV confusion matrices comparing Stage 1 rules against Stage 2 ML (in Simulated Trial mode).

**Example Persisted `cad_config.json` (auto-generated next to `Main_Code.py`):**
```json
{
  "file_name": "custom_cad_model.stl",
  "original_name": "grain_silo_v2.stl",
  "rot_x_deg": 90.0,
  "rot_y_deg": 0.0,
  "rot_z_deg": 0.0,
  "color_mode": "turbo_rh",
  "bench_scale": false
}
```

---

## 8. Repository Structure

```text
Grain-Spoilage-Digital-Twin/
├── Arduino_Code/           # ESP32 DEVKIT V1 FreeRTOS firmware (.ino)
├── Python_Old_Version/     # Old Version of Python Code (.py)
├── CAD Model/              # Custom container 3D CAD exports (.stl / .obj)
├── Schematics/             # Detailed subsystem wiring diagrams & references
├── Main_Code.py            # Standalone Windows Digital Twin Desktop Hub
├── Block_Diagram.jpg       # System Architecture & Data Flow Block Diagram
├── Main_Schematics.jpg     # Top-level hardware wiring diagram
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes local SQLite DBs, venvs, secrets & archives
└── README.md               # Project documentation
```

---

## 9. Installation, Flashing & Setup

### Prerequisites
- **Desktop:** Windows 10/11 (Edge WebView2 Runtime pre-installed) with **Python 3.10+**
- **Edge Firmware:** **Arduino IDE 2.x**, **ESP32 Board Package** (Espressif Systems), and **DHT sensor library** (by Adafruit)

### Step 1: Launch the Desktop Digital Twin Hub
```powershell
# Clone the repository
git clone [https://github.com/MechEngineerDhruv/Grain-Spoilage-Digital-Twin.git](https://github.com/MechEngineerDhruv/Grain-Spoilage-Digital-Twin.git)
cd Grain-Spoilage-Digital-Twin

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install required packages
pip install -r requirements.txt

# Launch the native desktop hub
python Main_Code.py
```
Copy the LAN endpoint URL shown in the top-right header (e.g., `http://192.168.1.100:5000/telemetry`).

### Step 2: Configure & Flash the ESP32 Firmware
1. Open the `.ino` file inside `Arduino_Code/` in **Arduino IDE**.
2. Edit the Wi-Fi and server settings at the top of the sketch:
   ```cpp
   const char* WIFI_SSID  = "YOUR_WIFI_NAME";
   const char* WIFI_PASS  = "YOUR_WIFI_PASSWORD";
   const char* SERVER_URL = "[http://192.168.1.100:5000/telemetry](http://192.168.1.100:5000/telemetry)";
   ```
3. Select **Board:** `DOIT ESP32 DEVKIT V1` and set **Tools → Upload Speed → `115200`**.
4. *(Tip for breadboard rigs)* If the MQ135 heater and 5V relay are powered from `VIN`, temporarily unplug the `VIN` jumper during flashing to prevent USB brownout errors, then reconnect it after upload completes.

### Step 3: Load & Orient Your Custom CAD Model
1. In Fusion 360 (or any CAD tool), export your cylindrical grain container assembly as **Binary `.STL` (Medium refinement)** or **`.OBJ`**.
2. Open the **Digital Twin & What-If** tab and drop the file into the CAD uploader.
3. Use the **X / Y / Z sliders** or **`+90°`** buttons to align the model upright—both the mesh and angles reload automatically on future runs.

---

## 10. Troubleshooting & Diagnostics

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `Serial data stream stopped` during ESP32 upload | Upload baud rate too high or MQ135/relay pulling USB voltage down | Set **Upload Speed** to `115200`, temporarily unplug the `VIN` 5V rail while flashing, or use a shorter data-rated USB cable |
| LEDs stuck cycling Green → Blue → Red with `POST Failed (-1)` | Desktop hub closed, wrong `SERVER_URL` IP, or Windows Firewall blocking port `5000` | Verify `Main_Code.py` is running, match the IP in the hub header, and allow inbound TCP port `5000` on Private networks in Windows Firewall |
| `DHT22_READ_FAILED` in Serial Monitor | Missing pull-up resistor, loose `D4` jumper, or polling faster than 2 s | Confirm 10 kΩ pull-up between `D4` and `3.3V` and keep `DHT_READ_MS >= 2000UL` |
| Relay clicks ON briefly during ESP32 boot | `pinMode(OUTPUT)` called before `digitalWrite(LOW)` | Ensure firmware latches `PIN_RELAY_FAN` `LOW` prior to enabling `OUTPUT` (included in v3.0+) |
| Live 3D colors barely shift during indoor bench tests | Fixed `45–85% RH` colorbar hides ±0.5% indoor room variation | Enable **High-Sensitivity Scale** in Tab 3 and breathe gently near the DHT22 to test live contour transitions |

---

## 11. Changelog / Revision History

### Desktop Digital Twin Hub (`Main_Code.py`)
- **v1.0:** Initial Streamlit prototype with simulated 18-container dataset.
- **v4.0:** Migrated to native Windows NiceGUI (WebView2) hub with embedded FastAPI `/telemetry` server and SQLite WAL storage.
- **v5.0:** Added ASABE D245.6 Modified Henderson EMC physics, RSSL forecasting, 3D container twin, What-If simulator, and automatic fan relay control.
- **v6.0:** Added one-click manual Relay Override (`AUTO` vs. `FORCED ON/OFF`).
- **v7.0:** Added 500-row rolling SQLite queries and static tab navigation to eliminate tab-bar flicker.
- **v8.0 / v8.1:** Added persistent `.stl`/`.obj` CAD loader, 3-axis orientation persistence (`cad_config.json`), and Ansys/Fluent-style `Turbo` 3D contour mapping.
- **v11.0:** Stability overhaul—static widgets with in-place Plotly updates (zero WebGL leaks, preserved 3D camera orbit), STL vertex welding (8k-triangle cap), non-blocking `run.io_bound` SQLite/CAD/ML execution, cached LOCO-CV, SQLite `MAX(id)` change detection, live MQ135 contour mode, and High-Sensitivity Bench Scale.

### ESP32 Edge Firmware (`Arduino_Code/`)
- **v1.0 – v2.0:** 10 s DHT22 + MQ135 HTTP logger with bidirectional JSON buzzer mute and fan relay control.
- **v3.0:** Boot-safe NPN low-side relay driver on `D23`.
- **v4.0 – v5.0:** 1 Hz telemetry sync with 2 s DHT22 caching, 15 mV MQ135 ADC noise deadband, Green → Blue → Red fault LED chaser, and 40 ms buzzer chirps.
- **v6.0:** Moved LED chaser and buzzer timing to a dedicated Core 1 FreeRTOS `alertTask` with a `400 ms` TCP connect timeout and decoupled sensor integration timing.

---

## 12. Author & Affiliation

**Dhruv UP**  
Department of Mechanical Engineering  
Atria Institute of Technology, Bengaluru, Karnataka, India  
GitHub: [@MechEngineerDhruv](https://github.com/MechEngineerDhruv)