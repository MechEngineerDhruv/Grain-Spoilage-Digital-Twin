/*
================================================================================
PROJECT : Grain Spoilage Cyber-Physical Digital Twin Hub (ESP32 Edge Node)
AUTHOR  : Dhruv UP — Dept. of Mechanical Engineering, Atria Institute of Technology
MODULE  : Firmware_Wifi_Node.ino (ESP32 Wi-Fi Telemetry & Closed-Loop Actuator Node)
STACK   : C++ (Arduino Framework for ESP32) | FreeRTOS | WiFi + HTTPClient |
          DHT Sensor Library | 12-bit Calibrated ADC (`analogReadMilliVolts`)
================================================================================

ARCHITECTURAL OVERVIEW (FOR EVALUATORS)
---------------------------------------
This firmware runs on an ESP32 DEVKIT V1 (30-pin) mounted on a grain storage
container (groundnut / green gram). It forms the physical edge layer of the
cyber-physical Digital Twin across four deterministic subsystems:

  1. Sensor Acquisition & Signal Conditioning:
     - DHT22 (GPIO 4, 10 kOhm pull-up to 3.3V): Polled at most every 2000 ms
       (hardware minimum) and cached to prevent NaN reads during 1 Hz sync.
     - MQ135 Headspace Gas Sensor (GPIO 34 / ADC1_CH6, input-only): Scaled from
       5V down to <= 3.0V via a 10 kOhm / 15 kOhm resistor voltage divider to
       protect the 3.3V ESP32 ADC. Averaged over 16 samples with a 15 mV noise
       deadband so 1-second quantization jitter does not inflate V/day rates.

  2. Stage 1 On-Device Spoilage Classifier (Edge Rules):
     - Tracks cumulative exposure above 65% RH (`hrs_above_65rh`), volatile gas
       baseline shift (`mq135_delta_V`), and daily rise rate (`mq_rate_V_day`).
     - Classifies state as Safe, At risk (RH >= 65% or odour rate > dry control),
       or Spoiling (3 consecutive samples with RH >= 65% and >= 2x control rate).

  3. Bidirectional HTTP Telemetry & Closed-Loop Actuation:
     - Streams structured JSON telemetry every 1000 ms to the local Windows
       NiceGUI/FastAPI hub (`POST /telemetry`) with bounded timeouts
       (`400 ms` connect, `800 ms` response).
     - Parses `fan_on` and `buzzer_muted` commands returned in the HTTP 200 OK
       response to drive a 5V Active-LOW aeration fan relay via a low-side NPN
       transistor on GPIO 23 (initialized LOW before OUTPUT to prevent boot
       chatter).

  4. Non-Blocking FreeRTOS Alert & Standalone Fallback Task (Core 1):
     - Starts before `WiFi.begin()` so LEDs cycle smoothly (100 ms/step, buzzer
       silent) for up to 3 minutes while associating with Wi-Fi.
     - Switches immediately to live Safe / At Risk / Spoiling alert LEDs as soon
       as Wi-Fi connects, or after the 3-minute timeout in standalone mode—even
       when the Python desktop hub is closed. Only sustained DHT22 sensor errors
       trigger the runtime fault chaser and 40 ms buzzer chirp.

HARDWARE & ELECTRICAL SAFETY NOTES
----------------------------------
  * 3.3V Logic Limit : ESP32 GPIOs are NOT 5V-tolerant. MQ135 AO MUST pass
                       through the 10 kOhm (series) / 15 kOhm (to GND) divider
                       before GPIO 34 (V_adc = V_mq * 15/25 <= 3.0V).
  * Strapping Pins   : Avoids GPIO 0, 2, 12, 15 for actuators/LEDs; GPIO 34 is
                       strictly input-only ADC1 (safe while Wi-Fi is active;
                       ADC2 pins are avoided because Wi-Fi locks ADC2).
  * Relay Isolation  : GPIO 23 -> 1 kOhm resistor -> NPN Base (BC547 / 2N2222);
                       Collector -> Active-LOW 5V Relay IN; Emitter -> GND.
  * Power & Ground   : Tie ESP32 GND, 5V relay GND, NPN Emitter, and MQ135 GND
                       to a common ground rail. Place a 100 uF bulk capacitor +
                       0.1 uF ceramic decoupling capacitor across the 5V rail
                       near the MQ135/relay to prevent brownouts during Wi-Fi TX.

CHANGELOG / REVISION HISTORY
----------------------------
  v1.0 - Basic 10 s DHT22 + MQ135 HTTP POST logger with status LEDs & buzzer.
  v2.0 - Added bidirectional JSON parsing for dashboard buzzer mute & fan relay.
  v3.0 - Converted GPIO 23 relay output to standard HIGH/LOW NPN transistor
         drive with boot-safe LOW pre-latch to stop startup clicking.
  v4.0 - Upgraded telemetry rate to 1 s with 2 s DHT22 caching and tightened
         800 ms HTTP response timeout.
  v5.0 - Added 15 mV MQ135 ADC deadband (fixes Green/Blue LED flicker at 1 Hz),
         Green -> Blue -> Red fault LED chaser, and 40 ms fault buzzer chirps.
  v6.0 - Moved LED chaser and buzzer alerts into a dedicated FreeRTOS task
         (`alertTask`) with 400 ms TCP connect timeout and decoupled sensor
         integration timing (`lastCalcMs` vs. `lastPostDoneMs`) so network
         outages never slow down fault LED cycling or stretch buzzer chirps.
  v6.1 (2027-01-01) - Started `alertTask` before `WiFi.begin()` with silent
         startup LED cycling and immediate return to alert LEDs on connect.
  v6.2 (2027-01-01) - Made startup Wi-Fi wait non-blocking with a 3-minute
         (`180000 ms`) LED-cycling window; switched to standalone live alert
         LEDs after 3-minute timeout and when the Python desktop hub is closed;
         added 3-sample consecutive DHT22 failure debounce for `faultSensor`.
================================================================================
*/

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>

// ==============================================================================
// 0. WI-FI, SERVER & NODE CONFIGURATION (UPDATE BEFORE FLASHING)
// ==============================================================================
const char* WIFI_SSID  = "WIFI_SSID"; // Change to your WiFi SSID
const char* WIFI_PASS  = "WIFI_PASSWORD"; // Change to your WiFi Password
const char* SERVER_URL = "http://192.168.0.112:5000/telemetry";  // Match IP shown in NiceGUI header

const char* CONTAINER_ID   = "GN_HIGH_01";
const char* CROP_TYPE      = "groundnut";   // "groundnut" or "green_gram"
const char* MOISTURE_LEVEL = "high";        // "dry_control", "intermediate", "high"

// ==============================================================================
// 1. HARDWARE PINOUT (ESP32 DEVKIT V1 DOIT 30-PIN)
// ==============================================================================
constexpr uint8_t PIN_DHT22     = 4;   // D4  -> DHT22 DATA with 10 kOhm pull-up to 3.3V
constexpr uint8_t PIN_MQ135_ADC = 34;  // D34 -> Input-only ADC1_CH6 via 10k/15k divider (<=3.0V)
constexpr uint8_t PIN_LED_SAFE  = 25;  // D25 -> 220 Ohm -> Green LED (Safe)
constexpr uint8_t PIN_LED_RISK  = 26;  // D26 -> 220 Ohm -> Blue/Yellow LED (At Risk)
constexpr uint8_t PIN_LED_SPOIL = 27;  // D27 -> 220 Ohm -> Red LED (Spoiling)
constexpr uint8_t PIN_BUZZER    = 33;  // D33 -> Active 3.3V Buzzer
constexpr uint8_t PIN_RELAY_FAN = 23;  // D23 -> 1 kOhm -> NPN Base -> Active-LOW 5V Relay IN

constexpr bool BUZZER_ACTIVE_LOW = false;

// ==============================================================================
// 2. TIMING & STAGE 1 SPOILAGE THRESHOLDS
// ==============================================================================
constexpr uint32_t SAMPLE_MS               = 1000UL;   // Telemetry sync interval (1000 ms = 1 Hz)
constexpr uint32_t DHT_READ_MS             = 2000UL;   // DHT22 hardware minimum read interval (>= 2000 ms)
constexpr uint32_t WIFI_STARTUP_TIMEOUT_MS = 180000UL; // 3-minute startup Wi-Fi connect window (ms)
constexpr uint32_t WIFI_LED_MS             = 100UL;    // LED cycle step period while connecting to Wi-Fi (ms)
constexpr uint32_t FAULT_LED_MS            = 100UL;    // LED cycle step period on DHT22 sensor fault (ms)
constexpr uint32_t WIFI_RETRY_MS           = 15000UL;  // Non-blocking Wi-Fi reconnect retry interval (ms)
constexpr int32_t  HTTP_CONNECT_MS         = 400;      // Fast TCP connect timeout (prevents loop stalls)
constexpr uint16_t HTTP_RESPONSE_MS        = 800;      // HTTP response read timeout

constexpr float    RH_RISK_THRESH_PCT = 65.0f;  // FAO/ASABE mould onset humidity threshold (%)
constexpr float    CTRL_MQ_RATE_V_DAY = 0.002f; // Dry-control reference volatile rise rate (V/day)
constexpr float    MQ_DEADBAND_V      = 0.015f; // 15 mV deadband suppresses 1 Hz ADC noise
constexpr uint8_t  SUSTAINED_REQ      = 3;      // Consecutive samples required to latch Spoiling
constexpr uint8_t  DHT_FAIL_LIMIT     = 3;      // Consecutive NaN reads before latching sensor fault

// ==============================================================================
// 3. GLOBAL RUNTIME & SHARED FREERTOS STATE
// ==============================================================================
DHT dht(PIN_DHT22, DHT22);
enum RiskClass { SAFE = 0, AT_RISK = 1, SPOILING = 2 };

// Shared state read by Core 1 FreeRTOS `alertTask` and written by `setup()` / `loop()`
volatile RiskClass currentRisk     = SAFE;
volatile bool      buzzerMuted     = false;
volatile bool      wifiConnecting  = true;   // True during initial <= 3-min Wi-Fi connect window
volatile bool      faultPostFailed = false;  // Logged to Serial; does NOT override alert LEDs
volatile bool      faultSensor     = false;  // True after DHT_FAIL_LIMIT consecutive NaN reads

// Telemetry loop state (owned exclusively by `loop()`)
uint32_t wifiStartMs         = 0;     // Timestamp when startup Wi-Fi connection began
uint32_t lastPostDoneMs      = 0;     // Paces 1 s interval after each completed/failed cycle
uint32_t lastCalcMs          = 0;     // Tracks true elapsed time for dt_hours / dt_days integration
uint32_t lastWifiCheckMs     = 0;
uint32_t lastDhtReadMs       = 0;
bool     wasWifiConnected    = false; // Detects disconnected -> connected transitions
bool     firstSamplePending  = true;  // Forces immediate sensor check at boot and on connect

float    cachedTemp_C        = 25.0f;
float    cachedRh_pct        = 50.0f;
bool     dhtHasValidRead     = false;
uint8_t  dhtFailCount        = 0;

float    mq135Baseline_V     = 0.0f;
float    prevMqDelta_V       = 0.0f;
float    hoursAbove65RH      = 0.0f;
uint8_t  sustainedSpoilCount = 0;
bool     fanActive           = false;

// ==============================================================================
// 4. ACTUATOR DRIVERS & NON-BLOCKING FREERTOS ALERT TASK
// ==============================================================================

/**
 * Drive the active buzzer pin, honoring `BUZZER_ACTIVE_LOW` polarity.
 * @param on True to energize buzzer, false to silence.
 */
void writeBuzzer(bool on) {
  digitalWrite(PIN_BUZZER, (BUZZER_ACTIVE_LOW ? !on : on) ? HIGH : LOW);
}

/**
 * Control the 5V aeration fan via low-side NPN switch (HIGH saturates NPN ->
 * pulls Active-LOW relay IN pin to GND).
 * @param on True to turn fan ON, false to turn fan OFF.
 */
void writeFanRelay(bool on) {
  fanActive = on;
  digitalWrite(PIN_RELAY_FAN, on ? HIGH : LOW);
}

/**
 * Illuminate the single LED corresponding to the current Stage 1 RiskClass.
 * @param state SAFE (Green), AT_RISK (Blue/Yellow), or SPOILING (Red).
 */
void setStatusLEDs(RiskClass state) {
  digitalWrite(PIN_LED_SAFE,  state == SAFE     ? HIGH : LOW);
  digitalWrite(PIN_LED_RISK,  state == AT_RISK  ? HIGH : LOW);
  digitalWrite(PIN_LED_SPOIL, state == SPOILING ? HIGH : LOW);
}

/**
 * Dedicated FreeRTOS Task (10 ms tick, Core 1, priority 2).
 * - Cycles LEDs silently during the first 3 minutes while connecting to Wi-Fi.
 * - Immediately displays steady Green / Blue-Yellow / Red alert LEDs once Wi-Fi
 *   connects OR after the 3-minute timeout, even if the desktop hub is closed.
 * - Cycles LEDs with a 40 ms chirp only on a sustained DHT22 sensor fault.
 */
void alertTask(void* pvParameters) {
  (void)pvParameters;
  uint32_t lastLedMs  = 0;
  uint32_t lastBeepMs = 0;
  uint8_t  ledStep    = 0;
  bool     beepState  = false;
  bool     wasCycling = false;

  for (;;) {
    uint32_t  nowMs            = millis();
    RiskClass risk             = currentRisk;
    bool      isMuted          = buzzerMuted;
    bool      isWifiConnecting = wifiConnecting;
    bool      hasSensorFault   = !isWifiConnecting && faultSensor;
    bool      cycleLeds        = isWifiConnecting || hasSensorFault;

    // --- LED Indicator Control ---
    if (cycleLeds) {
      uint32_t stepMs = isWifiConnecting ? WIFI_LED_MS : FAULT_LED_MS;
      if (!wasCycling || (nowMs - lastLedMs >= stepMs)) {
        lastLedMs  = nowMs;
        ledStep    = wasCycling ? ((ledStep + 1) % 3) : 0;
        wasCycling = true;
        digitalWrite(PIN_LED_SAFE,  ledStep == 0 ? HIGH : LOW);
        digitalWrite(PIN_LED_RISK,  ledStep == 1 ? HIGH : LOW);
        digitalWrite(PIN_LED_SPOIL, ledStep == 2 ? HIGH : LOW);
      }
    } else {
      // Connected, or 3-min standalone fallback: show live Safe / At Risk / Spoiling LED
      wasCycling = false;
      setStatusLEDs(risk);
    }

    // --- Buzzer Pattern Control ---
    if (isMuted || isWifiConnecting) {
      // Silent while muted or during the initial 3-minute Wi-Fi connection window
      beepState = false;
      writeBuzzer(false);
    } else if (risk == SPOILING) {
      // High-priority spoilage alarm: 500 ms ON, 1500 ms OFF (works online & standalone)
      uint32_t interval = beepState ? 500UL : 1500UL;
      if (nowMs - lastBeepMs >= interval) {
        lastBeepMs = nowMs;
        beepState  = !beepState;
        writeBuzzer(beepState);
      }
    } else if (hasSensorFault) {
      // Sensor-only diagnostic chirp: crisp 40 ms ON, 1960 ms OFF
      uint32_t interval = beepState ? 40UL : 1960UL;
      if (nowMs - lastBeepMs >= interval) {
        lastBeepMs = nowMs;
        beepState  = !beepState;
        writeBuzzer(beepState);
      }
    } else {
      beepState = false;
      writeBuzzer(false);
    }

    vTaskDelay(pdMS_TO_TICKS(10));
  }
}

// ==============================================================================
// 5. SENSOR CONDITIONING & BIDIRECTIONAL WI-FI TELEMETRY
// ==============================================================================

/**
 * Sample MQ135 analog voltage (16x averaged eFuse-calibrated mV) and invert
 * the 10 kOhm / 15 kOhm voltage divider scaling.
 * @return Reconstructed MQ135 sensor voltage in Volts (0..5V range).
 */
float readMQ135Voltage_V() {
  uint32_t sumMv = 0;
  for (int i = 0; i < 16; ++i) {
    sumMv += analogReadMilliVolts(PIN_MQ135_ADC);
  }
  float adc_V = (sumMv / 16.0f) / 1000.0f;
  return adc_V * (25.0f / 15.0f);  // Invert R2=10 kOhm / R3=15 kOhm divider
}

/**
 * POST JSON telemetry to the local NiceGUI/FastAPI hub and apply returned
 * `buzzer_muted` and `fan_on` closed-loop commands. Failures are logged to
 * Serial without interrupting live alert LEDs.
 * @param payload Serialized JSON telemetry string.
 */
void sendTelemetryWiFi(const String& payload) {
  if (WiFi.status() != WL_CONNECTED) {
    faultPostFailed = true;
    return;
  }

  HTTPClient http;
  http.begin(SERVER_URL);
  http.addHeader("Content-Type", "application/json");
  http.setConnectTimeout(HTTP_CONNECT_MS);  // Bound offline TCP connect wait
  http.setTimeout(HTTP_RESPONSE_MS);        // Bound server response wait

  int httpCode = http.POST(payload);
  if (httpCode == 200) {
    faultPostFailed = false;
    String resp = http.getString();

    // Parse closed-loop actuator commands from Python Digital Twin Hub
    if (resp.indexOf("\"buzzer_muted\":true") >= 0 || resp.indexOf("\"buzzer_muted\": true") >= 0) {
      buzzerMuted = true;
    } else if (resp.indexOf("\"buzzer_muted\":false") >= 0 || resp.indexOf("\"buzzer_muted\": false") >= 0) {
      buzzerMuted = false;
    }

    if (resp.indexOf("\"fan_on\":true") >= 0 || resp.indexOf("\"fan_on\": true") >= 0) {
      writeFanRelay(true);
    } else if (resp.indexOf("\"fan_on\":false") >= 0 || resp.indexOf("\"fan_on\": false") >= 0) {
      writeFanRelay(false);
    }

    Serial.printf("POST OK (200) | RH=%.1f%% T=%.1fC | Muted=%s | Fan=%s\n",
                  cachedRh_pct, cachedTemp_C,
                  buzzerMuted ? "YES" : "NO", fanActive ? "ON" : "OFF");
  } else {
    faultPostFailed = true;
    Serial.printf("POST Failed (%d) | Hub offline — alert LEDs active | RH=%.1f%% T=%.1fC\n",
                  httpCode, cachedRh_pct, cachedTemp_C);
  }
  http.end();
}

// ==============================================================================
// 6. INITIALIZATION & DETERMINISTIC MAIN TELEMETRY LOOP
// ==============================================================================
void setup() {
  Serial.begin(115200);
  analogReadResolution(12);

  // Configure LED and buzzer pins
  pinMode(PIN_LED_SAFE, OUTPUT);
  pinMode(PIN_LED_RISK, OUTPUT);
  pinMode(PIN_LED_SPOIL, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);

  // Latch relay pin LOW *before* enabling OUTPUT so the NPN transistor stays OFF at boot
  digitalWrite(PIN_RELAY_FAN, LOW);
  pinMode(PIN_RELAY_FAN, OUTPUT);

  setStatusLEDs(SAFE);
  writeBuzzer(false);
  writeFanRelay(false);

  // Initialize sensors and capture startup clean-air baseline for MQ135
  dht.begin();
  mq135Baseline_V = readMQ135Voltage_V();

  // Start non-blocking 3-minute Wi-Fi association while alertTask cycles LEDs
  uint32_t nowMs   = millis();
  wifiStartMs      = nowMs;
  lastWifiCheckMs  = nowMs;
  lastPostDoneMs   = nowMs;
  lastCalcMs       = nowMs;
  wifiConnecting   = true;
  wasWifiConnected = false;

  // Launch independent FreeRTOS alert task on Core 1 (priority 2)
  xTaskCreatePinnedToCore(alertTask, "AlertTask", 2048, nullptr, 2, nullptr, 1);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.println("Connecting to Wi-Fi (cycling LEDs for up to 3 min)...");
}

void loop() {
  uint32_t nowMs            = millis();
  bool     wifiNowConnected = (WiFi.status() == WL_CONNECTED);

  // --- Non-Blocking Startup 3-Minute Wi-Fi Window & Runtime Reconnect ---
  if (wifiConnecting) {
    if (wifiNowConnected) {
      // Connected before 3-min timeout: exit LED cycle immediately
      wifiConnecting     = false;
      wasWifiConnected   = true;
      faultPostFailed    = false;
      firstSamplePending = true;
      Serial.println("\nWi-Fi Connected! Switching LEDs to live alert status.");
    } else if (nowMs - wifiStartMs >= WIFI_STARTUP_TIMEOUT_MS) {
      // 3 minutes elapsed without Wi-Fi: fall back to standalone alert LEDs
      wifiConnecting     = false;
      wasWifiConnected   = false;
      faultPostFailed    = true;
      firstSamplePending = true;
      Serial.println("\nWi-Fi 3-min timeout — switching to standalone alert LED mode.");
    } else if (nowMs - lastWifiCheckMs >= WIFI_RETRY_MS) {
      // Periodically kick Wi-Fi during the 3-minute window in case AP boots late
      lastWifiCheckMs = nowMs;
      Serial.print(".");
      WiFi.reconnect();
    }
  } else {
    // Post-startup runtime: keep alert LEDs active while reconnecting quietly if needed
    if (wifiNowConnected && !wasWifiConnected) {
      faultPostFailed    = false;
      firstSamplePending = true;
      Serial.println("Wi-Fi Reconnected!");
    }
    wasWifiConnected = wifiNowConnected;

    if (!wifiNowConnected && (nowMs - lastWifiCheckMs >= WIFI_RETRY_MS)) {
      lastWifiCheckMs = nowMs;
      WiFi.reconnect();
    }
  }

  // Wait SAMPLE_MS between sensing/telemetry cycles (bypassed right after connect/timeout)
  if (!firstSamplePending && (nowMs - lastPostDoneMs < SAMPLE_MS)) {
    vTaskDelay(pdMS_TO_TICKS(10));  // Yield cleanly to FreeRTOS scheduler
    return;
  }
  firstSamplePending = false;

  // True elapsed time since last sensor integration (unaffected by HTTP latency)
  uint32_t dt_ms = nowMs - lastCalcMs;
  float dt_hours = dt_ms / 3600000.0f;
  float dt_days  = dt_hours / 24.0f;
  lastCalcMs     = nowMs;

  // 1. Poll DHT22 at most every 2000 ms (runs during startup too so risk state is ready)
  if (!dhtHasValidRead || (nowMs - lastDhtReadMs >= DHT_READ_MS)) {
    float r = dht.readHumidity();
    float t = dht.readTemperature();
    if (!isnan(r) && !isnan(t)) {
      cachedRh_pct    = r;
      cachedTemp_C    = t;
      dhtHasValidRead = true;
      dhtFailCount    = 0;
      faultSensor     = false;
      lastDhtReadMs   = nowMs;
    } else {
      if (dhtFailCount < 255) dhtFailCount++;
      if (dhtFailCount >= DHT_FAIL_LIMIT) {
        faultSensor = true;
      }
      if (!dhtHasValidRead) {
        if (faultSensor) Serial.println("{\"error\":\"DHT22_READ_FAILED\"}");
        lastPostDoneMs = millis();
        return;
      }
    }
  }

  // 2. Sample MQ135 and apply 15 mV deadband to suppress 1 Hz ADC quantization jitter
  float rh_pct     = cachedRh_pct;
  float temp_C     = cachedTemp_C;
  float mq_V       = readMQ135Voltage_V();
  float mq_delta_V = mq_V - mq135Baseline_V;

  float mqDiff = mq_delta_V - prevMqDelta_V;
  if (fabsf(mqDiff) < MQ_DEADBAND_V) {
    mqDiff = 0.0f;
  }
  // Guard against tiny dt on immediate post-connect sample inflating V/day rate
  float mq_rate_V_day = (dt_ms >= 500UL && dt_days > 0.0f) ? (mqDiff / dt_days) : 0.0f;
  prevMqDelta_V       = mq_delta_V;

  // 3. Stage 1 Edge Spoilage Rules
  if (rh_pct >= RH_RISK_THRESH_PCT) {
    hoursAbove65RH += dt_hours;
  }

  bool highHumidity = (rh_pct >= RH_RISK_THRESH_PCT);
  bool mqFaster     = (mq_rate_V_day > CTRL_MQ_RATE_V_DAY);
  bool mqDouble     = (mq_rate_V_day >= 2.0f * CTRL_MQ_RATE_V_DAY);

  if (highHumidity && mqDouble) {
    sustainedSpoilCount++;
    currentRisk = (sustainedSpoilCount >= SUSTAINED_REQ) ? SPOILING : AT_RISK;
  } else {
    sustainedSpoilCount = 0;
    currentRisk = (highHumidity || mqFaster) ? AT_RISK : SAFE;
  }

  // 4. Serialize JSON telemetry packet for Python Digital Twin Hub
  RiskClass riskSnapshot = currentRisk;
  const char* riskStr = (riskSnapshot == SAFE) ? "Safe" : (riskSnapshot == AT_RISK ? "At risk" : "Spoiling");

  char jsonBuf[384];
  snprintf(
    jsonBuf, sizeof(jsonBuf),
    "{\"timestamp_ms\":%lu,\"container_id\":\"%s\",\"crop\":\"%s\","
    "\"moisture_level\":\"%s\",\"temp_C\":%.2f,\"rh_pct\":%.2f,"
    "\"hrs_above_65rh\":%.3f,\"mq135_V\":%.3f,\"mq135_delta_V\":%.3f,"
    "\"stage1_class\":\"%s\",\"buzzer_muted\":%s,\"fan_on\":%s}",
    (unsigned long)nowMs, CONTAINER_ID, CROP_TYPE, MOISTURE_LEVEL,
    temp_C, rh_pct, hoursAbove65RH, mq_V, mq_delta_V, riskStr,
    buzzerMuted ? "true" : "false", fanActive ? "true" : "false"
  );

  // 5. Transmit telemetry once startup wait completes (skip quietly while offline)
  if (!wifiConnecting) {
    if (wifiNowConnected) {
      sendTelemetryWiFi(String(jsonBuf));
    } else {
      Serial.printf("Standalone Mode | RH=%.1f%% T=%.1fC | Risk=%s | Fan=%s\n",
                    rh_pct, temp_C, riskStr, fanActive ? "ON" : "OFF");
    }
  }

  // Reset post-completion timer so the next cycle waits a full SAMPLE_MS
  lastPostDoneMs = millis();
}