/*
================================================================================
PROJECT : Grain Spoilage Cyber-Physical Digital Twin Hub (ESP32 Edge Node)
AUTHOR  : Dhruv UP — Dept. of Mechanical Engineering, Atria Institute of Technology
MODULE  : firmware_wifi_node.ino (ESP32 Wi-Fi Telemetry & Closed-Loop Actuator Node)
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

  4. Non-Blocking FreeRTOS Fault & Alert Task (Core 1):
     - Runs LED status/fault sequencing and buzzer timing in an independent
       FreeRTOS task (`alertTask`, 10 ms tick). Because it is decoupled from
       blocking Wi-Fi/HTTP calls, the Green -> Blue -> Red fault chaser stays
       locked at 100 ms/step and fault chirps stay crisp at 40 ms even during
       network outages or server restarts.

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
================================================================================
*/

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>

// ==============================================================================
// 0. WI-FI, SERVER & NODE CONFIGURATION (UPDATE BEFORE FLASHING)
// ==============================================================================
const char* WIFI_SSID  = "YOUR_WIFI_NAME";
const char* WIFI_PASS  = "YOUR_WIFI_PASSWORD";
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
constexpr uint32_t SAMPLE_MS        = 1000UL;   // Telemetry sync interval (1000 ms = 1 Hz)
constexpr uint32_t DHT_READ_MS      = 2000UL;   // DHT22 hardware minimum read interval (>= 2000 ms)
constexpr uint32_t FAULT_LED_MS     = 100UL;    // Fault LED chaser step period (lower = faster)
constexpr uint32_t WIFI_RETRY_MS    = 15000UL;  // Non-blocking Wi-Fi reconnect retry interval
constexpr int32_t  HTTP_CONNECT_MS  = 400;      // Fast TCP connect timeout (prevents loop stalls)
constexpr uint16_t HTTP_RESPONSE_MS = 800;      // HTTP response read timeout

constexpr float    RH_RISK_THRESH_PCT = 65.0f;  // FAO/ASABE mould onset humidity threshold (%)
constexpr float    CTRL_MQ_RATE_V_DAY = 0.002f; // Dry-control reference volatile rise rate (V/day)
constexpr float    MQ_DEADBAND_V      = 0.015f; // 15 mV deadband suppresses 1 Hz ADC noise
constexpr uint8_t  SUSTAINED_REQ      = 3;      // Consecutive samples required to latch Spoiling

// ==============================================================================
// 3. GLOBAL RUNTIME & SHARED FREERTOS STATE
// ==============================================================================
DHT dht(PIN_DHT22, DHT22);
enum RiskClass { SAFE = 0, AT_RISK = 1, SPOILING = 2 };

// Shared state read by Core 1 FreeRTOS `alertTask` and written by `loop()`
volatile RiskClass currentRisk     = SAFE;
volatile bool      buzzerMuted     = false;
volatile bool      faultPostFailed = false;
volatile bool      faultSensor     = false;

// Telemetry loop state (owned exclusively by `loop()`)
uint32_t lastPostDoneMs      = 0;  // Paces 1 s interval after each completed/failed POST
uint32_t lastCalcMs          = 0;  // Tracks true elapsed time for dt_hours / dt_days integration
uint32_t lastWifiCheckMs     = 0;
uint32_t lastDhtReadMs       = 0;

float    cachedTemp_C        = 25.0f;
float    cachedRh_pct        = 50.0f;
bool     dhtHasValidRead     = false;

float    mq135Baseline_V     = 0.0f;
float    prevMqDelta_V       = 0.0f;
float    hoursAbove65RH      = 0.0f;
uint8_t  sustainedSpoilCount = 0;
bool     fanActive           = false;

// ==============================================================================
// 4. ACTUATOR DRIVERS & NON-BLOCKING FREERTOS ALERT TASK
// ==============================================================================
void writeBuzzer(bool on) {
  digitalWrite(PIN_BUZZER, (BUZZER_ACTIVE_LOW ? !on : on) ? HIGH : LOW);
}

// Low-side NPN transistor switch: HIGH saturates NPN -> pulls Active-LOW Relay IN to GND
void writeFanRelay(bool on) {
  fanActive = on;
  digitalWrite(PIN_RELAY_FAN, on ? HIGH : LOW);
}

void setStatusLEDs(RiskClass state) {
  digitalWrite(PIN_LED_SAFE,  state == SAFE     ? HIGH : LOW);
  digitalWrite(PIN_LED_RISK,  state == AT_RISK  ? HIGH : LOW);
  digitalWrite(PIN_LED_SPOIL, state == SPOILING ? HIGH : LOW);
}

/*
 * Dedicated FreeRTOS Task (10 ms tick, Core 1):
 * Keeps fault LED cycling (100 ms/step) and buzzer chirps (40 ms ON / 1960 ms OFF)
 * strictly deterministic even while `http.POST()` blocks during a Wi-Fi/server outage.
 */
void alertTask(void* pvParameters) {
  (void)pvParameters;
  uint32_t lastLedMs  = 0;
  uint32_t lastBeepMs = 0;
  uint8_t  ledStep    = 0;
  bool     beepState  = false;

  for (;;) {
    uint32_t nowMs   = millis();
    RiskClass risk   = currentRisk;
    bool isMuted     = buzzerMuted;
    bool hasFault    = faultPostFailed || faultSensor || (WiFi.status() != WL_CONNECTED);

    // --- LED Indicator Control ---
    if (hasFault) {
      // Fault mode: rapid Green -> Blue -> Red sequential chaser
      if (nowMs - lastLedMs >= FAULT_LED_MS) {
        lastLedMs = nowMs;
        ledStep   = (ledStep + 1) % 3;
        digitalWrite(PIN_LED_SAFE,  ledStep == 0 ? HIGH : LOW);
        digitalWrite(PIN_LED_RISK,  ledStep == 1 ? HIGH : LOW);
        digitalWrite(PIN_LED_SPOIL, ledStep == 2 ? HIGH : LOW);
      }
    } else {
      // Normal mode: steady RiskClass LED
      setStatusLEDs(risk);
    }

    // --- Buzzer Pattern Control ---
    if (isMuted) {
      beepState = false;
      writeBuzzer(false);
    } else if (risk == SPOILING) {
      // High-priority spoilage alarm: 500 ms ON, 1500 ms OFF
      uint32_t interval = beepState ? 500UL : 1500UL;
      if (nowMs - lastBeepMs >= interval) {
        lastBeepMs = nowMs;
        beepState  = !beepState;
        writeBuzzer(beepState);
      }
    } else if (hasFault) {
      // Diagnostic fault chirp: crisp 40 ms ON, 1960 ms OFF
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
float readMQ135Voltage_V() {
  uint32_t sumMv = 0;
  for (int i = 0; i < 16; ++i) {
    sumMv += analogReadMilliVolts(PIN_MQ135_ADC);  // Factory eFuse-calibrated mV read
  }
  float adc_V = (sumMv / 16.0f) / 1000.0f;
  return adc_V * (25.0f / 15.0f);  // Invert R2=10 kOhm / R3=15 kOhm voltage divider
}

void sendTelemetryWiFi(const String& payload) {
  if (WiFi.status() != WL_CONNECTED) {
    faultPostFailed = true;
    Serial.println("Wi-Fi disconnected; skipping POST.");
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
    Serial.printf("POST Failed (%d)\n", httpCode);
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

  // Connect to local Wi-Fi AP (bounded 15 s startup timeout)
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting to Wi-Fi");
  uint32_t startMs = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - startMs) < 15000UL) {
    delay(250);
    Serial.print(".");
  }
  bool connected = (WiFi.status() == WL_CONNECTED);
  faultPostFailed = !connected;
  Serial.println(connected ? "\nWi-Fi Connected!" : "\nWi-Fi Timeout (entering fault chaser)");

  uint32_t nowMs = millis();
  lastPostDoneMs = nowMs;
  lastCalcMs     = nowMs;

  // Launch independent FreeRTOS alert task on Core 1 (priority 2)
  xTaskCreatePinnedToCore(alertTask, "AlertTask", 2048, nullptr, 2, nullptr, 1);
}

void loop() {
  uint32_t nowMs = millis();

  // Non-blocking Wi-Fi auto-reconnect
  if (WiFi.status() != WL_CONNECTED && (nowMs - lastWifiCheckMs >= WIFI_RETRY_MS)) {
    lastWifiCheckMs = nowMs;
    WiFi.reconnect();
  }

  // Wait SAMPLE_MS after the previous POST finished before sampling/sending again
  if (nowMs - lastPostDoneMs < SAMPLE_MS) {
    delay(10);  // Yield cleanly to FreeRTOS scheduler
    return;
  }

  // True elapsed time since last sensor integration (unaffected by HTTP latency)
  float dt_hours = (nowMs - lastCalcMs) / 3600000.0f;
  float dt_days  = dt_hours / 24.0f;
  lastCalcMs     = nowMs;

  // 1. Poll DHT22 at most every 2000 ms (cache between 1 Hz telemetry packets)
  if (!dhtHasValidRead || (nowMs - lastDhtReadMs >= DHT_READ_MS)) {
    float r = dht.readHumidity();
    float t = dht.readTemperature();
    if (!isnan(r) && !isnan(t)) {
      cachedRh_pct    = r;
      cachedTemp_C    = t;
      dhtHasValidRead = true;
      faultSensor     = false;
      lastDhtReadMs   = nowMs;
    } else {
      faultSensor = true;
      if (!dhtHasValidRead) {
        Serial.println("{\"error\":\"DHT22_READ_FAILED\"}");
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
  float mq_rate_V_day = (dt_days > 0.0f) ? (mqDiff / dt_days) : 0.0f;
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

  // 5. Transmit telemetry and apply returned actuator commands
  sendTelemetryWiFi(String(jsonBuf));

  // Reset post-completion timer so retries wait a full SAMPLE_MS
  lastPostDoneMs = millis();
}