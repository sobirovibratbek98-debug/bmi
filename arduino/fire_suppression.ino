/*
 * ═══════════════════════════════════════════════════════════════════
 * Intelligent Fire Detection & Automated Suppression System
 * Arduino Firmware - Non-Blocking Pan/Tilt + Pump Controller
 * ═══════════════════════════════════════════════════════════════════
 *
 * Hardware:
 *   - Pan Servo:  Pin 9  (0-360° via continuous or standard servo)
 *   - Tilt Servo: Pin 10 (0-180° standard servo)
 *   - Pump Relay: Pin 7  (Active HIGH)
 *   - Status LED: Pin 13 (Built-in)
 *
 * Communication:
 *   - Serial @ 115200 baud
 *   - JSON protocol (newline-terminated)
 *
 * Modes:
 *   - "scan":  Continuous 360° sweep (autonomous stepping)
 *   - "track": Move to precise pan/tilt angles, optional pump control
 *   - "stop":  Emergency stop all actuators
 *   - "ping":  Heartbeat / keepalive
 * ═══════════════════════════════════════════════════════════════════
 */

#include <Servo.h>
#include <ArduinoJson.h>

// ─── Pin Definitions ──────────────────────────────────────────────
#define PAN_SERVO_PIN   9
#define TILT_SERVO_PIN  10
#define PUMP_RELAY_PIN  7
#define STATUS_LED_PIN  13

// ─── Constants ────────────────────────────────────────────────────
#define SERIAL_BAUD     115200
#define WATCHDOG_MS     2000     // Stop if no command for 2 seconds
#define SCAN_STEP_MS    50       // Time between scan steps
#define SERVO_MOVE_MS   15       // Minimum time between servo writes
#define PAN_MIN         0
#define PAN_MAX         180      // Physical servo limit (mapped from 0-360)
#define TILT_MIN        0
#define TILT_MAX        180
#define JSON_BUF_SIZE   256

// ─── Operating Modes ──────────────────────────────────────────────
enum Mode {
    MODE_IDLE,
    MODE_SCAN,
    MODE_TRACK,
    MODE_STOP
};

// ─── Global State ─────────────────────────────────────────────────
Servo panServo;
Servo tiltServo;

Mode currentMode = MODE_IDLE;

// Servo positions (in degrees)
float currentPan  = 90.0;
float currentTilt = 90.0;
float targetPan   = 90.0;
float targetTilt  = 90.0;

// Scanning state
float scanPan       = 0.0;
int   scanDirection = 1;      // 1 = forward, -1 = reverse
int   scanSpeed     = 2;      // Degrees per step
float scanTiltZones[] = {30.0, 60.0, 90.0, 120.0};
int   scanTiltIndex = 0;
int   numTiltZones  = 4;

// Pump state
bool pumpActive = false;

// Timing (non-blocking)
unsigned long lastCommandTime  = 0;
unsigned long lastScanStepTime = 0;
unsigned long lastServoWrite   = 0;
unsigned long lastStatusTime   = 0;

// Serial input buffer
String inputBuffer = "";
bool   inputComplete = false;

// ─── Function Prototypes ──────────────────────────────────────────
void processCommand(const String& json);
void sendResponse(const char* status, const char* msg = nullptr);
void sendPositionFeedback();
void handleScanMode();
void handleTrackMode();
void moveServos();
void setPump(bool state);
void emergencyStop();
void checkWatchdog();
float mapPanToServo(float degrees360);
float mapServoToPan(int servoAngle);

// ═══════════════════════════════════════════════════════════════════
// SETUP
// ═══════════════════════════════════════════════════════════════════
void setup() {
    // Initialize serial
    Serial.begin(SERIAL_BAUD);
    while (!Serial) { ; }  // Wait for serial port

    // Initialize pins
    pinMode(PUMP_RELAY_PIN, OUTPUT);
    pinMode(STATUS_LED_PIN, OUTPUT);
    digitalWrite(PUMP_RELAY_PIN, LOW);  // Pump OFF by default
    digitalWrite(STATUS_LED_PIN, LOW);

    // Attach servos
    panServo.attach(PAN_SERVO_PIN);
    tiltServo.attach(TILT_SERVO_PIN);

    // Center servos
    panServo.write(90);
    tiltServo.write(90);
    currentPan = 180.0;  // Logical center (0-360 range)
    currentTilt = 90.0;

    // Reserve string buffer
    inputBuffer.reserve(JSON_BUF_SIZE);

    // Mark initialization time
    lastCommandTime = millis();

    // Signal ready
    delay(100);
    sendResponse("ok", "ready");
}

// ═══════════════════════════════════════════════════════════════════
// MAIN LOOP (Non-Blocking)
// ═══════════════════════════════════════════════════════════════════
void loop() {
    unsigned long now = millis();

    // ─── 1. Read Serial Input (Non-Blocking) ─────────────────────
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\n') {
            inputComplete = true;
            break;
        } else if (c != '\r') {
            if (inputBuffer.length() < JSON_BUF_SIZE - 1) {
                inputBuffer += c;
            }
        }
    }

    // ─── 2. Process Complete Command ─────────────────────────────
    if (inputComplete) {
        if (inputBuffer.length() > 0) {
            processCommand(inputBuffer);
            lastCommandTime = now;
        }
        inputBuffer = "";
        inputComplete = false;
    }

    // ─── 3. Execute Current Mode ─────────────────────────────────
    switch (currentMode) {
        case MODE_SCAN:
            handleScanMode();
            break;
        case MODE_TRACK:
            handleTrackMode();
            break;
        case MODE_STOP:
        case MODE_IDLE:
            // Do nothing - servos hold position
            break;
    }

    // ─── 4. Watchdog Check ───────────────────────────────────────
    checkWatchdog();

    // ─── 5. Status LED Blink (heartbeat) ─────────────────────────
    if (now - lastStatusTime >= 500) {
        lastStatusTime = now;
        digitalWrite(STATUS_LED_PIN, !digitalRead(STATUS_LED_PIN));
    }
}

// ═══════════════════════════════════════════════════════════════════
// COMMAND PROCESSING
// ═══════════════════════════════════════════════════════════════════
void processCommand(const String& json) {
    StaticJsonDocument<JSON_BUF_SIZE> doc;
    DeserializationError error = deserializeJson(doc, json);

    if (error) {
        sendResponse("error", "json_parse_failed");
        return;
    }

    const char* mode = doc["mode"];
    if (mode == nullptr) {
        sendResponse("error", "missing_mode");
        return;
    }

    // ─── SCAN Mode ───────────────────────────────────────────────
    if (strcmp(mode, "scan") == 0) {
        currentMode = MODE_SCAN;
        scanSpeed = doc["speed"] | 2;
        setPump(false);
        sendPositionFeedback();
    }
    // ─── TRACK Mode ──────────────────────────────────────────────
    else if (strcmp(mode, "track") == 0) {
        currentMode = MODE_TRACK;

        float pan  = doc["pan"]  | currentPan;
        float tilt = doc["tilt"] | currentTilt;
        int   pump = doc["pump"] | 0;

        // Clamp values
        targetPan  = constrain(pan, 0.0, 360.0);
        targetTilt = constrain(tilt, 0.0, 180.0);

        // Control pump
        setPump(pump == 1);

        // Move servos
        moveServos();

        // Send feedback
        sendPositionFeedback();
    }
    // ─── STOP Mode ───────────────────────────────────────────────
    else if (strcmp(mode, "stop") == 0) {
        emergencyStop();
        sendResponse("ok", "stopped");
    }
    // ─── PING ────────────────────────────────────────────────────
    else if (strcmp(mode, "ping") == 0) {
        sendResponse("pong");
    }
    // ─── Unknown ─────────────────────────────────────────────────
    else {
        sendResponse("error", "unknown_mode");
    }
}

// ═══════════════════════════════════════════════════════════════════
// SCANNING MODE - Continuous 360° Sweep
// ═══════════════════════════════════════════════════════════════════
void handleScanMode() {
    unsigned long now = millis();

    // Non-blocking step timing
    if (now - lastScanStepTime < SCAN_STEP_MS) {
        return;
    }
    lastScanStepTime = now;

    // Advance pan position
    scanPan += (float)scanSpeed * (float)scanDirection;

    // Check boundaries and advance tilt zone
    if (scanPan >= 360.0) {
        scanPan = 360.0;
        scanDirection = -1;
        advanceTiltZone();
    } else if (scanPan <= 0.0) {
        scanPan = 0.0;
        scanDirection = 1;
        advanceTiltZone();
    }

    // Update servo positions
    currentPan = scanPan;
    currentTilt = scanTiltZones[scanTiltIndex];

    // Map logical pan (0-360) to servo range (0-180)
    int servoAngle = (int)mapPanToServo(currentPan);
    int tiltAngle  = (int)constrain(currentTilt, TILT_MIN, TILT_MAX);

    // Write to servos (non-blocking - Servo library handles PWM)
    if (now - lastServoWrite >= SERVO_MOVE_MS) {
        panServo.write(servoAngle);
        tiltServo.write(tiltAngle);
        lastServoWrite = now;
    }
}

void advanceTiltZone() {
    scanTiltIndex = (scanTiltIndex + 1) % numTiltZones;
}

// ═══════════════════════════════════════════════════════════════════
// TRACKING MODE - Precise Angle Positioning
// ═══════════════════════════════════════════════════════════════════
void handleTrackMode() {
    // In track mode, servos are positioned directly by commands
    // This function handles smooth interpolation if needed
    unsigned long now = millis();

    if (now - lastServoWrite < SERVO_MOVE_MS) {
        return;
    }
    lastServoWrite = now;

    // Smooth approach to target (optional - can be direct for faster response)
    float panDiff = targetPan - currentPan;
    float tiltDiff = targetTilt - currentTilt;

    // Direct positioning for fast response during tracking
    currentPan = targetPan;
    currentTilt = targetTilt;

    // Map and write
    int servoAngle = (int)mapPanToServo(currentPan);
    int tiltAngle  = (int)constrain(currentTilt, TILT_MIN, TILT_MAX);

    panServo.write(servoAngle);
    tiltServo.write(tiltAngle);
}

// ═══════════════════════════════════════════════════════════════════
// SERVO MOVEMENT
// ═══════════════════════════════════════════════════════════════════
void moveServos() {
    unsigned long now = millis();
    if (now - lastServoWrite < SERVO_MOVE_MS) {
        return;
    }
    lastServoWrite = now;

    currentPan = targetPan;
    currentTilt = targetTilt;

    int servoAngle = (int)mapPanToServo(currentPan);
    int tiltAngle  = (int)constrain(currentTilt, TILT_MIN, TILT_MAX);

    panServo.write(servoAngle);
    tiltServo.write(tiltAngle);
}

// ═══════════════════════════════════════════════════════════════════
// PUMP CONTROL
// ═══════════════════════════════════════════════════════════════════
void setPump(bool state) {
    pumpActive = state;
    digitalWrite(PUMP_RELAY_PIN, state ? HIGH : LOW);
}

// ═══════════════════════════════════════════════════════════════════
// EMERGENCY STOP
// ═══════════════════════════════════════════════════════════════════
void emergencyStop() {
    currentMode = MODE_STOP;
    setPump(false);
    // Hold servos at current position (don't detach - maintain lock)
}

// ═══════════════════════════════════════════════════════════════════
// WATCHDOG - Safety timeout
// ═══════════════════════════════════════════════════════════════════
void checkWatchdog() {
    unsigned long now = millis();

    if (now - lastCommandTime > WATCHDOG_MS) {
        // No command received within timeout - safe state
        if (currentMode != MODE_IDLE && currentMode != MODE_STOP) {
            setPump(false);  // Always turn off pump
            currentMode = MODE_IDLE;
            // Don't send response here to avoid flooding
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// SERIAL RESPONSES
// ═══════════════════════════════════════════════════════════════════
void sendResponse(const char* status, const char* msg) {
    StaticJsonDocument<JSON_BUF_SIZE> doc;
    doc["status"] = status;

    if (msg != nullptr) {
        doc["msg"] = msg;
    }

    doc["pan"]  = currentPan;
    doc["tilt"] = currentTilt;
    doc["pump"] = pumpActive ? 1 : 0;

    serializeJson(doc, Serial);
    Serial.println();  // Newline terminator
}

void sendPositionFeedback() {
    StaticJsonDocument<JSON_BUF_SIZE> doc;
    doc["status"] = "ok";
    doc["pan"]    = currentPan;
    doc["tilt"]   = currentTilt;
    doc["pump"]   = pumpActive ? 1 : 0;

    serializeJson(doc, Serial);
    Serial.println();
}

// ═══════════════════════════════════════════════════════════════════
// UTILITY FUNCTIONS
// ═══════════════════════════════════════════════════════════════════

/**
 * Map logical pan angle (0-360°) to physical servo range (0-180°).
 * This accounts for standard servos with 180° range.
 * For continuous rotation servos, this mapping would differ.
 */
float mapPanToServo(float degrees360) {
    // Map 0-360 logical range to 0-180 servo range
    return (degrees360 / 360.0) * 180.0;
}

/**
 * Map physical servo angle back to logical pan angle.
 */
float mapServoToPan(int servoAngle) {
    return ((float)servoAngle / 180.0) * 360.0;
}
