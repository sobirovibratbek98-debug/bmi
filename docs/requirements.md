# Intelligent Fire Detection and Automated Suppression System

## Requirements Specification

---

## 1. System Overview

An autonomous fire detection and suppression system that uses computer vision (YOLOv8) mounted on a Pan/Tilt manipulator to continuously scan a room, detect fire, precisely aim at it using PID control, and suppress it with minimal water consumption through pulsed bursts.

---

## 2. Hardware Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    CEILING MOUNT (CENTER)                     │
│                                                             │
│   ┌───────────┐    ┌──────────────┐    ┌───────────────┐   │
│   │  Camera   │────│ Pan/Tilt     │────│   Arduino     │   │
│   │ (USB/CSI) │    │ Servos (2x)  │    │  (Mega/Uno)   │   │
│   └───────────┘    └──────────────┘    └───────┬───────┘   │
│                                                 │           │
│                                          ┌──────┴──────┐    │
│                                          │ Water Pump  │    │
│                                          │   Relay     │    │
│                                          └─────────────┘    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
        │ USB Serial
        ▼
┌─────────────────────────────────────────────────────────────┐
│              EDGE PROCESSING UNIT (PC / Jetson)              │
│                                                             │
│   ┌──────────┐  ┌────────────┐  ┌───────────────────────┐  │
│   │ YOLOv8   │  │    PID     │  │   State Machine       │  │
│   │ Inference│  │ Controller │  │   (FSM Engine)        │  │
│   └──────────┘  └────────────┘  └───────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 2.1 Vision Hardware
- **Camera:** USB or CSI camera (minimum 640x480 @ 30fps)
- **Mount:** Ceiling-center Pan/Tilt mechanism
- **Pan Range:** 0-360 degrees (continuous sweep via servo or stepper)
- **Tilt Range:** 0-180 degrees (adjustable vertical coverage)

### 2.2 Microcontroller
- **Board:** Arduino Mega 2560 or Uno
- **Communication:** USB Serial @ 115200 baud
- **Outputs:** 2x PWM for servos, 1x digital for relay

### 2.3 Suppression Hardware
- **Actuator:** 12V water pump controlled via relay
- **Nozzle:** Directional nozzle aligned with camera axis

---

## 3. Software Architecture

### 3.1 Technology Stack
| Component | Technology |
|-----------|-----------|
| AI Model | YOLOv8 (ultralytics) - custom trained |
| Language (Edge) | Python 3.10+ with type hints |
| Language (MCU) | C++ (Arduino framework) |
| Communication | JSON over Serial (115200 baud) |
| Configuration | YAML |
| PID Library | Custom implementation |

### 3.2 Module Architecture
```
src/
├── main.py            # Entry point, main loop orchestrator
├── vision.py          # YOLOv8 inference, fire detection, false positive filter
├── controller.py      # PID controller for Pan/Tilt targeting
├── serial_comm.py     # JSON Serial communication protocol
└── state_machine.py   # Finite State Machine engine

arduino/
└── fire_suppression.ino  # Non-blocking firmware

config/
└── settings.yaml      # All tunable parameters

models/
└── best.pt            # YOLOv8 trained weights (DO NOT MODIFY)
```

---

## 4. State Machine Definition

### 4.1 States

| State | Description | Entry Condition | Exit Condition |
|-------|-------------|-----------------|----------------|
| **IDLE** | System initialization, hardware check | Power on / Reset | All checks pass |
| **SCANNING** | 360-degree patrol sweep | No fire detected | Fire confirmed (N frames) |
| **TRACKING** | PID-controlled centering on fire | Fire confirmed | Fire centered (error < threshold) |
| **SUPPRESSING** | Pulsed water burst release | Fire centered | Burst duration elapsed |
| **COOLDOWN** | Post-suppression verification | Burst complete | Fire gone OR fire persists |

### 4.2 State Transition Diagram

```
                    ┌──────────────────────────────────────┐
                    │                                      │
                    ▼                                      │
┌──────┐    ┌──────────┐    ┌──────────┐    ┌────────────┐│   ┌──────────┐
│ IDLE │───▶│ SCANNING │───▶│ TRACKING │───▶│SUPPRESSING ││──▶│ COOLDOWN │
└──────┘    └──────────┘    └──────────┘    └────────────┘│   └──────────┘
                 ▲               │                         │        │
                 │               │ (fire lost)             │        │
                 │               ▼                         │        │
                 │          ┌──────────┐                   │        │
                 │◀─────────│ SCANNING │◀──────────────────┘────────┘
                 │          └──────────┘  (fire extinguished)
                 │                                                  │
                 └──────────────────────────────────────────────────┘
                              (fire persists → re-track)
```

### 4.3 Transition Rules

1. **IDLE → SCANNING:** Hardware initialized, serial connected, camera ready.
2. **SCANNING → TRACKING:** Fire detected in `N` consecutive frames (false positive filter passed).
3. **TRACKING → SUPPRESSING:** PID error for both pan and tilt axes is below `centering_threshold`.
4. **TRACKING → SCANNING:** Fire lost (not detected for `M` consecutive frames during tracking).
5. **SUPPRESSING → COOLDOWN:** Water burst duration (`burst_ms`) has elapsed.
6. **COOLDOWN → SCANNING:** Fire no longer detected after cooldown period (extinguished).
7. **COOLDOWN → TRACKING:** Fire still detected after cooldown (re-engage).

---

## 5. Functional Requirements

### FR-01: Continuous 360-Degree Scanning
- System SHALL continuously sweep pan axis 0→360° in configurable step increments.
- System SHALL adjust tilt at each full pan revolution to cover vertical zones.
- Scanning SHALL be non-blocking (Arduino uses `millis()`, Python uses async patterns).
- Scan speed SHALL be configurable via `settings.yaml`.

### FR-02: Real-Time Fire Detection
- System SHALL run YOLOv8 inference on each captured frame.
- System SHALL extract bounding box center coordinates for detected fire.
- Confidence threshold SHALL be configurable (default: 0.65).
- System SHALL support multiple detection classes but only act on "fire" class.

### FR-03: False Positive Rejection
- System SHALL require fire detection in `N` consecutive frames before transitioning to TRACKING.
- `N` SHALL be configurable (default: 5 frames).
- Counter resets to 0 if fire is not detected in any intermediate frame.

### FR-04: PID-Controlled Targeting
- System SHALL compute pixel error between frame center and fire bbox center.
- System SHALL apply PID algorithm independently on pan and tilt axes.
- PID gains (Kp, Ki, Kd) SHALL be configurable per axis.
- System SHALL output angular correction commands to Arduino.
- Anti-windup SHALL be implemented for the integral term.

### FR-05: Minimal Water Consumption
- Water pump SHALL ONLY activate when `abs(pan_error) < threshold AND abs(tilt_error) < threshold`.
- Suppression SHALL use pulsed bursts (configurable duration, default: 500ms ON, 1000ms OFF).
- After each burst, system SHALL re-evaluate fire presence before next burst.
- Maximum consecutive bursts SHALL be configurable (safety limit).

### FR-06: Robust Serial Communication
- Protocol SHALL use JSON messages terminated by newline (`\n`).
- Messages SHALL include a `mode` field and relevant parameters.
- System SHALL implement read/write timeouts and error recovery.
- System SHALL validate incoming JSON and discard malformed messages.

### FR-07: Safety & Failsafes
- Water pump SHALL default to OFF on communication loss.
- Arduino SHALL implement a watchdog: if no command received within 2 seconds, stop all actuators.
- Maximum total water release time SHALL be configurable (emergency shutoff).

---

## 6. Communication Protocol

### 6.1 Python → Arduino Commands

```json
// Enter scanning mode
{"mode": "scan", "speed": 2}

// Track specific position
{"mode": "track", "pan": 90.5, "tilt": 45.2, "pump": 0}

// Activate suppression
{"mode": "track", "pan": 90.5, "tilt": 45.2, "pump": 1}

// Emergency stop
{"mode": "stop"}

// Heartbeat / keepalive
{"mode": "ping"}
```

### 6.2 Arduino → Python Responses

```json
// Position feedback
{"status": "ok", "pan": 90.5, "tilt": 45.2, "pump": 0}

// Error response
{"status": "error", "msg": "servo_fault"}

// Heartbeat acknowledgment
{"status": "pong"}
```

---

## 7. Non-Functional Requirements

| Requirement | Target |
|-------------|--------|
| Inference latency | < 100ms per frame |
| Control loop rate | ≥ 10 Hz |
| Serial baud rate | 115200 |
| Detection confidence | ≥ 0.65 |
| PID update rate | ≥ 20 Hz |
| Watchdog timeout | 2000 ms |
| Max scan-to-suppress time | < 3 seconds |

---

## 8. Configuration Parameters (settings.yaml)

```yaml
camera:
  device_id: 0
  frame_width: 640
  frame_height: 480
  fps: 30

model:
  path: "models/best.pt"
  confidence_threshold: 0.65
  fire_class_id: 0

serial:
  port: "/dev/ttyUSB0"
  baud_rate: 115200
  timeout: 1.0
  watchdog_ms: 2000

scanning:
  pan_step_degrees: 2.0
  tilt_zones: [30, 60, 90, 120]
  scan_speed: 2
  step_delay_ms: 50

pid:
  pan:
    kp: 0.15
    ki: 0.01
    kd: 0.05
    max_integral: 50.0
  tilt:
    kp: 0.12
    ki: 0.008
    kd: 0.04
    max_integral: 40.0

tracking:
  centering_threshold: 15.0  # pixels
  consecutive_frames_required: 5
  lost_frames_threshold: 10

suppression:
  burst_duration_ms: 500
  cooldown_duration_ms: 1500
  max_consecutive_bursts: 10
  max_total_water_ms: 30000

servos:
  pan_min: 0
  pan_max: 360
  tilt_min: 0
  tilt_max: 180
```

---

## 9. Testing Strategy

### 9.1 Mock Serial Interface
- A `MockSerial` class that simulates Arduino responses.
- Allows full state machine testing without physical hardware.
- Simulates realistic response delays and servo position feedback.

### 9.2 Unit Tests
- PID controller output validation.
- State machine transition correctness.
- False positive filter logic.
- Serial protocol encoding/decoding.

### 9.3 Integration Tests
- Full loop: detection → tracking → suppression → cooldown.
- Communication resilience (dropped messages, timeouts).
- Edge cases: fire at frame boundary, multiple detections.

---

## 10. Acceptance Criteria

- [ ] System continuously scans 360° when no fire is present.
- [ ] Fire detection triggers state transition within 5 frames.
- [ ] PID controller centers fire within 2 seconds.
- [ ] Water activates ONLY when fire is centered.
- [ ] Pulsed suppression conserves water.
- [ ] System returns to scanning after successful extinguishment.
- [ ] Communication loss triggers safe state (pump OFF).
- [ ] All parameters configurable via YAML without code changes.
