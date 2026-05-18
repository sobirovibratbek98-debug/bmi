"""
Mock Serial Interface - Simulates Arduino responses for testing.

Provides a drop-in replacement for pyserial's Serial class that
simulates realistic Arduino behavior including response delays,
servo position tracking, and scan mode stepping.
"""

from __future__ import annotations

import json
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Any, Optional


@dataclass
class MockServoState:
    """Simulated servo positions."""
    pan: float = 90.0
    tilt: float = 90.0
    pump: int = 0
    mode: str = "idle"
    scan_pan: float = 0.0
    scan_direction: int = 1
    scan_speed: int = 2


class MockSerial:
    """
    Mock Serial port that simulates Arduino fire suppression firmware.

    Implements the same interface as pyserial's Serial class so it can
    be used as a drop-in replacement for testing the Python control system
    without physical hardware.

    Usage:
        mock = MockSerial()
        communicator = SerialCommunicator(config)
        communicator.connect(serial_instance=mock)
    """

    def __init__(
        self,
        response_delay_ms: float = 5.0,
        simulate_scan: bool = True,
    ) -> None:
        self._response_delay_ms = response_delay_ms
        self._simulate_scan = simulate_scan
        self._is_open: bool = True
        self._state = MockServoState()

        # Buffers
        self._input_buffer: Deque[bytes] = deque()   # Data TO read (Arduino → Python)
        self._output_buffer: Deque[bytes] = deque()  # Data written (Python → Arduino)

        # Thread safety
        self._lock = threading.Lock()

        # Scan simulation
        self._scan_thread: Optional[threading.Thread] = None
        self._scan_running: bool = False

        # Enqueue initial "ready" response
        self._enqueue_response({"status": "ok", "msg": "ready", "pan": 90.0, "tilt": 90.0, "pump": 0})

    # ─── pyserial-compatible Interface ─────────────────────────────

    @property
    def is_open(self) -> bool:
        """Whether the mock port is open."""
        return self._is_open

    @property
    def in_waiting(self) -> int:
        """Number of bytes available to read."""
        with self._lock:
            if self._input_buffer:
                return len(self._input_buffer[0])
            return 0

    def write(self, data: bytes) -> int:
        """
        Write data to the mock serial (Python → Arduino direction).

        Parses the command and generates appropriate response.
        """
        if not self._is_open:
            raise IOError("Mock serial port is closed")

        with self._lock:
            self._output_buffer.append(data)

        # Process the command
        try:
            decoded = data.decode("utf-8").strip()
            if decoded:
                self._process_command(decoded)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._enqueue_response({"status": "error", "msg": "json_parse_failed"})

        return len(data)

    def readline(self) -> bytes:
        """
        Read a line from the mock serial (Arduino → Python direction).

        Blocks until data is available or timeout.
        """
        if not self._is_open:
            return b""

        # Simulate response delay
        time.sleep(self._response_delay_ms / 1000.0)

        with self._lock:
            if self._input_buffer:
                return self._input_buffer.popleft()

        # Timeout - return empty
        return b""

    def read(self, size: int = 1) -> bytes:
        """Read bytes from the buffer."""
        if not self._is_open:
            return b""

        with self._lock:
            if self._input_buffer:
                data = self._input_buffer.popleft()
                return data[:size]
        return b""

    def flush(self) -> None:
        """Flush output buffer (no-op for mock)."""
        pass

    def reset_input_buffer(self) -> None:
        """Clear input buffer."""
        with self._lock:
            self._input_buffer.clear()

    def reset_output_buffer(self) -> None:
        """Clear output buffer."""
        with self._lock:
            self._output_buffer.clear()

    def close(self) -> None:
        """Close the mock serial port."""
        self._stop_scan_simulation()
        self._is_open = False

    # ─── Command Processing ────────────────────────────────────────

    def _process_command(self, json_str: str) -> None:
        """Parse and respond to a JSON command."""
        try:
            cmd = json.loads(json_str)
        except json.JSONDecodeError:
            self._enqueue_response({"status": "error", "msg": "json_parse_failed"})
            return

        mode = cmd.get("mode")

        if mode == "scan":
            self._handle_scan(cmd)
        elif mode == "track":
            self._handle_track(cmd)
        elif mode == "stop":
            self._handle_stop()
        elif mode == "ping":
            self._enqueue_response({"status": "pong", "pan": self._state.pan, "tilt": self._state.tilt, "pump": self._state.pump})
        else:
            self._enqueue_response({"status": "error", "msg": "unknown_mode"})

    def _handle_scan(self, cmd: Dict[str, Any]) -> None:
        """Handle scan mode command."""
        self._state.mode = "scan"
        self._state.scan_speed = cmd.get("speed", 2)
        self._state.pump = 0

        # Start scan simulation if enabled
        if self._simulate_scan:
            self._start_scan_simulation()

        self._enqueue_response({
            "status": "ok",
            "pan": self._state.pan,
            "tilt": self._state.tilt,
            "pump": 0,
        })

    def _handle_track(self, cmd: Dict[str, Any]) -> None:
        """Handle track mode command."""
        self._stop_scan_simulation()
        self._state.mode = "track"

        # Update position
        self._state.pan = float(cmd.get("pan", self._state.pan))
        self._state.tilt = float(cmd.get("tilt", self._state.tilt))
        self._state.pump = int(cmd.get("pump", 0))

        # Clamp values
        self._state.pan = max(0.0, min(360.0, self._state.pan))
        self._state.tilt = max(0.0, min(180.0, self._state.tilt))

        self._enqueue_response({
            "status": "ok",
            "pan": self._state.pan,
            "tilt": self._state.tilt,
            "pump": self._state.pump,
        })

    def _handle_stop(self) -> None:
        """Handle emergency stop command."""
        self._stop_scan_simulation()
        self._state.mode = "idle"
        self._state.pump = 0

        self._enqueue_response({
            "status": "ok",
            "msg": "stopped",
            "pan": self._state.pan,
            "tilt": self._state.tilt,
            "pump": 0,
        })

    # ─── Scan Simulation ───────────────────────────────────────────

    def _start_scan_simulation(self) -> None:
        """Start background thread that simulates scanning movement."""
        if self._scan_running:
            return

        self._scan_running = True
        self._scan_thread = threading.Thread(
            target=self._scan_loop, daemon=True
        )
        self._scan_thread.start()

    def _stop_scan_simulation(self) -> None:
        """Stop the scan simulation thread."""
        self._scan_running = False
        if self._scan_thread is not None:
            self._scan_thread.join(timeout=1.0)
            self._scan_thread = None

    def _scan_loop(self) -> None:
        """Background loop simulating Arduino scan stepping."""
        tilt_zones = [30.0, 60.0, 90.0, 120.0]
        tilt_index = 0

        while self._scan_running:
            time.sleep(0.05)  # 50ms step interval

            self._state.scan_pan += self._state.scan_speed * self._state.scan_direction

            if self._state.scan_pan >= 360.0:
                self._state.scan_pan = 360.0
                self._state.scan_direction = -1
                tilt_index = (tilt_index + 1) % len(tilt_zones)
            elif self._state.scan_pan <= 0.0:
                self._state.scan_pan = 0.0
                self._state.scan_direction = 1
                tilt_index = (tilt_index + 1) % len(tilt_zones)

            self._state.pan = self._state.scan_pan
            self._state.tilt = tilt_zones[tilt_index]

    # ─── Helper ────────────────────────────────────────────────────

    def _enqueue_response(self, data: Dict[str, Any]) -> None:
        """Serialize and enqueue a JSON response."""
        response = json.dumps(data) + "\n"
        with self._lock:
            self._input_buffer.append(response.encode("utf-8"))

    # ─── Test Utilities ────────────────────────────────────────────

    @property
    def state(self) -> MockServoState:
        """Access internal state for test assertions."""
        return self._state

    @property
    def commands_received(self) -> int:
        """Number of commands written to this mock."""
        return len(self._output_buffer)

    def get_last_command(self) -> Optional[Dict[str, Any]]:
        """Get the last command sent to the mock (for assertions)."""
        with self._lock:
            if self._output_buffer:
                try:
                    raw = self._output_buffer[-1].decode("utf-8").strip()
                    return json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    return None
        return None

    def inject_response(self, data: Dict[str, Any]) -> None:
        """Manually inject a response into the read buffer (for testing edge cases)."""
        self._enqueue_response(data)
