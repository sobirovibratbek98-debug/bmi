"""
Serial Communication Module - JSON-based two-way protocol.

Handles robust communication between Python (edge processor) and
Arduino (MCU) with timeout handling, message validation, and error recovery.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

try:
    import serial
except ImportError:
    serial = None  # type: ignore[assignment]


class SerialInterface(Protocol):
    """Protocol for serial communication (allows mocking)."""

    def write(self, data: bytes) -> int: ...
    def readline(self) -> bytes: ...
    def read(self, size: int = 1) -> bytes: ...

    @property
    def in_waiting(self) -> int: ...

    def flush(self) -> None: ...
    def close(self) -> None: ...
    def reset_input_buffer(self) -> None: ...
    def reset_output_buffer(self) -> None: ...

    @property
    def is_open(self) -> bool: ...


@dataclass
class SerialConfig:
    """Configuration for serial communication."""
    port: str = "/dev/ttyUSB0"
    baud_rate: int = 115200
    timeout: float = 1.0
    watchdog_ms: int = 2000


@dataclass
class ArduinoResponse:
    """Parsed response from Arduino."""
    status: str = "unknown"
    pan: float = 0.0
    tilt: float = 0.0
    pump: int = 0
    message: str = ""
    raw: str = ""
    valid: bool = False


class SerialCommunicator:
    """
    JSON-based serial communicator for Arduino control.

    Provides methods to send commands and receive structured responses
    with timeout handling and error recovery.
    """

    def __init__(self, config: SerialConfig) -> None:
        self._config = config
        self._serial: Optional[SerialInterface] = None
        self._last_send_time: float = 0.0
        self._connected: bool = False

    def connect(self, serial_instance: Optional[SerialInterface] = None) -> bool:
        """
        Establish serial connection.

        Args:
            serial_instance: Optional pre-created serial object (for testing/mocking).

        Returns:
            True if connection established successfully.
        """
        try:
            if serial_instance is not None:
                self._serial = serial_instance
            else:
                if serial is None:
                    raise ImportError("pyserial is not installed")
                self._serial = serial.Serial(
                    port=self._config.port,
                    baudrate=self._config.baud_rate,
                    timeout=self._config.timeout,
                )
                # Wait for Arduino to reset after serial connection
                time.sleep(2.0)

            self._connected = True
            self._flush_buffers()
            print(f"[SERIAL] Connected on {self._config.port} @ {self._config.baud_rate}")
            return True
        except (Exception, OSError) as e:
            print(f"[SERIAL] Connection failed: {e}")
            self._connected = False
            return False

    def send_scan_command(self, speed: int = 2) -> bool:
        """Send scanning mode command to Arduino."""
        return self._send_command({"mode": "scan", "speed": speed})

    def send_track_command(
        self, pan: float, tilt: float, pump: int = 0
    ) -> bool:
        """Send tracking/positioning command to Arduino."""
        return self._send_command({
            "mode": "track",
            "pan": round(pan, 1),
            "tilt": round(tilt, 1),
            "pump": pump,
        })

    def send_stop_command(self) -> bool:
        """Send emergency stop command."""
        return self._send_command({"mode": "stop"})

    def send_ping(self) -> bool:
        """Send keepalive ping."""
        return self._send_command({"mode": "ping"})

    def read_response(self) -> ArduinoResponse:
        """
        Read and parse a JSON response from Arduino.

        Returns:
            ArduinoResponse with parsed data or invalid flag.
        """
        if self._serial is None or not self._connected:
            return ArduinoResponse(valid=False, message="Not connected")

        try:
            line = self._serial.readline()
            if not line:
                return ArduinoResponse(valid=False, message="Timeout")

            decoded = line.decode("utf-8", errors="ignore").strip()
            if not decoded:
                return ArduinoResponse(valid=False, message="Empty response")

            data = json.loads(decoded)
            return ArduinoResponse(
                status=data.get("status", "unknown"),
                pan=float(data.get("pan", 0.0)),
                tilt=float(data.get("tilt", 0.0)),
                pump=int(data.get("pump", 0)),
                message=data.get("msg", ""),
                raw=decoded,
                valid=True,
            )
        except json.JSONDecodeError:
            return ArduinoResponse(
                valid=False, message="JSON decode error", raw=decoded
            )
        except (UnicodeDecodeError, OSError) as e:
            return ArduinoResponse(valid=False, message=str(e))

    def send_and_receive(
        self, command: Dict[str, Any]
    ) -> ArduinoResponse:
        """Send a command and wait for response (blocking)."""
        if self._send_command(command):
            return self.read_response()
        return ArduinoResponse(valid=False, message="Send failed")

    def _send_command(self, command: Dict[str, Any]) -> bool:
        """
        Serialize and send a JSON command over serial.

        Returns:
            True if sent successfully.
        """
        if self._serial is None or not self._connected:
            print("[SERIAL] WARNING: Attempted send while disconnected.")
            return False

        try:
            message = json.dumps(command) + "\n"
            self._serial.write(message.encode("utf-8"))
            self._serial.flush()
            self._last_send_time = time.time()
            return True
        except (Exception, OSError) as e:
            print(f"[SERIAL] Send error: {e}")
            self._connected = False
            return False

    def _flush_buffers(self) -> None:
        """Clear serial input/output buffers."""
        if self._serial is not None:
            try:
                self._serial.reset_input_buffer()
                self._serial.reset_output_buffer()
            except (Exception, OSError):
                pass

    def check_watchdog(self) -> bool:
        """
        Check if watchdog timeout has been exceeded.

        Returns:
            True if communication is healthy (within timeout).
        """
        if self._last_send_time == 0.0:
            return True
        elapsed_ms = (time.time() - self._last_send_time) * 1000
        return elapsed_ms < self._config.watchdog_ms

    @property
    def is_connected(self) -> bool:
        """Whether the serial connection is active."""
        return self._connected

    @property
    def last_send_time(self) -> float:
        """Timestamp of last successful send."""
        return self._last_send_time

    def disconnect(self) -> None:
        """Close the serial connection."""
        if self._serial is not None:
            try:
                self.send_stop_command()
                self._serial.close()
            except (Exception, OSError):
                pass
            self._serial = None
        self._connected = False
        print("[SERIAL] Disconnected.")
