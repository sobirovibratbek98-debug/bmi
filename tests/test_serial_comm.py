"""
Unit Tests - Serial communication and mock interface.
"""

from __future__ import annotations

import time
import pytest

from src.serial_comm import SerialCommunicator, SerialConfig, ArduinoResponse
from tests.mock_serial import MockSerial


@pytest.fixture
def mock_serial() -> MockSerial:
    """Create a mock serial interface."""
    return MockSerial(response_delay_ms=2.0, simulate_scan=False)


@pytest.fixture
def communicator(mock_serial: MockSerial) -> SerialCommunicator:
    """Create a serial communicator connected to the mock."""
    config = SerialConfig(
        port="/dev/ttyMOCK",
        baud_rate=115200,
        timeout=1.0,
        watchdog_ms=2000,
    )
    comm = SerialCommunicator(config)
    comm.connect(serial_instance=mock_serial)
    # Clear the "ready" message from buffer
    comm.read_response()
    return comm


class TestMockSerial:
    """Test the mock serial interface itself."""

    def test_mock_is_open_by_default(self, mock_serial: MockSerial) -> None:
        assert mock_serial.is_open is True

    def test_mock_close(self, mock_serial: MockSerial) -> None:
        mock_serial.close()
        assert mock_serial.is_open is False

    def test_mock_initial_response(self) -> None:
        mock = MockSerial(response_delay_ms=1.0, simulate_scan=False)
        line = mock.readline()
        data = line.decode("utf-8").strip()
        import json
        resp = json.loads(data)
        assert resp["status"] == "ok"
        assert resp["msg"] == "ready"

    def test_mock_handles_scan_command(self, mock_serial: MockSerial) -> None:
        import json
        cmd = json.dumps({"mode": "scan", "speed": 3}) + "\n"
        mock_serial.write(cmd.encode("utf-8"))
        line = mock_serial.readline()
        resp = json.loads(line.decode("utf-8").strip())
        assert resp["status"] == "ok"
        assert mock_serial.state.mode == "scan"

    def test_mock_handles_track_command(self, mock_serial: MockSerial) -> None:
        import json
        # Clear initial "ready" message
        mock_serial.readline()
        cmd = json.dumps({"mode": "track", "pan": 45.0, "tilt": 60.0, "pump": 1}) + "\n"
        mock_serial.write(cmd.encode("utf-8"))
        line = mock_serial.readline()
        resp = json.loads(line.decode("utf-8").strip())
        assert resp["status"] == "ok"
        assert resp["pan"] == 45.0
        assert resp["tilt"] == 60.0
        assert resp["pump"] == 1

    def test_mock_handles_stop_command(self, mock_serial: MockSerial) -> None:
        import json
        # Clear initial "ready" message
        mock_serial.readline()
        cmd = json.dumps({"mode": "stop"}) + "\n"
        mock_serial.write(cmd.encode("utf-8"))
        line = mock_serial.readline()
        resp = json.loads(line.decode("utf-8").strip())
        assert resp["status"] == "ok"
        assert resp["pump"] == 0

    def test_mock_handles_ping(self, mock_serial: MockSerial) -> None:
        import json
        # Clear initial "ready" message
        mock_serial.readline()
        cmd = json.dumps({"mode": "ping"}) + "\n"
        mock_serial.write(cmd.encode("utf-8"))
        line = mock_serial.readline()
        resp = json.loads(line.decode("utf-8").strip())
        assert resp["status"] == "pong"

    def test_mock_inject_response(self, mock_serial: MockSerial) -> None:
        import json
        # Clear initial "ready" message
        mock_serial.readline()
        mock_serial.inject_response({"status": "error", "msg": "test_error"})
        line = mock_serial.readline()
        resp = json.loads(line.decode("utf-8").strip())
        assert resp["status"] == "error"
        assert resp["msg"] == "test_error"


class TestSerialCommunicator:
    """Test the serial communicator with mock backend."""

    def test_connection_success(self, communicator: SerialCommunicator) -> None:
        assert communicator.is_connected is True

    def test_send_scan_command(self, communicator: SerialCommunicator) -> None:
        result = communicator.send_scan_command(speed=3)
        assert result is True

    def test_send_track_command(self, communicator: SerialCommunicator) -> None:
        result = communicator.send_track_command(pan=90.5, tilt=45.2, pump=0)
        assert result is True

    def test_send_stop_command(self, communicator: SerialCommunicator) -> None:
        result = communicator.send_stop_command()
        assert result is True

    def test_send_ping(self, communicator: SerialCommunicator) -> None:
        result = communicator.send_ping()
        assert result is True

    def test_read_response_after_track(self, communicator: SerialCommunicator) -> None:
        communicator.send_track_command(pan=120.0, tilt=60.0, pump=1)
        response = communicator.read_response()
        assert response.valid is True
        assert response.status == "ok"
        assert response.pan == 120.0
        assert response.tilt == 60.0
        assert response.pump == 1

    def test_read_response_after_ping(self, communicator: SerialCommunicator) -> None:
        communicator.send_ping()
        response = communicator.read_response()
        assert response.valid is True
        assert response.status == "pong"

    def test_watchdog_healthy(self, communicator: SerialCommunicator) -> None:
        communicator.send_ping()
        assert communicator.check_watchdog() is True

    def test_disconnect(self, communicator: SerialCommunicator) -> None:
        communicator.disconnect()
        assert communicator.is_connected is False

    def test_send_after_disconnect_fails(self, communicator: SerialCommunicator) -> None:
        communicator.disconnect()
        result = communicator.send_ping()
        assert result is False
