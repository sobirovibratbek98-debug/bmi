"""
Integration Tests - Full system loop with mock hardware.

Tests the complete state machine flow:
    SCANNING → TRACKING → SUPPRESSING → COOLDOWN → SCANNING
"""

from __future__ import annotations

import time
import pytest

from src.controller import DualAxisController, PIDGains
from src.serial_comm import SerialCommunicator, SerialConfig
from src.state_machine import StateMachine, SystemState
from tests.mock_serial import MockSerial


@pytest.fixture
def system():
    """Create a complete system with mock serial for integration testing."""
    # State machine
    fsm = StateMachine(
        tilt_zones=[30.0, 60.0, 90.0, 120.0],
        pan_step=2.0,
        scan_speed=2,
        step_delay_ms=10.0,
        centering_threshold=15.0,
        consecutive_frames_required=3,  # Fewer frames for faster tests
        lost_frames_threshold=5,
        burst_duration_ms=50.0,  # Short for testing
        cooldown_duration_ms=50.0,
        max_bursts=10,
        max_total_water_ms=30000.0,
    )

    # PID Controller
    controller = DualAxisController(
        pan_gains=PIDGains(kp=0.15, ki=0.01, kd=0.05, max_integral=50.0),
        tilt_gains=PIDGains(kp=0.12, ki=0.008, kd=0.04, max_integral=40.0),
        pan_limits=(0.0, 360.0),
        tilt_limits=(0.0, 180.0),
    )

    # Serial
    mock = MockSerial(response_delay_ms=1.0, simulate_scan=False)
    comm = SerialCommunicator(
        SerialConfig(port="/dev/ttyMOCK", baud_rate=115200, timeout=1.0, watchdog_ms=2000)
    )
    comm.connect(serial_instance=mock)
    comm.read_response()  # Clear "ready" message

    return {
        "fsm": fsm,
        "controller": controller,
        "serial": comm,
        "mock": mock,
    }


class TestFullLoop:
    """Test complete system transitions."""

    def test_scanning_to_tracking_transition(self, system) -> None:
        """Verify transition from scanning to tracking when fire confirmed."""
        fsm = system["fsm"]
        fsm.transition_to(SystemState.SCANNING)
        assert fsm.state == SystemState.SCANNING

        # Simulate fire confirmed
        fsm.transition_to(SystemState.TRACKING)
        assert fsm.state == SystemState.TRACKING

    def test_tracking_to_suppressing_when_centered(self, system) -> None:
        """Verify suppression starts when fire is centered."""
        fsm = system["fsm"]
        controller = system["controller"]
        comm = system["serial"]

        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)

        # Simulate small error (fire is centered)
        pan_error, tilt_error = 5.0, 5.0
        assert fsm.is_centered(pan_error, tilt_error) is True

        # Transition to suppression
        fsm.transition_to(SystemState.SUPPRESSING)
        assert fsm.state == SystemState.SUPPRESSING

        # Send pump command
        new_pan, new_tilt = controller.update(pan_error, tilt_error)
        result = comm.send_track_command(new_pan, new_tilt, pump=1)
        assert result is True

        # Verify mock received pump ON
        response = comm.read_response()
        assert response.valid is True
        assert response.pump == 1

    def test_suppression_to_cooldown_after_burst(self, system) -> None:
        """Verify transition to cooldown after burst duration."""
        fsm = system["fsm"]

        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)

        # Wait for burst to complete
        time.sleep(0.06)  # 60ms > 50ms burst
        assert fsm.is_burst_complete() is True

        fsm.record_burst()
        fsm.transition_to(SystemState.COOLDOWN)
        assert fsm.state == SystemState.COOLDOWN

    def test_cooldown_to_scanning_when_fire_gone(self, system) -> None:
        """Verify return to scanning when fire is extinguished."""
        fsm = system["fsm"]

        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)
        fsm.transition_to(SystemState.COOLDOWN)

        # Wait for cooldown
        time.sleep(0.06)
        assert fsm.is_cooldown_complete() is True

        # Fire gone - return to scanning
        fsm.reset_suppression()
        fsm.transition_to(SystemState.SCANNING)
        assert fsm.state == SystemState.SCANNING

    def test_cooldown_to_tracking_when_fire_persists(self, system) -> None:
        """Verify re-engagement when fire persists after cooldown."""
        fsm = system["fsm"]

        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)
        fsm.transition_to(SystemState.COOLDOWN)

        time.sleep(0.06)
        assert fsm.is_cooldown_complete() is True

        # Fire still present - re-engage
        fsm.transition_to(SystemState.TRACKING)
        assert fsm.state == SystemState.TRACKING

    def test_tracking_back_to_scanning_on_fire_lost(self, system) -> None:
        """Verify return to scanning when fire is lost during tracking."""
        fsm = system["fsm"]

        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)

        # Simulate losing fire for N frames
        for i in range(4):
            assert fsm.register_tracking_loss() is False
        assert fsm.register_tracking_loss() is True  # 5th loss

        # Transition back
        fsm.transition_to(SystemState.SCANNING)
        assert fsm.state == SystemState.SCANNING

    def test_pid_convergence_with_serial(self, system) -> None:
        """Test that PID output is sent correctly via serial."""
        controller = system["controller"]
        comm = system["serial"]

        # Simulate tracking with decreasing error
        errors = [(100.0, 50.0), (50.0, 25.0), (20.0, 10.0), (5.0, 3.0)]

        for pan_err, tilt_err in errors:
            time.sleep(0.01)
            new_pan, new_tilt = controller.update(pan_err, tilt_err)
            comm.send_track_command(new_pan, new_tilt, pump=0)
            response = comm.read_response()
            assert response.valid is True
            assert response.status == "ok"

    def test_emergency_stop(self, system) -> None:
        """Test emergency stop command."""
        comm = system["serial"]
        mock = system["mock"]

        comm.send_stop_command()
        response = comm.read_response()
        assert response.valid is True
        assert response.pump == 0
        assert mock.state.mode == "idle"

    def test_water_safety_limit(self, system) -> None:
        """Test that water safety limits are enforced."""
        fsm = system["fsm"]

        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)

        # Record max bursts
        for _ in range(10):
            fsm.record_burst()

        assert fsm.is_water_limit_reached() is True
