"""
Unit Tests - State Machine transitions and logic.
"""

from __future__ import annotations

import time
import pytest

from src.state_machine import StateMachine, SystemState


@pytest.fixture
def fsm() -> StateMachine:
    """Create a configured state machine for testing."""
    return StateMachine(
        tilt_zones=[30.0, 60.0, 90.0, 120.0],
        pan_step=2.0,
        scan_speed=2,
        step_delay_ms=10.0,  # Fast for testing
        centering_threshold=15.0,
        consecutive_frames_required=5,
        lost_frames_threshold=10,
        burst_duration_ms=100.0,  # Short for testing
        cooldown_duration_ms=100.0,
        max_bursts=10,
        max_total_water_ms=30000.0,
    )


class TestStateTransitions:
    """Test state machine transitions."""

    def test_initial_state_is_idle(self, fsm: StateMachine) -> None:
        assert fsm.state == SystemState.IDLE

    def test_transition_idle_to_scanning(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        assert fsm.state == SystemState.SCANNING
        assert fsm.previous_state == SystemState.IDLE

    def test_transition_scanning_to_tracking(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        assert fsm.state == SystemState.TRACKING
        assert fsm.previous_state == SystemState.SCANNING

    def test_transition_tracking_to_suppressing(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)
        assert fsm.state == SystemState.SUPPRESSING

    def test_transition_suppressing_to_cooldown(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)
        fsm.transition_to(SystemState.COOLDOWN)
        assert fsm.state == SystemState.COOLDOWN

    def test_transition_cooldown_to_scanning(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)
        fsm.transition_to(SystemState.COOLDOWN)
        fsm.transition_to(SystemState.SCANNING)
        assert fsm.state == SystemState.SCANNING

    def test_same_state_transition_is_noop(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.SCANNING)  # Should not change
        assert fsm.state == SystemState.SCANNING
        assert fsm.previous_state == SystemState.IDLE

    def test_time_in_state(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        time.sleep(0.05)
        assert fsm.time_in_state >= 0.04


class TestScanningLogic:
    """Test scanning step computation."""

    def test_scan_step_advances_pan(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        # Wait for step delay
        time.sleep(0.015)
        pan, tilt = fsm.compute_scan_step()
        assert pan >= 0.0

    def test_scan_step_reverses_at_boundary(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        # Manually set pan near boundary
        fsm.scan_data.current_pan = 359.0
        fsm.scan_data.last_step_time = time.time() - 1.0  # Force step
        pan, tilt = fsm.compute_scan_step()
        # Should have hit boundary and reversed
        assert fsm.scan_data.direction == -1

    def test_tilt_zone_advances_on_boundary(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        initial_zone = fsm.scan_data.current_tilt_zone_idx
        fsm.scan_data.current_pan = 359.0
        fsm.scan_data.last_step_time = time.time() - 1.0
        fsm.compute_scan_step()
        assert fsm.scan_data.current_tilt_zone_idx != initial_zone


class TestTrackingLogic:
    """Test tracking centering and loss detection."""

    def test_is_centered_within_threshold(self, fsm: StateMachine) -> None:
        assert fsm.is_centered(5.0, 5.0) is True
        assert fsm.is_centered(14.9, 14.9) is True

    def test_is_not_centered_outside_threshold(self, fsm: StateMachine) -> None:
        assert fsm.is_centered(16.0, 5.0) is False
        assert fsm.is_centered(5.0, 16.0) is False
        assert fsm.is_centered(20.0, 20.0) is False

    def test_tracking_loss_counter(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)

        for i in range(9):
            assert fsm.register_tracking_loss() is False

        assert fsm.register_tracking_loss() is True  # 10th loss

    def test_tracking_hit_resets_loss(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)

        for _ in range(5):
            fsm.register_tracking_loss()

        fsm.register_tracking_hit()
        assert fsm.track_data.frames_lost == 0


class TestSuppressionLogic:
    """Test suppression burst and cooldown timing."""

    def test_burst_complete_after_duration(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)

        assert fsm.is_burst_complete() is False
        time.sleep(0.12)  # 120ms > 100ms burst duration
        assert fsm.is_burst_complete() is True

    def test_cooldown_complete_after_duration(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)
        fsm.transition_to(SystemState.COOLDOWN)

        assert fsm.is_cooldown_complete() is False
        time.sleep(0.12)
        assert fsm.is_cooldown_complete() is True

    def test_water_limit_tracking(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)

        for _ in range(9):
            fsm.record_burst()
            assert fsm.is_water_limit_reached() is False

        fsm.record_burst()  # 10th burst
        assert fsm.is_water_limit_reached() is True

    def test_reset_suppression(self, fsm: StateMachine) -> None:
        fsm.transition_to(SystemState.SCANNING)
        fsm.transition_to(SystemState.TRACKING)
        fsm.transition_to(SystemState.SUPPRESSING)

        for _ in range(5):
            fsm.record_burst()

        fsm.reset_suppression()
        assert fsm.suppression_data.burst_count == 0
        assert fsm.suppression_data.total_water_ms == 0.0
        assert fsm.is_water_limit_reached() is False


class TestCallbacks:
    """Test state transition callbacks."""

    def test_on_enter_callback(self, fsm: StateMachine) -> None:
        entered = []
        fsm.on_enter(SystemState.SCANNING, lambda: entered.append("scan"))
        fsm.transition_to(SystemState.SCANNING)
        assert entered == ["scan"]

    def test_on_exit_callback(self, fsm: StateMachine) -> None:
        exited = []
        fsm.on_exit(SystemState.IDLE, lambda: exited.append("idle"))
        fsm.transition_to(SystemState.SCANNING)
        assert exited == ["idle"]
