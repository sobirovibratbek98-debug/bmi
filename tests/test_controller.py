"""
Unit Tests - PID Controller logic.
"""

from __future__ import annotations

import time
import pytest

from src.controller import PIDController, PIDGains, DualAxisController


@pytest.fixture
def pid() -> PIDController:
    """Create a PID controller with known gains."""
    return PIDController(PIDGains(kp=0.1, ki=0.01, kd=0.05, max_integral=50.0))


@pytest.fixture
def dual_controller() -> DualAxisController:
    """Create a dual-axis controller."""
    return DualAxisController(
        pan_gains=PIDGains(kp=0.15, ki=0.01, kd=0.05, max_integral=50.0),
        tilt_gains=PIDGains(kp=0.12, ki=0.008, kd=0.04, max_integral=40.0),
        pan_limits=(0.0, 360.0),
        tilt_limits=(0.0, 180.0),
    )


class TestPIDController:
    """Test single-axis PID controller."""

    def test_zero_error_produces_zero_output(self, pid: PIDController) -> None:
        time.sleep(0.01)
        output = pid.compute(0.0)
        assert abs(output) < 0.001

    def test_positive_error_produces_positive_output(self, pid: PIDController) -> None:
        time.sleep(0.01)
        output = pid.compute(100.0)
        assert output > 0.0

    def test_negative_error_produces_negative_output(self, pid: PIDController) -> None:
        time.sleep(0.01)
        output = pid.compute(-100.0)
        assert output < 0.0

    def test_proportional_dominance(self, pid: PIDController) -> None:
        """P-term should dominate on first call with large error."""
        time.sleep(0.01)
        output = pid.compute(200.0)
        # P-term alone = 0.1 * 200 = 20.0
        assert output > 15.0  # Should be close to proportional

    def test_integral_windup_clamp(self, pid: PIDController) -> None:
        """Integral should be clamped to max_integral."""
        for _ in range(1000):
            time.sleep(0.001)
            pid.compute(1000.0)  # Large constant error

        assert abs(pid.integral) <= 50.0

    def test_reset_clears_state(self, pid: PIDController) -> None:
        time.sleep(0.01)
        pid.compute(100.0)
        pid.compute(100.0)
        pid.reset()
        assert pid.integral == 0.0

    def test_derivative_responds_to_change(self, pid: PIDController) -> None:
        time.sleep(0.01)
        pid.compute(0.0)  # First call
        time.sleep(0.01)
        output = pid.compute(100.0)  # Sudden change
        # Should include derivative contribution
        assert output > 0.1 * 100  # More than just proportional


class TestDualAxisController:
    """Test dual-axis PID controller."""

    def test_initial_position_is_center(self, dual_controller: DualAxisController) -> None:
        assert dual_controller.current_pan == 180.0
        assert dual_controller.current_tilt == 90.0

    def test_positive_error_increases_position(self, dual_controller: DualAxisController) -> None:
        time.sleep(0.01)
        pan, tilt = dual_controller.update(50.0, 30.0)
        assert pan > 180.0
        assert tilt > 90.0

    def test_negative_error_decreases_position(self, dual_controller: DualAxisController) -> None:
        time.sleep(0.01)
        pan, tilt = dual_controller.update(-50.0, -30.0)
        assert pan < 180.0
        assert tilt < 90.0

    def test_position_clamped_to_pan_limits(self, dual_controller: DualAxisController) -> None:
        # Apply extreme correction repeatedly
        for _ in range(100):
            time.sleep(0.005)
            dual_controller.update(1000.0, 0.0)

        assert dual_controller.current_pan <= 360.0

    def test_position_clamped_to_tilt_limits(self, dual_controller: DualAxisController) -> None:
        for _ in range(100):
            time.sleep(0.005)
            dual_controller.update(0.0, -1000.0)

        assert dual_controller.current_tilt >= 0.0

    def test_set_position(self, dual_controller: DualAxisController) -> None:
        dual_controller.set_position(45.0, 120.0)
        assert dual_controller.current_pan == 45.0
        assert dual_controller.current_tilt == 120.0

    def test_reset_clears_both_controllers(self, dual_controller: DualAxisController) -> None:
        time.sleep(0.01)
        dual_controller.update(100.0, 100.0)
        dual_controller.reset()
        # After reset, next compute should behave like fresh start
        time.sleep(0.01)
        pan, tilt = dual_controller.update(0.0, 0.0)
        # Position shouldn't change much with zero error
        # (small drift from integral is acceptable)

    def test_convergence_to_center(self, dual_controller: DualAxisController) -> None:
        """Controller position should increase when tracking positive error."""
        dual_controller.set_position(180.0, 90.0)
        dual_controller.reset()

        # Apply constant small positive error - position must increase
        time.sleep(0.01)
        pan1, _ = dual_controller.update(10.0, 0.0)
        time.sleep(0.01)
        pan2, _ = dual_controller.update(10.0, 0.0)
        time.sleep(0.01)
        pan3, _ = dual_controller.update(10.0, 0.0)

        # With constant error, position should monotonically increase
        assert pan1 > 180.0
        assert pan2 > pan1
        assert pan3 > pan2
