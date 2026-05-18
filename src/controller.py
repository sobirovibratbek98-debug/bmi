"""
PID Controller Module - Dual-axis Pan/Tilt targeting.

Implements independent PID controllers for pan and tilt axes with
anti-windup, output clamping, and configurable gains.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple


@dataclass
class PIDGains:
    """PID gain parameters for a single axis."""
    kp: float = 0.15
    ki: float = 0.01
    kd: float = 0.05
    max_integral: float = 50.0


class PIDController:
    """
    Single-axis PID controller with anti-windup.

    Computes a correction signal from pixel error to servo angle adjustment.
    """

    def __init__(self, gains: PIDGains) -> None:
        self._gains = gains
        self._integral: float = 0.0
        self._previous_error: float = 0.0
        self._last_time: float = time.time()

    def compute(self, error: float) -> float:
        """
        Compute PID output from current error.

        Args:
            error: Pixel offset from center (positive = needs positive correction).

        Returns:
            Angular correction in degrees to apply to servo.
        """
        current_time = time.time()
        dt = current_time - self._last_time

        # Prevent division by zero on first call
        if dt <= 0.0:
            dt = 0.01

        # Proportional
        p_term = self._gains.kp * error

        # Integral with anti-windup clamping
        self._integral += error * dt
        self._integral = max(
            -self._gains.max_integral,
            min(self._gains.max_integral, self._integral),
        )
        i_term = self._gains.ki * self._integral

        # Derivative
        derivative = (error - self._previous_error) / dt
        d_term = self._gains.kd * derivative

        # Update state
        self._previous_error = error
        self._last_time = current_time

        output = p_term + i_term + d_term
        return output

    def reset(self) -> None:
        """Reset PID state (integral accumulator and previous error)."""
        self._integral = 0.0
        self._previous_error = 0.0
        self._last_time = time.time()

    @property
    def integral(self) -> float:
        """Current integral accumulator value."""
        return self._integral


class DualAxisController:
    """
    Dual-axis PID controller for Pan/Tilt servo system.

    Manages two independent PID loops and tracks current servo positions.
    """

    def __init__(
        self,
        pan_gains: PIDGains,
        tilt_gains: PIDGains,
        pan_limits: Tuple[float, float] = (0.0, 360.0),
        tilt_limits: Tuple[float, float] = (0.0, 180.0),
    ) -> None:
        self._pan_pid = PIDController(pan_gains)
        self._tilt_pid = PIDController(tilt_gains)
        self._pan_limits = pan_limits
        self._tilt_limits = tilt_limits
        self._current_pan: float = 180.0  # Start at center
        self._current_tilt: float = 90.0  # Start at center

    def update(
        self, pan_error: float, tilt_error: float
    ) -> Tuple[float, float]:
        """
        Compute new servo positions based on pixel errors.

        Args:
            pan_error: Horizontal pixel offset (positive = fire is right).
            tilt_error: Vertical pixel offset (positive = fire is below).

        Returns:
            Tuple of (new_pan_angle, new_tilt_angle) clamped to limits.
        """
        pan_correction = self._pan_pid.compute(pan_error)
        tilt_correction = self._tilt_pid.compute(tilt_error)

        # Apply corrections to current positions
        self._current_pan += pan_correction
        self._current_tilt += tilt_correction

        # Clamp to servo limits
        self._current_pan = max(
            self._pan_limits[0], min(self._pan_limits[1], self._current_pan)
        )
        self._current_tilt = max(
            self._tilt_limits[0], min(self._tilt_limits[1], self._current_tilt)
        )

        return self._current_pan, self._current_tilt

    def set_position(self, pan: float, tilt: float) -> None:
        """Directly set current position (e.g., from Arduino feedback)."""
        self._current_pan = pan
        self._current_tilt = tilt

    def reset(self) -> None:
        """Reset both PID controllers."""
        self._pan_pid.reset()
        self._tilt_pid.reset()

    @property
    def current_pan(self) -> float:
        """Current pan angle in degrees."""
        return self._current_pan

    @property
    def current_tilt(self) -> float:
        """Current tilt angle in degrees."""
        return self._current_tilt

    @property
    def pan_limits(self) -> Tuple[float, float]:
        """Pan servo limits (min, max) in degrees."""
        return self._pan_limits

    @property
    def tilt_limits(self) -> Tuple[float, float]:
        """Tilt servo limits (min, max) in degrees."""
        return self._tilt_limits
