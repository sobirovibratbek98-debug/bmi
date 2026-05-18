"""
State Machine Module - Finite State Machine engine for fire suppression.

Manages system states (IDLE, SCANNING, TRACKING, SUPPRESSING, COOLDOWN)
and transition logic between them.
"""

from __future__ import annotations

import time
from enum import Enum, auto
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


class SystemState(Enum):
    """System operational states."""
    IDLE = auto()
    SCANNING = auto()
    TRACKING = auto()
    SUPPRESSING = auto()
    COOLDOWN = auto()


@dataclass
class ScanningState:
    """State data for the scanning phase."""
    current_pan: float = 0.0
    current_tilt_zone_idx: int = 0
    tilt_zones: List[float] = None  # type: ignore
    pan_step: float = 2.0
    scan_speed: int = 2
    last_step_time: float = 0.0
    step_delay_ms: float = 50.0
    direction: int = 1  # 1 = forward, -1 = reverse

    def __post_init__(self) -> None:
        if self.tilt_zones is None:
            self.tilt_zones = [30.0, 60.0, 90.0, 120.0]


@dataclass
class SuppressionState:
    """State data for the suppression phase."""
    burst_start_time: float = 0.0
    burst_duration_ms: float = 500.0
    cooldown_duration_ms: float = 1500.0
    burst_count: int = 0
    max_bursts: int = 10
    total_water_ms: float = 0.0
    max_total_water_ms: float = 30000.0
    is_bursting: bool = False


@dataclass
class TrackingState:
    """State data for the tracking phase."""
    frames_lost: int = 0
    lost_threshold: int = 10
    centering_threshold: float = 15.0


class StateMachine:
    """
    Finite State Machine for fire detection and suppression system.

    Manages transitions between operational states and maintains
    per-state data for scanning patterns, suppression timing, etc.
    """

    def __init__(
        self,
        tilt_zones: List[float],
        pan_step: float = 2.0,
        scan_speed: int = 2,
        step_delay_ms: float = 50.0,
        centering_threshold: float = 15.0,
        consecutive_frames_required: int = 5,
        lost_frames_threshold: int = 10,
        burst_duration_ms: float = 500.0,
        cooldown_duration_ms: float = 1500.0,
        max_bursts: int = 10,
        max_total_water_ms: float = 30000.0,
    ) -> None:
        self._state: SystemState = SystemState.IDLE
        self._previous_state: SystemState = SystemState.IDLE
        self._state_enter_time: float = time.time()

        # Scanning configuration
        self._scan = ScanningState(
            tilt_zones=tilt_zones,
            pan_step=pan_step,
            scan_speed=scan_speed,
            step_delay_ms=step_delay_ms,
        )

        # Tracking configuration
        self._track = TrackingState(
            lost_threshold=lost_frames_threshold,
            centering_threshold=centering_threshold,
        )

        # Suppression configuration
        self._suppression = SuppressionState(
            burst_duration_ms=burst_duration_ms,
            cooldown_duration_ms=cooldown_duration_ms,
            max_bursts=max_bursts,
            max_total_water_ms=max_total_water_ms,
        )

        # State transition callbacks
        self._on_enter_callbacks: Dict[SystemState, List[Callable]] = {
            s: [] for s in SystemState
        }
        self._on_exit_callbacks: Dict[SystemState, List[Callable]] = {
            s: [] for s in SystemState
        }

    @property
    def state(self) -> SystemState:
        """Current system state."""
        return self._state

    @property
    def previous_state(self) -> SystemState:
        """Previous system state."""
        return self._previous_state

    @property
    def time_in_state(self) -> float:
        """Seconds spent in the current state."""
        return time.time() - self._state_enter_time

    @property
    def scan_data(self) -> ScanningState:
        """Scanning phase state data."""
        return self._scan

    @property
    def track_data(self) -> TrackingState:
        """Tracking phase state data."""
        return self._track

    @property
    def suppression_data(self) -> SuppressionState:
        """Suppression phase state data."""
        return self._suppression

    def transition_to(self, new_state: SystemState) -> None:
        """
        Transition to a new state with callbacks.

        Args:
            new_state: The target state.
        """
        if new_state == self._state:
            return

        old_state = self._state
        print(f"[FSM] Transition: {old_state.name} → {new_state.name}")

        # Execute exit callbacks
        for callback in self._on_exit_callbacks[old_state]:
            callback()

        # Update state
        self._previous_state = old_state
        self._state = new_state
        self._state_enter_time = time.time()

        # State-specific initialization
        self._initialize_state(new_state)

        # Execute enter callbacks
        for callback in self._on_enter_callbacks[new_state]:
            callback()

    def _initialize_state(self, state: SystemState) -> None:
        """Initialize state-specific data on entry."""
        if state == SystemState.SCANNING:
            self._scan.last_step_time = time.time()
        elif state == SystemState.TRACKING:
            self._track.frames_lost = 0
        elif state == SystemState.SUPPRESSING:
            self._suppression.burst_start_time = time.time()
            self._suppression.is_bursting = True
        elif state == SystemState.COOLDOWN:
            self._suppression.is_bursting = False

    def on_enter(self, state: SystemState, callback: Callable) -> None:
        """Register a callback for when entering a state."""
        self._on_enter_callbacks[state].append(callback)

    def on_exit(self, state: SystemState, callback: Callable) -> None:
        """Register a callback for when exiting a state."""
        self._on_exit_callbacks[state].append(callback)

    # ─── Scanning Logic ────────────────────────────────────────────

    def compute_scan_step(self) -> Tuple[float, float]:
        """
        Compute the next pan/tilt position for scanning.

        Non-blocking: only advances if enough time has elapsed.

        Returns:
            (pan_angle, tilt_angle) for the next scan position.
        """
        current_time = time.time()
        elapsed_ms = (current_time - self._scan.last_step_time) * 1000

        if elapsed_ms >= self._scan.step_delay_ms:
            self._scan.last_step_time = current_time

            # Advance pan
            self._scan.current_pan += self._scan.pan_step * self._scan.direction

            # Check pan boundaries and advance tilt zone
            if self._scan.current_pan >= 360.0:
                self._scan.current_pan = 360.0
                self._scan.direction = -1
                self._advance_tilt_zone()
            elif self._scan.current_pan <= 0.0:
                self._scan.current_pan = 0.0
                self._scan.direction = 1
                self._advance_tilt_zone()

        current_tilt = self._scan.tilt_zones[self._scan.current_tilt_zone_idx]
        return self._scan.current_pan, current_tilt

    def _advance_tilt_zone(self) -> None:
        """Move to the next tilt zone (wraps around)."""
        self._scan.current_tilt_zone_idx = (
            (self._scan.current_tilt_zone_idx + 1) % len(self._scan.tilt_zones)
        )

    # ─── Tracking Logic ────────────────────────────────────────────

    def is_centered(self, pan_error: float, tilt_error: float) -> bool:
        """Check if fire is centered within threshold."""
        return (
            abs(pan_error) < self._track.centering_threshold
            and abs(tilt_error) < self._track.centering_threshold
        )

    def register_tracking_loss(self) -> bool:
        """
        Register a frame where fire was lost during tracking.

        Returns:
            True if lost frames exceed threshold (should return to scanning).
        """
        self._track.frames_lost += 1
        return self._track.frames_lost >= self._track.lost_threshold

    def register_tracking_hit(self) -> None:
        """Register a frame where fire was detected during tracking."""
        self._track.frames_lost = 0

    # ─── Suppression Logic ─────────────────────────────────────────

    def is_burst_complete(self) -> bool:
        """Check if the current water burst duration has elapsed."""
        elapsed_ms = (time.time() - self._suppression.burst_start_time) * 1000
        return elapsed_ms >= self._suppression.burst_duration_ms

    def is_cooldown_complete(self) -> bool:
        """Check if cooldown period after burst has elapsed."""
        elapsed_ms = (time.time() - self._state_enter_time) * 1000
        return elapsed_ms >= self._suppression.cooldown_duration_ms

    def record_burst(self) -> None:
        """Record a completed burst for safety tracking."""
        self._suppression.burst_count += 1
        self._suppression.total_water_ms += self._suppression.burst_duration_ms

    def is_water_limit_reached(self) -> bool:
        """Check if maximum water usage limits have been reached."""
        return (
            self._suppression.burst_count >= self._suppression.max_bursts
            or self._suppression.total_water_ms >= self._suppression.max_total_water_ms
        )

    def reset_suppression(self) -> None:
        """Reset suppression counters (e.g., after fire extinguished)."""
        self._suppression.burst_count = 0
        self._suppression.total_water_ms = 0.0
        self._suppression.is_bursting = False
