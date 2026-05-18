"""
Main Orchestrator - Entry point for the Fire Detection & Suppression System.

Coordinates the vision pipeline, state machine, PID controller, and serial
communication in a non-blocking main loop.
"""

from __future__ import annotations

import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict

import yaml

from src.controller import DualAxisController, PIDGains
from src.serial_comm import SerialCommunicator, SerialConfig
from src.state_machine import StateMachine, SystemState
from src.vision import FireDetector, VisionConfig


class FireSuppressionSystem:
    """
    Main system orchestrator.

    Manages the control loop: capture → detect → decide → act.
    """

    def __init__(self, config_path: str = "config/settings.yaml") -> None:
        self._config = self._load_config(config_path)
        self._running: bool = False

        # Initialize subsystems
        self._vision = self._init_vision()
        self._fsm = self._init_state_machine()
        self._controller = self._init_controller()
        self._serial = self._init_serial()

    def _load_config(self, path: str) -> Dict[str, Any]:
        """Load YAML configuration file."""
        config_path = Path(path)
        if not config_path.exists():
            print(f"[MAIN] ERROR: Config file not found: {path}")
            sys.exit(1)

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        print(f"[MAIN] Configuration loaded from {path}")
        return config

    def _init_vision(self) -> FireDetector:
        """Initialize the vision subsystem."""
        cam_cfg = self._config["camera"]
        model_cfg = self._config["model"]
        track_cfg = self._config["tracking"]

        return FireDetector(
            VisionConfig(
                device_id=cam_cfg["device_id"],
                frame_width=cam_cfg["frame_width"],
                frame_height=cam_cfg["frame_height"],
                fps=cam_cfg["fps"],
                model_path=model_cfg["path"],
                confidence_threshold=model_cfg["confidence_threshold"],
                fire_class_id=model_cfg["fire_class_id"],
                consecutive_frames_required=track_cfg["consecutive_frames_required"],
            )
        )

    def _init_state_machine(self) -> StateMachine:
        """Initialize the finite state machine."""
        scan_cfg = self._config["scanning"]
        track_cfg = self._config["tracking"]
        supp_cfg = self._config["suppression"]

        return StateMachine(
            tilt_zones=[float(z) for z in scan_cfg["tilt_zones"]],
            pan_step=scan_cfg["pan_step_degrees"],
            scan_speed=scan_cfg["scan_speed"],
            step_delay_ms=scan_cfg["step_delay_ms"],
            centering_threshold=track_cfg["centering_threshold"],
            consecutive_frames_required=track_cfg["consecutive_frames_required"],
            lost_frames_threshold=track_cfg["lost_frames_threshold"],
            burst_duration_ms=supp_cfg["burst_duration_ms"],
            cooldown_duration_ms=supp_cfg["cooldown_duration_ms"],
            max_bursts=supp_cfg["max_consecutive_bursts"],
            max_total_water_ms=supp_cfg["max_total_water_ms"],
        )

    def _init_controller(self) -> DualAxisController:
        """Initialize the dual-axis PID controller."""
        pid_cfg = self._config["pid"]
        servo_cfg = self._config["servos"]

        pan_gains = PIDGains(
            kp=pid_cfg["pan"]["kp"],
            ki=pid_cfg["pan"]["ki"],
            kd=pid_cfg["pan"]["kd"],
            max_integral=pid_cfg["pan"]["max_integral"],
        )
        tilt_gains = PIDGains(
            kp=pid_cfg["tilt"]["kp"],
            ki=pid_cfg["tilt"]["ki"],
            kd=pid_cfg["tilt"]["kd"],
            max_integral=pid_cfg["tilt"]["max_integral"],
        )

        return DualAxisController(
            pan_gains=pan_gains,
            tilt_gains=tilt_gains,
            pan_limits=(servo_cfg["pan_min"], servo_cfg["pan_max"]),
            tilt_limits=(servo_cfg["tilt_min"], servo_cfg["tilt_max"]),
        )

    def _init_serial(self) -> SerialCommunicator:
        """Initialize serial communication."""
        serial_cfg = self._config["serial"]
        return SerialCommunicator(
            SerialConfig(
                port=serial_cfg["port"],
                baud_rate=serial_cfg["baud_rate"],
                timeout=serial_cfg["timeout"],
                watchdog_ms=serial_cfg["watchdog_ms"],
            )
        )

    def start(self) -> None:
        """Initialize hardware and start the main control loop."""
        print("[MAIN] ═══════════════════════════════════════════════")
        print("[MAIN]  Intelligent Fire Detection & Suppression System")
        print("[MAIN] ═══════════════════════════════════════════════")

        # Register signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # Initialize vision
        if not self._vision.initialize():
            print("[MAIN] FATAL: Vision system initialization failed.")
            sys.exit(1)

        # Connect serial
        if not self._serial.connect():
            print("[MAIN] FATAL: Serial connection failed.")
            self._vision.release()
            sys.exit(1)

        # Transition from IDLE to SCANNING
        self._fsm.transition_to(SystemState.SCANNING)
        self._serial.send_scan_command(self._config["scanning"]["scan_speed"])

        self._running = True
        self._run_loop()

    def _run_loop(self) -> None:
        """Main non-blocking control loop."""
        loop_rate = 1.0 / 30.0  # Target 30 Hz

        while self._running:
            loop_start = time.time()

            # Process current state
            state = self._fsm.state

            if state == SystemState.SCANNING:
                self._handle_scanning()
            elif state == SystemState.TRACKING:
                self._handle_tracking()
            elif state == SystemState.SUPPRESSING:
                self._handle_suppressing()
            elif state == SystemState.COOLDOWN:
                self._handle_cooldown()

            # Maintain loop rate
            elapsed = time.time() - loop_start
            sleep_time = loop_rate - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    # ─── State Handlers ────────────────────────────────────────────

    def _handle_scanning(self) -> None:
        """Handle SCANNING state: patrol and detect fire."""
        # Compute next scan position
        pan, tilt = self._fsm.compute_scan_step()
        self._serial.send_track_command(pan, tilt, pump=0)

        # Run vision inference
        detection, frame = self._vision.process_frame()

        # Check if fire is confirmed (N consecutive frames)
        if self._vision.fire_confirmed and detection is not None:
            print(f"[MAIN] FIRE CONFIRMED at ({detection.bbox_center_x:.0f}, "
                  f"{detection.bbox_center_y:.0f}) conf={detection.confidence:.2f}")

            # Set controller position to current scan position
            self._controller.set_position(pan, tilt)
            self._controller.reset()
            self._fsm.transition_to(SystemState.TRACKING)

    def _handle_tracking(self) -> None:
        """Handle TRACKING state: PID centering on fire."""
        detection, frame = self._vision.process_frame()

        if detection is None:
            # Fire lost during tracking
            if self._fsm.register_tracking_loss():
                print("[MAIN] Fire lost during tracking. Returning to scan.")
                self._vision.reset_confirmation()
                self._fsm.transition_to(SystemState.SCANNING)
                self._serial.send_scan_command(self._config["scanning"]["scan_speed"])
            return

        # Fire detected - reset loss counter
        self._fsm.register_tracking_hit()

        # Compute error from frame center
        pan_error, tilt_error = self._vision.compute_error(detection)

        # PID update
        new_pan, new_tilt = self._controller.update(pan_error, tilt_error)

        # Send position command (no pump yet)
        self._serial.send_track_command(new_pan, new_tilt, pump=0)

        # Check if centered
        if self._fsm.is_centered(pan_error, tilt_error):
            print(f"[MAIN] Fire CENTERED (err: pan={pan_error:.1f}, tilt={tilt_error:.1f})")

            # Check water limits before suppressing
            if self._fsm.is_water_limit_reached():
                print("[MAIN] WARNING: Water limit reached. Emergency stop.")
                self._serial.send_stop_command()
                self._running = False
                return

            self._fsm.transition_to(SystemState.SUPPRESSING)

    def _handle_suppressing(self) -> None:
        """Handle SUPPRESSING state: pulsed water burst."""
        # Keep camera aimed at fire during suppression
        detection, frame = self._vision.process_frame()

        if detection is not None:
            pan_error, tilt_error = self._vision.compute_error(detection)
            new_pan, new_tilt = self._controller.update(pan_error, tilt_error)
            # Send with pump ON
            self._serial.send_track_command(new_pan, new_tilt, pump=1)
        else:
            # Keep last position, pump still ON for burst duration
            self._serial.send_track_command(
                self._controller.current_pan,
                self._controller.current_tilt,
                pump=1,
            )

        # Check if burst duration elapsed
        if self._fsm.is_burst_complete():
            print("[MAIN] Burst complete. Entering cooldown.")
            self._fsm.record_burst()
            # Turn off pump
            self._serial.send_track_command(
                self._controller.current_pan,
                self._controller.current_tilt,
                pump=0,
            )
            self._fsm.transition_to(SystemState.COOLDOWN)

    def _handle_cooldown(self) -> None:
        """Handle COOLDOWN state: verify fire extinguishment."""
        # Continue monitoring during cooldown
        detection, frame = self._vision.process_frame()

        if not self._fsm.is_cooldown_complete():
            # Still in cooldown - keep tracking if fire visible
            if detection is not None:
                pan_error, tilt_error = self._vision.compute_error(detection)
                new_pan, new_tilt = self._controller.update(pan_error, tilt_error)
                self._serial.send_track_command(new_pan, new_tilt, pump=0)
            return

        # Cooldown complete - evaluate
        if detection is not None and self._vision.fire_confirmed:
            # Fire persists - re-engage
            print("[MAIN] Fire persists after cooldown. Re-engaging.")
            self._fsm.transition_to(SystemState.TRACKING)
        else:
            # Fire extinguished
            print("[MAIN] Fire appears extinguished. Resuming scan.")
            self._fsm.reset_suppression()
            self._vision.reset_confirmation()
            self._controller.reset()
            self._fsm.transition_to(SystemState.SCANNING)
            self._serial.send_scan_command(self._config["scanning"]["scan_speed"])

    # ─── Lifecycle ─────────────────────────────────────────────────

    def _signal_handler(self, signum: int, frame: Any) -> None:
        """Handle shutdown signals gracefully."""
        print(f"\n[MAIN] Signal {signum} received. Shutting down...")
        self.stop()

    def stop(self) -> None:
        """Gracefully shutdown the system."""
        self._running = False
        self._serial.send_stop_command()
        self._serial.disconnect()
        self._vision.release()
        print("[MAIN] System shutdown complete.")


def main() -> None:
    """Entry point."""
    config_path = "config/settings.yaml"
    if len(sys.argv) > 1:
        config_path = sys.argv[1]

    system = FireSuppressionSystem(config_path)
    system.start()


if __name__ == "__main__":
    main()
