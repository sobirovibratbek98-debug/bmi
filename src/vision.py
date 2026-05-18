"""
Vision Module - YOLOv8 Fire Detection with False Positive Rejection.

Handles camera capture, inference, bounding box extraction, and
consecutive-frame confirmation logic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    """Represents a single fire detection result."""
    bbox_center_x: float
    bbox_center_y: float
    bbox_width: float
    bbox_height: float
    confidence: float
    class_id: int


@dataclass
class VisionConfig:
    """Configuration for the vision pipeline."""
    device_id: int = 0
    frame_width: int = 640
    frame_height: int = 480
    fps: int = 30
    model_path: str = "models/best.pt"
    confidence_threshold: float = 0.65
    fire_class_id: int = 0
    consecutive_frames_required: int = 5


class FireDetector:
    """
    YOLOv8-based fire detector with false positive rejection.

    Runs inference on camera frames and requires N consecutive positive
    detections before confirming fire presence.
    """

    def __init__(self, config: VisionConfig) -> None:
        self._config = config
        self._model: Optional[YOLO] = None
        self._camera: Optional[cv2.VideoCapture] = None
        self._consecutive_count: int = 0
        self._fire_confirmed: bool = False
        self._last_detection: Optional[Detection] = None
        self._frame_center: Tuple[float, float] = (
            config.frame_width / 2.0,
            config.frame_height / 2.0,
        )

    def initialize(self) -> bool:
        """Initialize model and camera. Returns True on success."""
        try:
            self._model = YOLO(self._config.model_path)
            self._camera = cv2.VideoCapture(self._config.device_id)
            self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
            self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
            self._camera.set(cv2.CAP_PROP_FPS, self._config.fps)

            if not self._camera.isOpened():
                print("[VISION] ERROR: Camera failed to open.")
                return False

            print(f"[VISION] Initialized - Model: {self._config.model_path}")
            return True
        except Exception as e:
            print(f"[VISION] Initialization error: {e}")
            return False

    def process_frame(self) -> Tuple[Optional[Detection], np.ndarray]:
        """
        Capture a frame, run inference, and return detection + frame.

        Returns:
            Tuple of (Detection or None, frame as numpy array).
            Detection is None if no fire detected or camera error.
        """
        if self._camera is None or self._model is None:
            return None, np.zeros(
                (self._config.frame_height, self._config.frame_width, 3),
                dtype=np.uint8,
            )

        ret, frame = self._camera.read()
        if not ret:
            print("[VISION] WARNING: Frame capture failed.")
            return None, np.zeros(
                (self._config.frame_height, self._config.frame_width, 3),
                dtype=np.uint8,
            )

        # Run YOLOv8 inference
        results = self._model(frame, verbose=False)

        best_detection: Optional[Detection] = None
        best_confidence: float = 0.0

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                class_id = int(boxes.cls[i].item())
                confidence = float(boxes.conf[i].item())

                # Only process fire class with sufficient confidence
                if (
                    class_id == self._config.fire_class_id
                    and confidence >= self._config.confidence_threshold
                ):
                    # Get bounding box (xyxy format)
                    x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                    center_x = (x1 + x2) / 2.0
                    center_y = (y1 + y2) / 2.0
                    width = x2 - x1
                    height = y2 - y1

                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_detection = Detection(
                            bbox_center_x=center_x,
                            bbox_center_y=center_y,
                            bbox_width=width,
                            bbox_height=height,
                            confidence=confidence,
                            class_id=class_id,
                        )

        # Update consecutive frame counter
        self._update_confirmation(best_detection)

        return best_detection, frame

    def _update_confirmation(self, detection: Optional[Detection]) -> None:
        """Update false positive rejection counter."""
        if detection is not None:
            self._consecutive_count += 1
            self._last_detection = detection
            if self._consecutive_count >= self._config.consecutive_frames_required:
                self._fire_confirmed = True
        else:
            self._consecutive_count = 0
            self._fire_confirmed = False
            self._last_detection = None

    @property
    def fire_confirmed(self) -> bool:
        """True if fire has been confirmed for N consecutive frames."""
        return self._fire_confirmed

    @property
    def consecutive_count(self) -> int:
        """Current consecutive detection count."""
        return self._consecutive_count

    @property
    def last_detection(self) -> Optional[Detection]:
        """Most recent detection result."""
        return self._last_detection

    @property
    def frame_center(self) -> Tuple[float, float]:
        """Center coordinates of the camera frame."""
        return self._frame_center

    def compute_error(self, detection: Detection) -> Tuple[float, float]:
        """
        Compute pixel error between frame center and detection center.

        Returns:
            (pan_error, tilt_error) in pixels.
            Positive pan_error = fire is to the right of center.
            Positive tilt_error = fire is below center.
        """
        pan_error = detection.bbox_center_x - self._frame_center[0]
        tilt_error = detection.bbox_center_y - self._frame_center[1]
        return pan_error, tilt_error

    def reset_confirmation(self) -> None:
        """Reset the consecutive frame counter (e.g., on state change)."""
        self._consecutive_count = 0
        self._fire_confirmed = False

    def release(self) -> None:
        """Release camera resources."""
        if self._camera is not None:
            self._camera.release()
            self._camera = None
        print("[VISION] Camera released.")
