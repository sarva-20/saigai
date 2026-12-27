import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from statistics import median
from threading import Event, Lock, Thread
from typing import Optional, Tuple

import cv2
import numpy as np

from controller import Controller, CursorOutput, resolve_live_mode
from config import GESTURE_THRESHOLDS
from gestures import (
    OneEuroFilter,
    HandInteractionStateMachine,
    InteractionEvent,
    ModeStateMachine,
    PoseDebouncer,
    PointPoseLock,
    classify_hand_pose,
    PointerHistory,
    RatioMedianFilter,
    calibrated_pinch_thresholds,
    ScrollStateMachine,
    StillnessLock,
    finger_extension_metrics,
    finger_extension_readout,
    fist_tip_palm_ratios,
    is_fist_pose,
    get_pointer_anchor,
    map_pointer_to_screen,
    normalized_pinch_distance,
    normalized_thumb_middle_distance,
    relative_pointer_delta,
    pinch_input_allowed,
)
from recording import print_replay_timeline, replay_landmark_file, write_landmark_frame
from tracker import HandTracker, draw_landmarks


def read_latest_frame(camera: cv2.VideoCapture) -> Tuple[bool, Optional[np.ndarray]]:
    """Read synchronously for calibration paths that do not need a capture worker."""
    if not camera.grab():
        return False, None
    return camera.retrieve()


class LatestFrameCapture:
    def __init__(self, camera: cv2.VideoCapture) -> None:
        self.camera = camera
        self._lock = Lock()
        self._stop = Event()
        self._thread: Optional[Thread] = None
        self._frame: Optional[np.ndarray] = None
        self._grabbed_at: Optional[float] = None
        self._sequence = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = Thread(
            target=self._capture_loop,
            name="saigai-camera-capture",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def latest(
        self,
        after_sequence: int,
    ) -> Optional[tuple[np.ndarray, float, int]]:
        with self._lock:
            if (
                self._frame is None
                or self._grabbed_at is None
                or self._sequence == after_sequence
            ):
                return None
            return self._frame, self._grabbed_at, self._sequence

    def _publish(self, frame: np.ndarray, grabbed_at: float) -> None:
        with self._lock:
            self._frame = frame
            self._grabbed_at = grabbed_at
            self._sequence += 1

    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            success, frame = self.camera.read()
            grabbed_at = time.perf_counter()
            if success and frame is not None:
                self._publish(frame, grabbed_at)
            else:
                self._stop.wait(0.005)


def clamp_pointer(
    position: Tuple[float, float],
    screen_width: float,
    screen_height: float,
    screen_origin: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, float]:
    origin_x, origin_y = screen_origin
    return (
        max(origin_x, min(origin_x + screen_width - 1.0, position[0])),
        max(origin_y, min(origin_y + screen_height - 1.0, position[1])),
    )


def displayed_pose(pose: Optional[str], pinch_active: bool) -> str:
    return "PINCH" if pinch_active else pose or "UNKNOWN"


def format_pinch_rejection(
    interaction_event: InteractionEvent,
    min_pinch_ms: float,
) -> str:
    if interaction_event.cancelled:
        return "blocked: FIST"
    if interaction_event.state == "PINCHING":
        return "pinch active"
    if interaction_event.left_released and not interaction_event.left_clicked:
        held_ms = interaction_event.held_ms
        if held_ms is None:
            return "release without press timing"
        if held_ms < min_pinch_ms:
            return f"too short: {held_ms:.0f} ms"
        return "window exceeded"
    return "none"


def draw_status_overlay(
    frame: np.ndarray,
    pose: str,
    mode: str,
    interaction_state: str,
    paused: bool,
    has_hand: bool,
    clutch_progress: float = 0.0,
    clutch_state: str = "armed",
) -> None:
    lines = [
        f"POSE: {pose if has_hand else 'NO HAND'}",
        f"MODE: {'PAUSED' if paused else mode}  STATE: {interaction_state}",
    ]
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    line_height = 24
    box_height = line_height * len(lines) + 10
    x1, y1 = 8, 52 if paused else 34
    x2, y2 = min(width - 1, 430), min(height - 1, y1 + box_height)
    if x2 <= x1 or y2 <= y1:
        return
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x1 + 8, y1 + 23 + index * line_height),
            font,
            scale,
            (0, 255, 255),
            1,
        )
    bar_left, bar_top = x1 + 8, y2 + 5
    bar_right, bar_bottom = min(width - 1, x2 - 8), min(height - 1, y2 + 15)
    if clutch_state == "holding" and bar_right > bar_left and bar_bottom > bar_top:
        cv2.rectangle(
            frame,
            (bar_left, bar_top),
            (bar_right, bar_bottom),
            (180, 180, 180),
            1,
        )
        fill_right = bar_left + int((bar_right - bar_left) * clutch_progress)
        if fill_right > bar_left:
            cv2.rectangle(
                frame,
                (bar_left, bar_top),
                (fill_right, bar_bottom),
                (0, 0, 255) if paused else (0, 255, 255),
                -1,
            )
        cv2.putText(
            frame,
            (
                "RESUMING"
                if paused
                else f"PAUSING {clutch_progress * 100:.0f}%"
            ),
            (bar_left, min(height - 1, bar_bottom + 18)),
            font,
            0.55,
            (255, 255, 255),
            2,
        )

def draw_paused_banner(frame: np.ndarray) -> None:
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return
    banner_bottom = min(height - 1, 44)
    cv2.rectangle(
        frame,
        (0, 0),
        (width - 1, banner_bottom),
        (0, 0, 190),
        -1,
    )
    cv2.putText(
        frame,
        "PAUSED",
        (18, max(0, min(banner_bottom - 6, 34))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (255, 255, 255),
        2,
    )


def draw_live_badge(frame: np.ndarray, live: bool, top: int = 10) -> None:
    label = "LIVE" if live else "DRY RUN"
    color = (0, 150, 0) if live else (90, 90, 90)
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        font,
        scale,
        thickness,
    )
    right = width - 12
    left = max(0, right - text_width - 20)
    bottom = min(height - 1, top + text_height + baseline + 10)
    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), color, -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    cv2.putText(
        frame,
        label,
        (left + 10, min(height - 1, top + text_height + 3)),
        font,
        scale,
        (255, 255, 255),
        thickness,
    )


class EventLog:
    def __init__(self, limit: int = 5) -> None:
        self.limit = limit
        self.entries: deque[tuple[float, str]] = deque(maxlen=limit)

    def add(self, timestamp: float, label: str) -> None:
        self.entries.append((timestamp, label))

    def draw(self, frame: np.ndarray) -> None:
        base_y = frame.shape[0] - 20
        for index, (timestamp, label) in enumerate(reversed(self.entries)):
            cv2.putText(
                frame,
                f"{timestamp:.1f}s  {label}",
                (10, base_y - index * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1,
            )


def load_calibration(path: Path) -> Optional[Tuple[float, float, float, float]]:
    if not path.exists():
        return None
    with path.open() as calibration_file:
        values = json.load(calibration_file)
    return tuple(values[key] for key in ("left", "top", "right", "bottom"))


def load_pinch_calibration(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with path.open() as calibration_file:
        values = json.load(calibration_file)
    return {
        key: float(value)
        for key, value in values.items()
        if key in (
            "left_press",
            "left_release",
            "right_press",
            "right_release",
        )
    }


def calibrate(
    camera: cv2.VideoCapture,
    tracker: HandTracker,
    path: Path,
) -> None:
    labels = ("TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT")
    samples: list[Tuple[float, float]] = []
    for label in labels:
        start = time.perf_counter()
        while time.perf_counter() - start < GESTURE_THRESHOLDS.calibration_countdown_seconds:
            success, frame = read_latest_frame(camera)
            if not success or frame is None:
                continue
            # The camera image is mirrored exactly once here; mapping does not mirror it again.
            frame = cv2.flip(frame, 1)
            remaining = GESTURE_THRESHOLDS.calibration_countdown_seconds - (
                time.perf_counter() - start
            )
            cv2.putText(
                frame,
                f"Point {label} - {max(1, int(remaining) + 1)}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2,
            )
            cv2.imshow("saigai calibration", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

        collected: list[Tuple[float, float]] = []
        start = time.perf_counter()
        while time.perf_counter() - start < GESTURE_THRESHOLDS.calibration_sample_seconds:
            success, frame = read_latest_frame(camera)
            if not success or frame is None:
                continue
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame, int(time.perf_counter() * 1000))
            draw_landmarks(frame, hands)
            if hands:
                anchor = get_pointer_anchor(
                    hands[0],
                    GESTURE_THRESHOLDS.pointer_anchor,
                    GESTURE_THRESHOLDS.palm_anchor_mcp_weight,
                )
                collected.append((anchor[0], anchor[1]))
            cv2.putText(
                frame,
                f"Hold {label}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.imshow("saigai calibration", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt
        if not collected:
            raise RuntimeError(f"No hand landmarks collected for {label}")
        samples.append(
            (
                sum(point[0] for point in collected) / len(collected),
                sum(point[1] for point in collected) / len(collected),
            )
        )

    left = (samples[0][0] + samples[3][0]) / 2
    top = (samples[0][1] + samples[1][1]) / 2
    right = (samples[1][0] + samples[2][0]) / 2
    bottom = (samples[2][1] + samples[3][1]) / 2
    with path.open("w") as calibration_file:
        json.dump({"left": left, "top": top, "right": right, "bottom": bottom}, calibration_file)


def calibrate_pinch(camera: cv2.VideoCapture, tracker: HandTracker, path: Path) -> None:
    poses = (
        "Hold hand open (relaxed)",
        "Pinch and hold",
        "Hold hand open (relaxed)",
        "Pinch and hold",
    )
    left_samples: dict[str, list[float]] = {"open": [], "pinched": []}
    right_samples: dict[str, list[float]] = {"open": [], "pinched": []}

    for index, prompt in enumerate(poses):
        pose = "pinched" if "Pinch" in prompt else "open"
        start = time.perf_counter()
        while time.perf_counter() - start < 2.0:
            success, frame = read_latest_frame(camera)
            if not success or frame is None:
                continue
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame, int(time.perf_counter() * 1000))
            draw_landmarks(frame, hands)
            if hands:
                left_samples[pose].append(normalized_pinch_distance(hands[0]))
                right_samples[pose].append(normalized_thumb_middle_distance(hands[0]))
            cv2.putText(
                frame,
                prompt,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2,
            )
            cv2.imshow("saigai pinch calibration", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

    left_open = median(left_samples["open"])
    left_pinched = median(left_samples["pinched"])
    right_open = median(right_samples["open"])
    right_pinched = median(right_samples["pinched"])
    left_press, left_release = calibrated_pinch_thresholds(left_open, left_pinched)
    right_press, right_release = calibrated_pinch_thresholds(right_open, right_pinched)

    values = {}
    if path.exists():
        with path.open() as calibration_file:
            values = json.load(calibration_file)
    values.update(
        {
            "left_press": left_press,
            "left_release": left_release,
            "right_press": right_press,
            "right_release": right_release,
        }
    )
    with path.open("w") as calibration_file:
        json.dump(values, calibration_file)


def clamp_overlay_point(
    point: Tuple[float, float],
    width: int,
    height: int,
) -> Tuple[int, int]:
    return (
        max(0, min(width - 1, int(round(point[0])))),
        max(0, min(height - 1, int(round(point[1])))),
    )


def draw_debug_overlay(
    frame: np.ndarray,
    raw_position: Optional[Tuple[float, float]],
    smoothed_position: Tuple[float, float],
    screen_width: float,
    screen_height: float,
    pinch_ratio: Optional[float],
    press_threshold: float,
    release_threshold: float,
    fps: float,
    latency_ms: float,
    output_rate_hz: float,
    scroll_event=None,
    pinch_history=None,
    pinch_events=None,
    stage_timings=None,
    pinch_rejection: str = "none",
    finger_metrics=None,
    capture_age_ms: float = 0.0,
    fist_ratios=None,
    event_counters=None,
    actual_output_hz: float = 0.0,
    clutch_state: str = "armed",
) -> None:
    height, width = frame.shape[:2]

    def preview_point(position: Tuple[float, float]) -> Tuple[int, int]:
        return clamp_overlay_point(
            (
                round(position[0] / screen_width * width),
                round(position[1] / screen_height * height),
            ),
            width,
            height,
        )

    if raw_position is not None:
        cv2.circle(frame, preview_point(raw_position), 7, (0, 255, 255), 2)
    cv2.circle(frame, preview_point(smoothed_position), 7, (255, 0, 255), 2)
    cv2.putText(
        frame,
        "raw target (yellow) / actual cursor (magenta)",
        (10, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )

    if pinch_ratio is not None:
        bar_x, bar_y, bar_width, bar_height = 10, 95, 250, 18
        scale = max(release_threshold * 1.5, pinch_ratio, 1.0)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (180, 180, 180),
            1,
        )
        for threshold, color in (
            (press_threshold, (0, 0, 255)),
            (release_threshold, (0, 255, 255)),
        ):
            x = int(round(bar_x + min(threshold / scale, 1.0) * bar_width))
            cv2.line(
                frame,
                clamp_overlay_point((x, bar_y), width, height),
                clamp_overlay_point((x, bar_y + bar_height), width, height),
                color,
                2,
            )
        marker_x = int(round(bar_x + min(pinch_ratio / scale, 1.0) * bar_width))
        cv2.circle(
            frame,
            clamp_overlay_point(
                (marker_x, bar_y + bar_height // 2),
                width,
                height,
            ),
            5,
            (255, 255, 255),
            -1,
        )
        cv2.putText(
            frame,
            f"pinch ratio {pinch_ratio:.3f}",
            (10, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

    cv2.putText(
        frame,
        (
            f"FPS {fps:.1f}  latency {latency_ms:.1f} ms  "
            f"capture age {capture_age_ms:.1f} ms  output {output_rate_hz:.0f} Hz"
        ),
        (10, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )
    timings = stage_timings or {}
    cv2.putText(
        frame,
        "stage ms " + " ".join(
            f"{label}={timings.get(name, 0.0):.1f}"
            for name, label in (
                ("capture_age", "age"),
                ("inference", "infer"),
                ("gesture", "gesture"),
                ("drawing", "draw"),
            )
        ),
        (10, 308),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )
    cv2.putText(
        frame,
        f"pinch: {pinch_rejection}",
        (10, 331),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )
    counters = event_counters or {
        "moves": 0,
        "clicks": 0,
        "scrolls": 0,
        "drags": 0,
    }
    cv2.putText(
        frame,
        f"clutch: {clutch_state}",
        (10, 402),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )
    cv2.putText(
        frame,
        (
            f"sent move={counters['moves']} click={counters['clicks']} "
            f"scroll={counters['scrolls']} drag={counters['drags']}  "
            f"output actual={actual_output_hz:.1f} Hz"
        ),
        (10, 378),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )

    if pinch_history:
        graph_x, graph_y, graph_width, graph_height = 260, 95, 300, 90
        cv2.rectangle(
            frame,
            (graph_x, graph_y),
            (graph_x + graph_width, graph_y + graph_height),
            (180, 180, 180),
            1,
        )
        scale = max(release_threshold * 1.5, 1.0)
        points = []
        values = list(pinch_history)
        first_timestamp = values[0][0]
        duration = max(values[-1][0] - first_timestamp, 1e-6)
        for timestamp, ratio in values:
            x = round(
                graph_x
                + (timestamp - first_timestamp) / duration * graph_width
            )
            y = round(graph_y + graph_height - min(ratio / scale, 1.0) * graph_height)
            points.append(clamp_overlay_point((x, y), width, height))
        if len(points) > 1:
            polyline = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [polyline], False, (255, 255, 255), 2)
        for threshold, color in (
            (press_threshold, (0, 0, 255)),
            (release_threshold, (0, 255, 255)),
        ):
            y = round(graph_y + graph_height - min(threshold / scale, 1.0) * graph_height)
            cv2.line(
                frame,
                clamp_overlay_point((graph_x, y), width, height),
                clamp_overlay_point((graph_x + graph_width, y), width, height),
                color,
                1,
            )
        if pinch_events:
            for event_index, (timestamp, label, duration) in enumerate(pinch_events):
                cv2.putText(
                    frame,
                    f"{label} {duration:.0f} ms",
                    (
                        graph_x,
                        graph_y + graph_height + 14 + event_index * 14,
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )

    if finger_metrics is not None:
        cv2.putText(
            frame,
            "fingers " + finger_extension_readout(finger_metrics),
            (10, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
    if fist_ratios is not None:
        cv2.putText(
            frame,
            "fist ratios " + " ".join(
                f"{name[0].upper()}={ratio:.3f}"
                for name, ratio in fist_ratios.items()
            ),
            (10, 355),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

    if scroll_event is not None:
        cv2.putText(
            frame,
            (
                f"scroll pose={scroll_event.active} "
                f"raw={scroll_event.raw_midpoint_delta:+.4f} "
                f"dead={scroll_event.deadzone_delta:+.4f}"
            ),
            (10, 238),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            frame,
            f"scaled={scroll_event.scaled_delta:+.2f} sent={scroll_event.sent_amount}",
            (10, 261),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )


def run_scroll_selftest(log_events: bool = False) -> None:
    controller = Controller(
        live=resolve_live_mode(True),
        log_events=log_events,
    )
    if not controller.is_live:
        return
    origin_x, origin_y, screen_width, screen_height = controller.screen_bounds()
    print("Posting scroll self-test events: down/up every 0.5 seconds")
    started = time.monotonic()
    direction = 1
    while time.monotonic() - started < 5.0:
        controller.scroll(
            direction * 120,
            origin_x + screen_width / 2,
            origin_y + screen_height / 2,
        )
        print("scroll", "down" if direction > 0 else "up")
        time.sleep(0.5)
        direction *= -1


def run_move_selftest(log_events: bool = False) -> None:
    controller = Controller(
        live=resolve_live_mode(True),
        log_events=log_events,
    )
    if not controller.is_live:
        return
    origin_x, origin_y, screen_width, screen_height = controller.screen_bounds()
    start_x = origin_x + screen_width * 0.1
    end_x = origin_x + screen_width * 0.9
    y = origin_y + screen_height / 2
    print("Moving the real cursor across the screen for about 1.2 seconds.")
    for index in range(120):
        x = start_x + (end_x - start_x) * index / 119
        controller.move_mouse(x, y)
        time.sleep(0.01)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="saigai hand gesture webcam viewer")
    parser.add_argument(
        "--live",
        action="store_true",
        help="enable OS cursor and scroll control",
    )
    parser.add_argument(
        "--log-events",
        action="store_true",
        help="log the first 30 Quartz events, then report event rate once per second",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="calibrate the active screen region and exit",
    )
    parser.add_argument(
        "--selftest-scroll",
        action="store_true",
        help="post alternating down/up scroll events for 5 seconds without a camera",
    )
    parser.add_argument(
        "--selftest-move",
        action="store_true",
        help="sweep the real cursor across the screen without opening the camera",
    )
    parser.add_argument(
        "--calibrate-pinch",
        action="store_true",
        help="calibrate left and right pinch thresholds",
    )
    parser.add_argument(
        "--record-landmarks",
        type=Path,
        metavar="FILE",
        help="save timestamped hand landmarks and gesture diagnostics as JSONL",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        metavar="FILE",
        help="replay a landmark JSONL recording offline without camera or OS events",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    replay_path = getattr(args, "replay", None)
    recording_path = getattr(args, "record_landmarks", None)
    if replay_path is not None and recording_path is not None:
        raise SystemExit("--replay and --record-landmarks cannot be used together")
    if replay_path is not None:
        events, counts = replay_landmark_file(replay_path)
        print_replay_timeline(events, counts)
        return
    if args.selftest_scroll:
        run_scroll_selftest(args.log_events)
        return
    if args.selftest_move:
        run_move_selftest(args.log_events)
        return
    controller = Controller(
        live=resolve_live_mode(args.live),
        log_events=args.log_events,
    )
    avfoundation = getattr(cv2, "CAP_AVFOUNDATION", None)
    camera = (
        cv2.VideoCapture(0, avfoundation)
        if avfoundation is not None
        else cv2.VideoCapture(0)
    )
    if not camera.isOpened() and avfoundation is not None:
        camera.release()
        camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, GESTURE_THRESHOLDS.camera_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, GESTURE_THRESHOLDS.camera_height)
    camera.set(cv2.CAP_PROP_FPS, GESTURE_THRESHOLDS.camera_fps)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(
            "Could not open the default webcam.\n"
            "On macOS, grant camera access in System Settings -> Privacy & Security -> Camera "
            "to Terminal or your IDE, then reopen it and run python main.py again."
        )

    tracker = HandTracker(GESTURE_THRESHOLDS.model_complexity)
    screen_origin_x, screen_origin_y, screen_width, screen_height = (
        controller.screen_bounds()
    )
    calibration_path = Path(__file__).resolve().parent / GESTURE_THRESHOLDS.calibration_file
    if args.calibrate:
        try:
            calibrate(camera, tracker, calibration_path)
        finally:
            camera.release()
            tracker.close()
            cv2.destroyAllWindows()
        return
    if args.calibrate_pinch:
        try:
            calibrate_pinch(camera, tracker, calibration_path)
        finally:
            camera.release()
            tracker.close()
            cv2.destroyAllWindows()
        return
    recording_stream = (
        recording_path.open("w", encoding="utf-8")
        if recording_path is not None
        else None
    )
    capture = LatestFrameCapture(camera)
    active_region = load_calibration(calibration_path)
    pinch_calibration = load_pinch_calibration(calibration_path)
    x_filter = OneEuroFilter(
        min_cutoff=GESTURE_THRESHOLDS.one_euro_min_cutoff,
        beta=GESTURE_THRESHOLDS.one_euro_beta,
    )
    y_filter = OneEuroFilter(
        min_cutoff=GESTURE_THRESHOLDS.one_euro_min_cutoff,
        beta=GESTURE_THRESHOLDS.one_euro_beta,
    )
    pinch_filter = OneEuroFilter(
        min_cutoff=GESTURE_THRESHOLDS.pinch_min_cutoff,
        beta=GESTURE_THRESHOLDS.pinch_beta,
    )
    right_filter = OneEuroFilter(
        min_cutoff=GESTURE_THRESHOLDS.pinch_min_cutoff,
        beta=GESTURE_THRESHOLDS.pinch_beta,
    )
    left_ratio_median = RatioMedianFilter(GESTURE_THRESHOLDS.pinch_median_window_ms)
    right_ratio_median = RatioMedianFilter(GESTURE_THRESHOLDS.pinch_median_window_ms)
    interaction = HandInteractionStateMachine(
        left_press=pinch_calibration.get(
            "left_press", GESTURE_THRESHOLDS.pinch_press_threshold
        ),
        left_release=pinch_calibration.get(
            "left_release", GESTURE_THRESHOLDS.pinch_release_threshold
        ),
        right_press=pinch_calibration.get(
            "right_press", GESTURE_THRESHOLDS.right_press_threshold
        ),
        right_release=pinch_calibration.get(
            "right_release", GESTURE_THRESHOLDS.right_release_threshold
        ),
        drag_hold_ms=GESTURE_THRESHOLDS.drag_hold_ms,
        click_max_duration=GESTURE_THRESHOLDS.click_max_duration,
        click_flash_ms=GESTURE_THRESHOLDS.click_flash_ms,
        min_pinch_ms=GESTURE_THRESHOLDS.min_pinch_ms,
        pinch_open_ms=GESTURE_THRESHOLDS.pinch_open_ms,
        fist_guard_ms=GESTURE_THRESHOLDS.fist_guard_ms,
    )
    pose_debounce = PoseDebouncer(
        GESTURE_THRESHOLDS.pose_stable_ms,
        GESTURE_THRESHOLDS.pose_exit_ms,
    )
    point_pose_lock = PointPoseLock(GESTURE_THRESHOLDS.pinch_pose_grace_ms)
    mode_state = ModeStateMachine(
        GESTURE_THRESHOLDS.clutch_hold_ms,
        GESTURE_THRESHOLDS.double_click_ms,
        GESTURE_THRESHOLDS.clutch_rearm_ms,
    )
    scroll = ScrollStateMachine(
        sensitivity=GESTURE_THRESHOLDS.scroll_sensitivity,
        dead_zone=GESTURE_THRESHOLDS.scroll_dead_zone,
        invert=GESTURE_THRESHOLDS.scroll_invert,
        min_cutoff=GESTURE_THRESHOLDS.scroll_min_cutoff,
        beta=GESTURE_THRESHOLDS.scroll_beta,
        extension_threshold=GESTURE_THRESHOLDS.finger_extension_threshold,
    )
    stillness = StillnessLock(
        GESTURE_THRESHOLDS.stillness_threshold,
        GESTURE_THRESHOLDS.stillness_window_ms,
    )
    history = PointerHistory(GESTURE_THRESHOLDS.pointer_history_size)
    event_log = EventLog()
    freeze_until = 0.0
    cursor_position = (
        screen_origin_x + screen_width / 2,
        screen_origin_y + screen_height / 2,
    )
    press_position = cursor_position
    previous_anchor: Optional[Tuple[float, float, float]] = None
    previous_pointer_time: Optional[float] = None
    output = CursorOutput(
        controller,
        cursor_position,
        GESTURE_THRESHOLDS.output_rate_hz,
        GESTURE_THRESHOLDS.output_smoothing_time_constant,
    )
    output.set_enabled(False)
    output_started = output.start()
    print(
        "Saigai startup: "
        f"--live={args.live}, live_enabled={controller.is_live}, "
        f"output_thread_started={output_started and output.running}, "
        "main_display_bounds="
        f"({screen_origin_x}, {screen_origin_y}, "
        f"{screen_width}, {screen_height})"
    )
    debug_overlay = False
    overlay_failed = False
    previous_time = time.perf_counter()
    fps = 0.0
    scroll_event = None
    pinch_ratio = None
    raw_position = None
    pinch_history: deque[tuple[float, float]] = deque()
    pinch_events: deque[tuple[float, str, float]] = deque(maxlen=8)
    pinch_press_timestamp: Optional[float] = None
    last_capture_sequence = 0

    capture.start()
    try:
        while True:
            frame_started = time.perf_counter()
            newest = capture.latest(last_capture_sequence)
            if newest is None:
                time.sleep(0.001)
                continue
            frame, grabbed_at, last_capture_sequence = newest
            capture_age_ms = (time.perf_counter() - grabbed_at) * 1000.0

            frame = cv2.flip(frame, 1)
            timestamp_ms = int(time.perf_counter() * 1000)
            inference_started = time.perf_counter()
            inference_frame = cv2.resize(
                frame,
                (
                    GESTURE_THRESHOLDS.inference_width,
                    GESTURE_THRESHOLDS.inference_height,
                ),
                interpolation=cv2.INTER_AREA,
            )
            hands = tracker.process(inference_frame, timestamp_ms)
            inference_ms = (time.perf_counter() - inference_started) * 1000.0
            drawing_started = time.perf_counter()
            draw_landmarks(frame, hands)

            gesture_ms = 0.0
            pinch_rejection = "none"
            finger_metrics = None
            fist_ratios = None
            if hands:
                gesture_started = time.perf_counter()
                anchor = get_pointer_anchor(
                    hands[0],
                    GESTURE_THRESHOLDS.pointer_anchor,
                    GESTURE_THRESHOLDS.palm_anchor_mcp_weight,
                )
                timestamp_seconds = timestamp_ms / 1000.0
                raw_left_ratio = left_ratio_median.update(
                    normalized_pinch_distance(hands[0]), timestamp_seconds
                )
                raw_right_ratio = right_ratio_median.update(
                    normalized_thumb_middle_distance(hands[0]), timestamp_seconds
                )
                pinch_ratio = pinch_filter(raw_left_ratio, timestamp_seconds)
                right_ratio = right_filter(raw_right_ratio, timestamp_seconds)
                finger_metrics = finger_extension_metrics(
                    hands[0],
                    GESTURE_THRESHOLDS.finger_extension_threshold,
                )
                fist_ratios = fist_tip_palm_ratios(hands[0])
                fist_detected = is_fist_pose(
                    hands[0],
                    GESTURE_THRESHOLDS.fist_tip_palm_ratio,
                )
                current_pose = classify_hand_pose(
                    hands[0],
                    GESTURE_THRESHOLDS.finger_extension_threshold,
                    pinch_active=pinch_ratio
                    <= interaction.left_press,
                    finger_metrics=finger_metrics,
                    fist_tip_palm_ratio=GESTURE_THRESHOLDS.fist_tip_palm_ratio,
                )
                current_mode_is_point = (
                    pose_debounce.active == "POINT" or mode_state.mode == "POINT"
                )
                point_locked = point_pose_lock.update(
                    current_pose,
                    pinch_ratio,
                    interaction.left_press,
                    interaction.left_release,
                    timestamp_seconds,
                    current_mode_is_point,
                )
                if fist_detected:
                    active_pose = "FIST"
                    pose_debounce.force("FIST")
                elif pinch_ratio <= interaction.left_press and current_pose == "POINT":
                    active_pose = "POINT"
                    pose_debounce.force("POINT")
                elif point_locked and current_mode_is_point:
                    active_pose = "POINT"
                else:
                    active_pose = pose_debounce.update(
                        current_pose,
                        timestamp_seconds,
                    )
                mode_event = mode_state.update_pose(active_pose, timestamp_seconds)
                if mode_event.drag_started:
                    output.set_dragging(True)
                    controller.mouse_down(*cursor_position)
                    event_log.add(timestamp_seconds, "DRAG START")
                if mode_event.drag_ended:
                    output.set_dragging(False)
                    controller.mouse_up(*cursor_position)
                    event_log.add(timestamp_seconds, "DRAG END")
                pinch_history.append((timestamp_seconds, pinch_ratio))
                pinch_allowed = pinch_input_allowed(
                    mode_event.mode,
                    mode_event.paused,
                    hand_present=True,
                ) and not fist_detected
                index_not_tucked = (
                    fist_ratios["index"]
                    > GESTURE_THRESHOLDS.fist_tip_palm_ratio
                )
                if fist_detected:
                    interaction_event = interaction.cancel_for_fist(
                        timestamp_seconds
                    )
                elif interaction.mode == "left" and not index_not_tucked:
                    interaction_event = interaction.cancel_for_fist(
                        timestamp_seconds
                    )
                    pinch_allowed = False
                elif pinch_allowed:
                    interaction_event = interaction.update(
                        pinch_ratio,
                        right_ratio,
                        timestamp_seconds,
                        left_enabled=index_not_tucked,
                    )
                else:
                    interaction.reset(timestamp_seconds)
                    interaction_event = InteractionEvent(state="READY")
                pinch_rejection = format_pinch_rejection(
                    interaction_event,
                    GESTURE_THRESHOLDS.min_pinch_ms,
                )
                if interaction_event.cancelled:
                    pinch_press_timestamp = None
                elif pinch_rejection == "none" and not pinch_allowed and (
                    pinch_ratio <= interaction.left_press
                    or right_ratio <= interaction.right_press
                ):
                    pinch_rejection = f"blocked: pose={active_pose or 'UNKNOWN'}"
                if interaction_event.left_pressed or interaction_event.right_pressed:
                    pinch_press_timestamp = timestamp_seconds
                    pinch_events.append(
                        (timestamp_seconds, "PRESS", 0.0)
                    )
                if (
                    interaction_event.left_released
                    or interaction_event.right_released
                ):
                    duration = (
                        (timestamp_seconds - pinch_press_timestamp) * 1000.0
                        if pinch_press_timestamp is not None
                        else 0.0
                    )
                    pinch_events.append(
                        (timestamp_seconds, "RELEASE", duration)
                    )
                    pinch_press_timestamp = None
                scroll_event = scroll.update(
                    hands[0],
                    timestamp_seconds,
                    pinch_active=(mode_event.mode != "SCROLL"),
                ) if mode_event.mode == "SCROLL" else scroll.update(
                    None,
                    timestamp_seconds,
                    pinch_active=True,
                )

                if GESTURE_THRESHOLDS.pointer_mode == "relative":
                    if previous_anchor is None or previous_pointer_time is None:
                        raw_position = cursor_position
                    else:
                        delta = relative_pointer_delta(
                            previous_anchor,
                            anchor,
                            timestamp_seconds - previous_pointer_time,
                            screen_width,
                            screen_height,
                            GESTURE_THRESHOLDS.pointer_gain,
                            GESTURE_THRESHOLDS.pointer_acceleration,
                            GESTURE_THRESHOLDS.pointer_speed_reference,
                            GESTURE_THRESHOLDS.invert_x,
                            GESTURE_THRESHOLDS.invert_y,
                        )
                        raw_position = clamp_pointer(
                            (cursor_position[0] + delta[0], cursor_position[1] + delta[1]),
                            screen_width,
                            screen_height,
                            (screen_origin_x, screen_origin_y),
                        )
                elif GESTURE_THRESHOLDS.pointer_mode == "absolute":
                    raw_position = map_pointer_to_screen(
                        anchor,
                        frame.shape[1],
                        frame.shape[0],
                        screen_width,
                        screen_height,
                        GESTURE_THRESHOLDS.active_region_margin,
                        active_region,
                        GESTURE_THRESHOLDS.invert_x,
                        GESTURE_THRESHOLDS.invert_y,
                        (screen_origin_x, screen_origin_y),
                    )
                else:
                    raise ValueError("pointer_mode must be 'absolute' or 'relative'")
                if mode_event.mode == "THREE":
                    centroid = (
                        sum(hands[0][index][0] for index in (8, 12, 16)) / 3.0,
                        sum(hands[0][index][1] for index in (8, 12, 16)) / 3.0,
                        sum(hands[0][index][2] for index in (8, 12, 16)) / 3.0,
                    )
                    raw_position = map_pointer_to_screen(
                        centroid,
                        frame.shape[1],
                        frame.shape[0],
                        screen_width,
                        screen_height,
                        GESTURE_THRESHOLDS.active_region_margin,
                        active_region,
                        GESTURE_THRESHOLDS.invert_x,
                        GESTURE_THRESHOLDS.invert_y,
                        (screen_origin_x, screen_origin_y),
                    )
                pinch_active_now = interaction.mode is not None
                pointer_pose = "PINCH" if pinch_active_now else active_pose
                pointer_pose_enabled = pointer_pose in GESTURE_THRESHOLDS.pointer_poses
                previous_anchor = anchor
                previous_pointer_time = timestamp_seconds
                if (
                    pointer_pose_enabled
                    and not pinch_active_now
                    and not mode_event.paused
                    and mode_event.mode not in ("SCROLL", "THREE")
                ):
                    history.add(raw_position, timestamp_seconds)
                is_still = stillness.update(anchor, timestamp_seconds)

                if interaction_event.left_pressed or interaction_event.right_pressed:
                    freeze_until = (
                        timestamp_seconds
                        + GESTURE_THRESHOLDS.pinch_freeze_ms / 1000.0
                    )
                    press_position = history.latch(
                        timestamp_seconds,
                        GESTURE_THRESHOLDS.latch_ms,
                    ) or cursor_position
                    cursor_position = press_position
                    output.set_enabled(True)
                    output.set_dragging(False)
                    output.set_target(press_position)
                elif interaction_event.right_clicked:
                    event_log.add(timestamp_seconds, "RIGHT CLICK")
                    if controller.is_live:
                        controller.right_click(*press_position)
                elif interaction_event.left_released:
                    output.set_dragging(False)
                    if interaction_event.left_clicked:
                        event_log.add(timestamp_seconds, "CLICK")
                        if controller.is_live:
                            controller.move_mouse(*press_position)
                            click_count = mode_state.left_click(timestamp_seconds)
                            controller.left_click(
                                *press_position,
                                click_count=click_count,
                            )
                            if click_count == 2:
                                event_log.add(timestamp_seconds, "DOUBLE CLICK")

                if mode_event.paused:
                    output.set_enabled(False)
                    output.set_dragging(False)
                elif mode_event.mode == "THREE":
                    cursor_x = x_filter(raw_position[0], timestamp_seconds)
                    cursor_y = y_filter(raw_position[1], timestamp_seconds)
                    cursor_position = (cursor_x, cursor_y)
                    output.set_enabled(True)
                    output.set_dragging(True)
                    output.set_target(cursor_position)
                elif mode_event.mode == "SCROLL" and scroll_event.active:
                    output.set_enabled(False)
                    if scroll_event.sent_amount:
                        controller.scroll(
                            scroll_event.sent_amount,
                            cursor_position[0],
                            cursor_position[1],
                        )
                        event_log.add(timestamp_seconds, "SCROLL")
                elif interaction.mode is not None:
                    output.set_enabled(True)
                    output.set_target(press_position)
                elif not pointer_pose_enabled:
                    output.set_enabled(False)
                elif timestamp_seconds < freeze_until:
                    pass
                elif is_still:
                    output.set_enabled(True)
                else:
                    cursor_x = x_filter(raw_position[0], timestamp_seconds)
                    cursor_y = y_filter(raw_position[1], timestamp_seconds)
                    cursor_position = (cursor_x, cursor_y)
                    output.set_enabled(True)
                    output.set_target(cursor_position)

                pose_to_display = displayed_pose(current_pose, pinch_active_now)
                mode_to_display = "PINCH" if pinch_active_now else mode_state.mode
                interaction_to_display = (
                    f"SCROLL {scroll_event.delta:+.1f}"
                    if mode_event.mode == "SCROLL" and scroll_event.active
                    else interaction_event.state
                )
                gesture_ms = (time.perf_counter() - gesture_started) * 1000.0
            else:
                previous_anchor = None
                previous_pointer_time = None
                pose_debounce.reset()
                point_pose_lock.reset()
                interaction_event = interaction.reset(timestamp_ms / 1000.0)
                mode_event = mode_state.hand_lost(timestamp_ms / 1000.0)
                if mode_event.drag_ended:
                    output.set_dragging(False)
                    controller.mouse_up(*cursor_position)
                    event_log.add(timestamp_ms / 1000.0, "DRAG END")
                scroll_event = scroll.update(None, timestamp_ms / 1000.0)
                if interaction_event.drag_ended:
                    output.set_dragging(False)
                    controller.mouse_up(*press_position)
                    event_log.add(timestamp_ms / 1000.0, "DRAG END")
                pose_to_display = "NO HAND"
                mode_to_display = mode_state.mode
                interaction_to_display = interaction.state

            if recording_stream is not None:
                recorded_states = {
                    "pose": pose_to_display,
                    "mode": mode_to_display,
                    "pinch_ratio": pinch_ratio if hands else None,
                    "press_threshold": interaction.left_press,
                    "release_threshold": interaction.left_release,
                    "right_pinch_ratio": right_ratio if hands else None,
                    "right_press_threshold": interaction.right_press,
                    "right_release_threshold": interaction.right_release,
                    "fist_ratios": fist_ratios,
                    "clutch_state": mode_state.clutch_state,
                    "blocked_reason": pinch_rejection,
                }
                write_landmark_frame(
                    recording_stream,
                    timestamp_ms / 1000.0,
                    hands[0] if hands else None,
                    recorded_states,
                )

            frame_timestamp = timestamp_ms / 1000.0
            while pinch_history and frame_timestamp - pinch_history[0][0] > 3.0:
                pinch_history.popleft()
            draw_status_overlay(
                frame,
                pose_to_display,
                mode_to_display,
                interaction_to_display,
                mode_state.paused,
                bool(hands),
                mode_event.clutch_progress,
                mode_state.clutch_state,
            )
            draw_live_badge(
                frame,
                controller.is_live,
                top=52 if mode_state.paused else 10,
            )
            drawing_ms = (time.perf_counter() - drawing_started) * 1000.0

            current_time = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(current_time - previous_time, 1e-6))
            previous_time = current_time
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            if debug_overlay:
                actual_position = (
                    output.actual_position if controller.is_live else cursor_position
                )
                try:
                    draw_debug_overlay(
                        frame,
                        raw_position if hands else None,
                        actual_position,
                        screen_width,
                        screen_height,
                        pinch_ratio if hands else None,
                        interaction.left_press,
                        interaction.left_release,
                        fps,
                        (time.perf_counter() - frame_started) * 1000.0,
                        GESTURE_THRESHOLDS.output_rate_hz
                        if controller.is_live
                        else 0.0,
                        scroll_event,
                        pinch_history,
                        pinch_events,
                        {
                            "capture_age": capture_age_ms,
                            "inference": inference_ms,
                            "gesture": gesture_ms,
                            "drawing": drawing_ms,
                        },
                        pinch_rejection,
                        finger_metrics,
                        capture_age_ms,
                        fist_ratios,
                        controller.event_counters.snapshot(),
                        output.actual_hz,
                        mode_state.clutch_state,
                    )
                except Exception as exc:
                    print(
                        f"Debug overlay disabled after drawing error: {exc}",
                        file=sys.stderr,
                    )
                    debug_overlay = False
                    overlay_failed = True

            if mode_state.paused:
                draw_paused_banner(frame)
            event_log.draw(frame)
            cv2.imshow("saigai", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d") and not overlay_failed:
                debug_overlay = not debug_overlay
    except KeyboardInterrupt:
        pass
    finally:
        capture.stop()
        camera.release()
        tracker.close()
        output.stop()
        if recording_stream is not None:
            recording_stream.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
