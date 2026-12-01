import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from statistics import median
from typing import Optional, Tuple

import cv2
import numpy as np

from controller import Controller, CursorOutput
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
    finger_extension_states,
    get_pointer_anchor,
    map_pointer_to_screen,
    normalized_pinch_distance,
    normalized_thumb_middle_distance,
    relative_pointer_delta,
)
from tracker import HandTracker, draw_landmarks


def read_latest_frame(camera: cv2.VideoCapture) -> Tuple[bool, Optional[np.ndarray]]:
    """Use a one-frame capture buffer so inference never processes stale frames."""
    if not camera.grab():
        return False, None
    return camera.retrieve()


def clamp_pointer(
    position: Tuple[float, float],
    screen_width: float,
    screen_height: float,
) -> Tuple[float, float]:
    return (
        max(0.0, min(screen_width - 1.0, position[0])),
        max(0.0, min(screen_height - 1.0, position[1])),
    )


def draw_status_overlay(
    frame: np.ndarray,
    pose: str,
    mode: str,
    interaction_state: str,
    paused: bool,
    has_hand: bool,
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
    x1, y1 = 8, 34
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
        f"FPS {fps:.1f}  latency {latency_ms:.1f} ms  output {output_rate_hz:.0f} Hz",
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
            f"{name}={timings.get(name, 0.0):.1f}"
            for name in ("capture", "inference", "gesture", "drawing")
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

    if scroll_event is not None:
        fingers = scroll_event.finger_states or {}
        cv2.putText(
            frame,
            "finger " + " ".join(
                f"{name[:1].upper()}={'T' if fingers.get(name, False) else 'C'}"
                for name in ("index", "middle", "ring", "pinky")
            ),
            (10, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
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


def run_scroll_selftest() -> None:
    controller = Controller(live=True)
    screen_width, screen_height = controller.screen_size()
    print("Posting scroll self-test events: down/up every 0.5 seconds")
    started = time.monotonic()
    direction = 1
    while time.monotonic() - started < 5.0:
        controller.scroll(direction * 120, screen_width / 2, screen_height / 2)
        print("scroll", "down" if direction > 0 else "up")
        time.sleep(0.5)
        direction *= -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="saigai hand gesture webcam viewer")
    parser.add_argument(
        "--live",
        action="store_true",
        help="enable OS cursor and scroll control",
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
        "--calibrate-pinch",
        action="store_true",
        help="calibrate left and right pinch thresholds",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.selftest_scroll:
        run_scroll_selftest()
        return
    controller = Controller(live=args.live)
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
    screen_width, screen_height = controller.screen_size()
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
    )
    pose_debounce = PoseDebouncer(
        GESTURE_THRESHOLDS.pose_stable_ms,
        GESTURE_THRESHOLDS.pose_exit_ms,
    )
    point_pose_lock = PointPoseLock(GESTURE_THRESHOLDS.pinch_pose_grace_ms)
    mode_state = ModeStateMachine(
        GESTURE_THRESHOLDS.clutch_hold_ms,
        GESTURE_THRESHOLDS.double_click_ms,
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
    cursor_position = (screen_width / 2, screen_height / 2)
    press_position = cursor_position
    previous_anchor: Optional[Tuple[float, float, float]] = None
    previous_pointer_time: Optional[float] = None
    output = CursorOutput(
        controller,
        cursor_position,
        GESTURE_THRESHOLDS.output_rate_hz,
        GESTURE_THRESHOLDS.output_smoothing_time_constant,
    )
    output.start()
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

    try:
        while True:
            frame_started = time.perf_counter()
            capture_started = time.perf_counter()
            success, frame = read_latest_frame(camera)
            capture_ms = (time.perf_counter() - capture_started) * 1000.0
            if not success or frame is None:
                continue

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
                current_pose = classify_hand_pose(
                    hands[0],
                    GESTURE_THRESHOLDS.finger_extension_threshold,
                    pinch_active=pinch_ratio
                    <= interaction.left_press,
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
                if pinch_ratio <= interaction.left_press and current_pose == "POINT":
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
                if mode_event.mode == "POINT":
                    interaction_event = interaction.update(
                        pinch_ratio,
                        right_ratio,
                        timestamp_seconds,
                    )
                else:
                    interaction.reset()
                    interaction_event = InteractionEvent(state="READY")
                if mode_event.mode != "POINT" and (
                    pinch_ratio <= interaction.left_press
                    or right_ratio <= interaction.right_press
                ):
                    pinch_rejection = f"blocked: pose={active_pose or 'UNKNOWN'}"
                elif interaction_event.state == "PINCHING":
                    pinch_rejection = "pinch active"
                elif interaction_event.left_released and not interaction_event.left_clicked:
                    held_ms = interaction.press_releases[-1][0]
                    pinch_rejection = (
                        f"too short: {held_ms:.0f} ms"
                        if held_ms < GESTURE_THRESHOLDS.min_pinch_ms
                        else "window exceeded"
                    )
                if interaction_event.left_pressed or interaction_event.right_pressed:
                    pinch_press_timestamp = timestamp_seconds
                    pinch_events.append(
                        (timestamp_seconds, "PRESS", 0.0)
                    )
                if interaction_event.left_released or interaction_event.right_clicked:
                    duration = (
                        (timestamp_seconds - pinch_press_timestamp) * 1000.0
                        if pinch_press_timestamp is not None
                        else 0.0
                    )
                    pinch_events.append(
                        (timestamp_seconds, "RELEASE", duration)
                    )
                    pinch_press_timestamp = None
                pinch_event = interaction_event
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
                    )
                previous_anchor = anchor
                previous_pointer_time = timestamp_seconds
                history.add(raw_position, timestamp_seconds)
                is_still = stillness.update(anchor, timestamp_seconds)

                if interaction_event.left_pressed:
                    freeze_until = (
                        timestamp_seconds
                        + GESTURE_THRESHOLDS.pinch_freeze_ms / 1000.0
                    )
                    press_position = history.latch(
                        timestamp_seconds,
                        GESTURE_THRESHOLDS.latch_ms,
                    ) or cursor_position
                    output.set_enabled(True)
                    output.set_dragging(False)
                    output.set_target(press_position)
                elif interaction_event.right_pressed:
                    press_position = history.latch(
                        timestamp_seconds,
                        GESTURE_THRESHOLDS.latch_ms,
                    ) or cursor_position
                elif interaction_event.left_released:
                    output.set_dragging(False)
                    if interaction_event.left_clicked:
                        event_log.add(timestamp_seconds, "CLICK")
                        if args.live:
                            controller.move_mouse(*press_position)
                            click_count = mode_state.left_click(timestamp_seconds)
                            controller.left_click(
                                *press_position,
                                click_count=click_count,
                            )
                            if click_count == 2:
                                event_log.add(timestamp_seconds, "DOUBLE CLICK")
                elif interaction_event.right_clicked:
                    event_log.add(timestamp_seconds, "RIGHT CLICK")
                    controller.right_click(*press_position)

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
                elif mode_event.mode != "POINT":
                    pass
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

                pose_to_display = active_pose or "UNKNOWN"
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
                interaction_event = interaction.reset()
                mode_event = mode_state.hand_lost()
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
                interaction_to_display = interaction.state

            frame_timestamp = timestamp_ms / 1000.0
            while pinch_history and frame_timestamp - pinch_history[0][0] > 3.0:
                pinch_history.popleft()
            draw_status_overlay(
                frame,
                pose_to_display,
                mode_state.mode,
                interaction_to_display,
                mode_state.paused,
                bool(hands),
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
                    output.actual_position if args.live else cursor_position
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
                        GESTURE_THRESHOLDS.output_rate_hz if args.live else 0.0,
                        scroll_event,
                        pinch_history,
                        pinch_events,
                        {
                            "capture": capture_ms,
                            "inference": inference_ms,
                            "gesture": gesture_ms,
                            "drawing": drawing_ms,
                        },
                        pinch_rejection,
                    )
                except Exception as exc:
                    print(
                        f"Debug overlay disabled after drawing error: {exc}",
                        file=sys.stderr,
                    )
                    debug_overlay = False
                    overlay_failed = True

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
        camera.release()
        tracker.close()
        output.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
