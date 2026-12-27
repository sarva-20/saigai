"""Landmark-only recording and offline gesture replay."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Optional, Sequence

from config import GESTURE_THRESHOLDS
from gestures import (
    HandInteractionStateMachine,
    ModeStateMachine,
    OneEuroFilter,
    PointPoseLock,
    PoseDebouncer,
    RatioMedianFilter,
    ScrollStateMachine,
    classify_hand_pose,
    fist_tip_palm_ratios,
    finger_extension_metrics,
    is_fist_pose,
    normalized_pinch_distance,
    normalized_thumb_middle_distance,
    pinch_input_allowed,
)


@dataclass(frozen=True)
class RecordedFrame:
    timestamp: float
    hand_present: bool
    landmarks: Optional[list[list[float]]]
    states: dict


def write_landmark_frame(
    stream: IO[str],
    timestamp: float,
    landmarks: Optional[Sequence[Sequence[float]]],
    states: dict,
) -> None:
    if landmarks is not None and (
        len(landmarks) != 21 or any(len(point) < 3 for point in landmarks)
    ):
        raise ValueError("a recorded hand must contain 21 xyz landmarks")
    normalized = (
        None
        if landmarks is None
        else [[float(value) for value in point[:3]] for point in landmarks]
    )
    entry = {
        "timestamp": float(timestamp),
        "hand_present": normalized is not None,
        "landmarks": normalized,
        "states": states,
    }
    stream.write(json.dumps(entry, separators=(",", ":")) + "\n")
    stream.flush()


def read_landmark_recording(path: Path) -> list[RecordedFrame]:
    frames = []
    previous_timestamp: Optional[float] = None
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                timestamp = float(item["timestamp"])
                hand_present = bool(item["hand_present"])
                landmarks = item.get("landmarks")
                states = item.get("states", {})
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid landmark recording at line {line_number}: {exc}"
                ) from exc
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError(
                    f"Recording timestamps go backwards at line {line_number}"
                )
            if hand_present:
                if (
                    not isinstance(landmarks, list)
                    or len(landmarks) != 21
                    or any(
                        not isinstance(point, list) or len(point) != 3
                        for point in landmarks
                    )
                ):
                    raise ValueError(
                        f"Expected 21 xyz landmarks at line {line_number}"
                    )
            elif landmarks is not None:
                raise ValueError(
                    f"Handless frame must have null landmarks at line {line_number}"
                )
            frames.append(
                RecordedFrame(
                    timestamp,
                    hand_present,
                    landmarks,
                    states if isinstance(states, dict) else {},
                )
            )
            previous_timestamp = timestamp
    return frames


class ReplayClock:
    def __init__(self) -> None:
        self.timestamp: Optional[float] = None

    def advance(self, timestamp: float) -> float:
        if self.timestamp is not None and timestamp < self.timestamp:
            raise ValueError("replay clock cannot move backwards")
        self.timestamp = timestamp
        return timestamp


class LandmarkReplay:
    """Replay the pose/pinch/clutch state machines against recorded time."""

    def __init__(self, first_states: Optional[dict] = None) -> None:
        states = first_states or {}
        self.left_press = float(
            states.get("press_threshold", GESTURE_THRESHOLDS.pinch_press_threshold)
        )
        self.left_release = float(
            states.get("release_threshold", GESTURE_THRESHOLDS.pinch_release_threshold)
        )
        self.right_press = float(
            states.get("right_press_threshold", GESTURE_THRESHOLDS.right_press_threshold)
        )
        self.right_release = float(
            states.get(
                "right_release_threshold",
                GESTURE_THRESHOLDS.right_release_threshold,
            )
        )
        self.left_median = RatioMedianFilter(
            GESTURE_THRESHOLDS.pinch_median_window_ms
        )
        self.right_median = RatioMedianFilter(
            GESTURE_THRESHOLDS.pinch_median_window_ms
        )
        self.left_filter = OneEuroFilter(
            GESTURE_THRESHOLDS.pinch_min_cutoff,
            GESTURE_THRESHOLDS.pinch_beta,
        )
        self.right_filter = OneEuroFilter(
            GESTURE_THRESHOLDS.pinch_min_cutoff,
            GESTURE_THRESHOLDS.pinch_beta,
        )
        self.interaction = HandInteractionStateMachine(
            self.left_press,
            self.left_release,
            self.right_press,
            self.right_release,
            drag_hold_ms=GESTURE_THRESHOLDS.drag_hold_ms,
            click_max_duration=GESTURE_THRESHOLDS.click_max_duration,
            click_flash_ms=GESTURE_THRESHOLDS.click_flash_ms,
            min_pinch_ms=GESTURE_THRESHOLDS.min_pinch_ms,
            pinch_open_ms=GESTURE_THRESHOLDS.pinch_open_ms,
            fist_guard_ms=GESTURE_THRESHOLDS.fist_guard_ms,
        )
        self.pose_debounce = PoseDebouncer(
            GESTURE_THRESHOLDS.pose_stable_ms,
            GESTURE_THRESHOLDS.pose_exit_ms,
        )
        self.point_lock = PointPoseLock(GESTURE_THRESHOLDS.pinch_pose_grace_ms)
        self.mode = ModeStateMachine(
            GESTURE_THRESHOLDS.clutch_hold_ms,
            GESTURE_THRESHOLDS.double_click_ms,
            GESTURE_THRESHOLDS.clutch_rearm_ms,
        )
        self.scroll = ScrollStateMachine(
            sensitivity=GESTURE_THRESHOLDS.scroll_sensitivity,
            dead_zone=GESTURE_THRESHOLDS.scroll_dead_zone,
            invert=GESTURE_THRESHOLDS.scroll_invert,
            min_cutoff=GESTURE_THRESHOLDS.scroll_min_cutoff,
            beta=GESTURE_THRESHOLDS.scroll_beta,
            extension_threshold=GESTURE_THRESHOLDS.finger_extension_threshold,
        )
        self.previous_pose = "NO HAND"
        self.clock = ReplayClock()
        self.events: list[tuple[float, str, str]] = []
        self.counts = {
            "clicks": 0,
            "double_clicks": 0,
            "right_clicks": 0,
            "scrolls": 0,
            "pauses": 0,
            "resumes": 0,
            "pose_changes": 0,
            "blocked": 0,
        }

    def process(self, frame: RecordedFrame) -> None:
        timestamp = self.clock.advance(frame.timestamp)
        if not frame.hand_present:
            self.pose_debounce.reset()
            self.point_lock.reset()
            self.interaction.reset(timestamp)
            self.mode.hand_lost(timestamp)
            self.scroll.update(None, timestamp)
            self._emit_pose(timestamp, "NO HAND")
            return

        landmarks = frame.landmarks
        if landmarks is None:
            raise ValueError("hand-present frame has no landmarks")

        raw_left = self.left_median.update(
            normalized_pinch_distance(landmarks), timestamp
        )
        raw_right = self.right_median.update(
            normalized_thumb_middle_distance(landmarks), timestamp
        )
        left_ratio = self.left_filter(raw_left, timestamp)
        right_ratio = self.right_filter(raw_right, timestamp)
        finger_metrics = finger_extension_metrics(
            landmarks,
            GESTURE_THRESHOLDS.finger_extension_threshold,
        )
        fist_ratios = fist_tip_palm_ratios(landmarks)
        fist_detected = is_fist_pose(
            landmarks,
            GESTURE_THRESHOLDS.fist_tip_palm_ratio,
        )
        current_pose = classify_hand_pose(
            landmarks,
            GESTURE_THRESHOLDS.finger_extension_threshold,
            pinch_active=left_ratio <= self.interaction.left_press,
            finger_metrics=finger_metrics,
            fist_tip_palm_ratio=GESTURE_THRESHOLDS.fist_tip_palm_ratio,
        )
        was_point = (
            self.pose_debounce.active == "POINT" or self.mode.mode == "POINT"
        )
        point_locked = self.point_lock.update(
            current_pose,
            left_ratio,
            self.interaction.left_press,
            self.interaction.left_release,
            timestamp,
            was_point,
        )
        if fist_detected:
            active_pose = "FIST"
            self.pose_debounce.force("FIST")
        elif left_ratio <= self.interaction.left_press and current_pose == "POINT":
            active_pose = "POINT"
            self.pose_debounce.force("POINT")
        elif point_locked and was_point:
            active_pose = "POINT"
        else:
            active_pose = self.pose_debounce.update(current_pose, timestamp)
        mode_event = self.mode.update_pose(active_pose, timestamp)
        self._emit_pose(timestamp, active_pose or "UNKNOWN")

        pinch_allowed = pinch_input_allowed(
            mode_event.mode,
            mode_event.paused,
            hand_present=True,
        ) and not fist_detected
        index_not_tucked = (
            fist_ratios["index"] > GESTURE_THRESHOLDS.fist_tip_palm_ratio
        )
        if fist_detected or (
            self.interaction.mode == "left" and not index_not_tucked
        ):
            interaction_event = self.interaction.cancel_for_fist(timestamp)
        elif pinch_allowed:
            interaction_event = self.interaction.update(
                left_ratio,
                right_ratio,
                timestamp,
                left_enabled=index_not_tucked,
            )
        else:
            self.interaction.reset(timestamp)
            interaction_event = None

        if interaction_event is not None and interaction_event.cancelled:
            self._emit(timestamp, "blocked", "blocked: FIST")
        elif (
            not pinch_allowed
            and (
                left_ratio <= self.interaction.left_press
                or right_ratio <= self.interaction.right_press
            )
        ):
            self._emit(timestamp, "blocked", f"blocked: pose={active_pose or 'UNKNOWN'}")

        if interaction_event is not None:
            if interaction_event.left_clicked:
                click_count = self.mode.left_click(timestamp)
                if click_count == 2:
                    self.counts["double_clicks"] += 1
                    self._emit(timestamp, "double click", "DOUBLE CLICK")
                else:
                    self.counts["clicks"] += 1
                    self._emit(timestamp, "click", "CLICK")
            if interaction_event.right_clicked:
                self.counts["right_clicks"] += 1
                self._emit(timestamp, "right click", "RIGHT CLICK")

        scroll_event = self.scroll.update(
            landmarks,
            timestamp,
            pinch_active=mode_event.mode != "SCROLL",
        ) if mode_event.mode == "SCROLL" else self.scroll.update(
            None,
            timestamp,
            pinch_active=True,
        )
        if scroll_event.sent_amount:
            self.counts["scrolls"] += 1
            self._emit(timestamp, "scroll", f"SCROLL {scroll_event.sent_amount:+d}")

        if mode_event.clutch_toggled:
            if mode_event.paused:
                self.counts["pauses"] += 1
                self._emit(timestamp, "pause", "PAUSED")
            else:
                self.counts["resumes"] += 1
                self._emit(timestamp, "resume", "RESUMED")

    def _emit_pose(self, timestamp: float, pose: str) -> None:
        if pose != self.previous_pose:
            self.counts["pose_changes"] += 1
            self._emit(timestamp, "pose", f"POSE {pose}")
            self.previous_pose = pose

    def _emit(self, timestamp: float, category: str, label: str) -> None:
        if category == "blocked":
            self.counts["blocked"] += 1
        self.events.append((timestamp, category, label))


def replay_landmark_file(path: Path) -> tuple[list[tuple[float, str, str]], dict[str, int]]:
    frames = read_landmark_recording(path)
    pipeline = LandmarkReplay(frames[0].states if frames else {})
    for frame in frames:
        pipeline.process(frame)
    return pipeline.events, pipeline.counts.copy()


def print_replay_timeline(
    events: Sequence[tuple[float, str, str]],
    counts: dict[str, int],
    output=print,
) -> None:
    for timestamp, _, label in events:
        output(f"{timestamp:.3f}s  {label}")
    output(
        "Summary: "
        + " ".join(f"{name}={count}" for name, count in counts.items())
    )
