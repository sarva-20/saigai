import sys
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import main
from controller import Controller
from gestures import classify_hand_pose


def point_hand(shift_x: float = 0.0, pinch: bool = False) -> list[list[float]]:
    hand = [[0.0, 0.0, 0.0] for _ in range(21)]
    fixed_points = {
        0: (0.50, 0.75),
        3: (0.25, 0.58),
        5: (0.39, 0.55),
        6: (0.37, 0.42),
        8: (0.30, 0.20),
        9: (0.50, 0.50),
        10: (0.51, 0.45),
        12: (0.53, 0.60),
        13: (0.60, 0.55),
        14: (0.61, 0.45),
        16: (0.53, 0.60),
        17: (0.68, 0.58),
        18: (0.66, 0.45),
        20: (0.53, 0.60),
        4: (0.30, 0.20) if pinch else (0.08, 0.48),
    }
    for index, (x, y) in fixed_points.items():
        hand[index] = [x + shift_x, y, 0.0]
    return hand


def scroll_hand(offset_y: float = 0.0) -> list[list[float]]:
    hand = point_hand()
    hand[8] = [0.30, 0.20 + offset_y, 0.0]
    hand[6] = [0.37, 0.42 + offset_y, 0.0]
    hand[12] = [0.53, 0.20 + offset_y, 0.0]
    hand[10] = [0.51, 0.42 + offset_y, 0.0]
    return hand


def open_hand() -> list[list[float]]:
    hand = point_hand()
    for pip, tip in ((10, 12), (14, 16), (18, 20)):
        hand[pip] = [hand[pip][0], 0.42, 0.0]
        hand[tip] = [hand[tip][0], 0.20, 0.0]
    hand[4] = [0.08, 0.35, 0.0]
    return hand


def fist_hand() -> list[list[float]]:
    hand = point_hand()
    for tip in (8, 12, 16, 20):
        hand[tip] = [0.50, 0.53, 0.0]
    hand[4] = [0.52, 0.53, 0.0]
    return hand


class FakeCamera:
    def isOpened(self) -> bool:
        return True

    def set(self, *_args) -> None:
        pass

    def release(self) -> None:
        pass


class FakeCapture:
    def __init__(self, frames: list[list[list[float]]]) -> None:
        self.frames = frames
        self.index = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def latest(self, after_sequence: int):
        if self.index >= len(self.frames) or after_sequence >= len(self.frames):
            return None
        time.sleep(0.045)
        self.index += 1
        return np.zeros((480, 640, 3), dtype=np.uint8), time.perf_counter(), self.index


class FakeTracker:
    def __init__(self, hands: list[list[list[float]]]) -> None:
        self.hands = hands
        self.index = 0

    def process(self, _frame, _timestamp):
        hand = self.hands[self.index]
        self.index += 1
        return [hand]

    def close(self) -> None:
        pass


class LivePipelineIntegrationTests(unittest.TestCase):
    def test_main_loop_smoke_open_pinch_scroll_and_fist(self) -> None:
        self.assertEqual(classify_hand_pose(open_hand()), "OPEN")
        self.assertEqual(classify_hand_pose(fist_hand()), "FIST")
        frames: list[list[list[float]]] = []
        frames.extend(open_hand() for _ in range(4))
        frames.extend(point_hand(shift_x=index * 0.025) for index in range(7))
        frames.extend(point_hand(shift_x=0.15, pinch=True) for _ in range(5))
        frames.extend(point_hand(shift_x=0.15) for _ in range(8))
        frames.extend(scroll_hand(index * 0.008) for index in range(18))
        frames.extend(fist_hand() for _ in range(5))
        fake_capture = FakeCapture(frames)
        tracker = FakeTracker(frames)
        posted: list[tuple[str, tuple[float, float] | None]] = []
        controller = Controller(
            live=True,
            screen_width=1000.0,
            screen_height=700.0,
            screen_origin_x=-100.0,
            screen_origin_y=20.0,
            event_poster=lambda event_type, position, _quartz, _event: posted.append(
                (event_type, position)
            ),
        )
        quartz = SimpleNamespace(
            kCGHIDEventTap=1,
            kCGMouseButtonLeft=0,
            kCGMouseButtonRight=1,
            kCGEventMouseMoved=2,
            kCGEventLeftMouseDown=3,
            kCGEventLeftMouseUp=4,
            kCGEventLeftMouseDragged=5,
            kCGEventRightMouseDown=6,
            kCGEventRightMouseUp=7,
            kCGScrollEventUnitPixel=0,
            kCGMouseEventClickState=8,
            CGPoint=lambda **point: point,
            CGEventCreateMouseEvent=lambda _source, kind, point, button: (
                kind,
                point,
                button,
            ),
            CGEventCreateScrollWheelEvent=lambda *args: ("scroll", args),
            CGEventSetIntegerValueField=lambda *_args: None,
            CGEventSetLocation=lambda *_args: None,
        )
        args = SimpleNamespace(
            selftest_scroll=False,
            selftest_move=False,
            live=True,
            log_events=False,
            calibrate=False,
            calibrate_pinch=False,
        )
        fake_cv = patch.multiple(
            main.cv2,
            VideoCapture=lambda *_args: FakeCamera(),
            imshow=lambda *_args: None,
            waitKey=lambda _delay: ord("q") if fake_capture.index >= len(frames) else -1,
        )
        contexts = [
            patch.object(main, "parse_args", return_value=args),
            patch.object(main, "resolve_live_mode", return_value=True),
            patch.object(main, "Controller", return_value=controller),
            patch.object(main, "HandTracker", return_value=tracker),
            patch.object(main, "LatestFrameCapture", return_value=fake_capture),
            patch.object(main, "load_calibration", return_value=None),
            patch.object(main, "load_pinch_calibration", return_value={}),
            patch.object(main, "draw_landmarks"),
            patch.object(main, "draw_status_overlay"),
            patch.object(main, "draw_live_badge"),
            patch.dict(sys.modules, {"Quartz": quartz}),
            fake_cv,
        ]
        with ExitStack() as stack:
            for context in contexts:
                stack.enter_context(context)
            main.main()

        event_types = [event_type for event_type, _ in posted]
        self.assertIn("mouse_moved", event_types)
        self.assertIn("left_mouse_down", event_types)
        self.assertIn("left_mouse_up", event_types)
        self.assertIn("scroll", event_types)
        positions = [position for _, position in posted if position is not None]
        self.assertTrue(positions)
        self.assertTrue(
            all(
                -100.0 <= x <= 899.0 and 20.0 <= y <= 719.0
                for x, y in positions
            )
        )
        moved_positions = [
            position[0]
            for event_type, position in posted
            if event_type == "mouse_moved" and position is not None
        ]
        self.assertLess(min(moved_positions), 400.0)
        self.assertGreater(max(moved_positions), 400.0)


if __name__ == "__main__":
    unittest.main()
