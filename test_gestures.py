import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

from main import (
    LatestFrameCapture,
    displayed_pose,
    draw_debug_overlay,
    draw_paused_banner,
    draw_status_overlay,
)
from gestures import (
    HandInteractionStateMachine,
    ModeStateMachine,
    PoseDebouncer,
    PointPoseLock,
    OneEuroFilter,
    PointerHistory,
    RatioMedianFilter,
    PinchStateMachine,
    ScrollStateMachine,
    StillnessLock,
    get_pointer_anchor,
    is_scroll_pose,
    map_index_finger_to_screen,
    normalized_pinch_distance,
    normalized_thumb_middle_distance,
    relative_pointer_delta,
    calibrated_pinch_thresholds,
    classify_hand_pose,
    finger_extension_metrics,
    finger_extension_readout,
    fist_tip_palm_ratios,
    is_fist_pose,
    pinch_input_allowed,
)


class GestureTests(unittest.TestCase):
    @staticmethod
    def arm_open_pinch_gates(
        interaction: HandInteractionStateMachine,
        press_at: float,
    ) -> None:
        interaction.update(0.8, 0.8, press_at - 0.21)
        interaction.update(0.8, 0.8, press_at - 0.10)

    def test_debug_overlay_handles_float_empty_and_single_point_history(self) -> None:
        histories = (
            [(0.0, 0.1234), (0.1, 0.4567), (0.2, 0.2345)],
            [],
            [(0.0, 0.3456)],
        )
        for history in histories:
            with self.subTest(history=history):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                draw_debug_overlay(
                    frame,
                    raw_position=(300.6, 200.4),
                    smoothed_position=(320.2, 210.8),
                    screen_width=640.0,
                    screen_height=480.0,
                    pinch_ratio=0.2345,
                    press_threshold=0.35,
                    release_threshold=0.55,
                    fps=30.0,
                    latency_ms=12.4,
                    output_rate_hz=120.0,
                    pinch_history=history,
                )

    def test_status_overlay_uses_separate_lines(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        positions = []
        original_put_text = cv2.putText

        def capture_text(image, text, origin, *args, **kwargs):
            positions.append(origin)
            return original_put_text(image, text, origin, *args, **kwargs)

        with patch("main.cv2.putText", side_effect=capture_text):
            draw_status_overlay(frame, "POINT", "POINT", "READY", False, True)

        self.assertEqual(len(positions), 2)
        self.assertGreaterEqual(positions[1][1] - positions[0][1], 24)

    def test_paused_banner_and_resuming_bar_are_independent_of_pose_label(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        texts = []
        rectangles = []
        original_put_text = cv2.putText
        original_rectangle = cv2.rectangle

        def capture_text(image, text, origin, *args, **kwargs):
            texts.append((text, origin))
            return original_put_text(image, text, origin, *args, **kwargs)

        def capture_rectangle(image, first, second, *args, **kwargs):
            rectangles.append((first, second))
            return original_rectangle(image, first, second, *args, **kwargs)

        with (
            patch("main.cv2.putText", side_effect=capture_text),
            patch("main.cv2.rectangle", side_effect=capture_rectangle),
        ):
            draw_status_overlay(
                frame,
                "FIST",
                "NONE",
                "PINCHING",
                True,
                True,
                0.5,
                "holding",
            )
            draw_paused_banner(frame)

        self.assertIn("PAUSED", [text for text, _ in texts])
        self.assertIn("RESUMING", [text for text, _ in texts])
        self.assertIn(((0, 0), (639, 44)), rectangles)

    def test_debug_overlay_displays_clutch_state(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        texts = []
        original_put_text = cv2.putText

        def capture_text(image, text, origin, *args, **kwargs):
            texts.append(text)
            return original_put_text(image, text, origin, *args, **kwargs)

        with patch("main.cv2.putText", side_effect=capture_text):
            draw_debug_overlay(
                frame,
                None,
                (100.0, 100.0),
                640.0,
                480.0,
                None,
                0.45,
                0.60,
                30.0,
                10.0,
                120.0,
                clutch_state="waiting for release",
            )

        self.assertIn("clutch: waiting for release", texts)

    def test_latest_capture_keeps_only_the_newest_frame(self) -> None:
        capture = LatestFrameCapture(None)
        first = np.zeros((2, 2, 3), dtype=np.uint8)
        newest = np.full((2, 2, 3), 255, dtype=np.uint8)
        capture._publish(first, 1.0)
        capture._publish(newest, 2.0)

        result = capture.latest(after_sequence=0)
        self.assertIsNotNone(result)
        frame, grabbed_at, sequence = result
        np.testing.assert_array_equal(frame, newest)
        self.assertEqual(grabbed_at, 2.0)
        self.assertEqual(sequence, 2)
        self.assertIsNone(capture.latest(after_sequence=sequence))

    def test_active_region_mapping_and_mirror(self) -> None:
        x, y = map_index_finger_to_screen(
            (0.2, 0.2, 0.0),
            frame_width=100,
            frame_height=100,
            screen_width=1000,
            screen_height=500,
            active_region_margin=0.20,
        )

        self.assertEqual(x, 0.0)
        self.assertEqual(y, 0.0)

        right_up = map_index_finger_to_screen(
            (0.8, 0.2, 0.0),
            100,
            100,
            1000,
            500,
            0.20,
        )
        self.assertGreater(right_up[0], x)
        self.assertEqual(right_up[1], y)

    def test_pointer_mapping_uses_main_display_point_origin(self) -> None:
        self.assertEqual(
            map_index_finger_to_screen(
                (0.8, 0.2, 0.0),
                frame_width=640,
                frame_height=360,
                screen_width=1440,
                screen_height=900,
                active_region_margin=0.20,
                screen_origin=(-1440, 32),
            ),
            (-1.0, 32.0),
        )
        self.assertEqual(
            map_index_finger_to_screen(
                (0.2, 0.8, 0.0),
                640,
                360,
                1440,
                900,
                0.20,
                screen_origin=(-1440, 32),
            ),
            (-1440.0, 931.0),
        )

    def test_pointer_anchor_defaults_to_palm_and_supports_fingertip(self) -> None:
        landmarks = [[0.0, 0.0, 0.0] for _ in range(21)]
        landmarks[0] = [0.0, 0.0, 0.0]
        landmarks[5] = [1.0, 0.5, 0.0]
        landmarks[8] = [0.2, 0.8, 0.0]

        self.assertEqual(get_pointer_anchor(landmarks), (0.7, 0.35, 0.0))
        self.assertEqual(
            get_pointer_anchor(landmarks, "fingertip"),
            (0.2, 0.8, 0.0),
        )

    def test_relative_pointer_delta_applies_gain_and_acceleration(self) -> None:
        delta = relative_pointer_delta(
            (0.5, 0.5, 0.0),
            (0.6, 0.5, 0.0),
            delta_time=1.0,
            screen_width=1000,
            screen_height=1000,
            gain=1.0,
            acceleration=0.0,
        )
        self.assertAlmostEqual(delta[0], 100.0)
        self.assertAlmostEqual(delta[1], 0.0)

    def test_inversion_escape_hatches(self) -> None:
        normal = map_index_finger_to_screen(
            (0.8, 0.2, 0.0), 100, 100, 1000, 500, 0.20
        )
        inverted = map_index_finger_to_screen(
            (0.8, 0.2, 0.0),
            100,
            100,
            1000,
            500,
            0.20,
            invert_x=True,
            invert_y=True,
        )
        self.assertEqual(normal, (999.0, 0.0))
        self.assertEqual(inverted, (0.0, 499.0))

    def test_stillness_lock_releases_after_motion(self) -> None:
        lock = StillnessLock(0.01)
        self.assertFalse(lock.update((0.5, 0.5, 0.0)))
        self.assertTrue(lock.update((0.505, 0.505, 0.0)))
        self.assertFalse(lock.update((0.6, 0.5, 0.0)))

    def test_pointer_history_latches_earlier_position(self) -> None:
        history = PointerHistory(4)
        history.add((10.0, 10.0), 1.00)
        history.add((20.0, 20.0), 1.05)
        history.add((30.0, 30.0), 1.10)
        self.assertEqual(history.latch(1.20, 160), (10.0, 10.0))
        self.assertEqual(history.latch(1.20, 110), (20.0, 20.0))

    def test_one_euro_filter_smooths_movement(self) -> None:
        smoothing = OneEuroFilter(min_cutoff=1.0, beta=0.007)

        first = smoothing(0.0, 0.0)
        second = smoothing(100.0, 1.0)
        third = smoothing(100.0, 2.0)

        self.assertEqual(first, 0.0)
        self.assertGreater(second, 0.0)
        self.assertLess(second, 100.0)
        self.assertGreater(third, second)
        self.assertLess(third, 100.0)

    def test_normalized_pinch_distance_ignores_hand_scale(self) -> None:
        small = [[0.0, 0.0, 0.0] for _ in range(21)]
        large = [[0.0, 0.0, 0.0] for _ in range(21)]
        small[9] = [0.1, 0.0, 0.0]
        small[4] = [0.0, 0.02, 0.0]
        small[8] = [0.0, 0.04, 0.0]
        large[9] = [0.5, 0.0, 0.0]
        large[4] = [0.0, 0.1, 0.0]
        large[8] = [0.0, 0.2, 0.0]

        self.assertAlmostEqual(
            normalized_pinch_distance(small),
            normalized_pinch_distance(large),
        )

    def test_normalized_thumb_middle_distance_is_handedness_independent(self) -> None:
        landmarks = [[0.0, 0.0, 0.0] for _ in range(21)]
        landmarks[9] = [0.2, 0.0, 0.0]
        landmarks[4] = [0.0, 0.04, 0.0]
        landmarks[12] = [0.0, 0.08, 0.0]
        self.assertAlmostEqual(normalized_thumb_middle_distance(landmarks), 0.20)

    def test_pinch_state_machine_hysteresis_click_and_drag(self) -> None:
        state = PinchStateMachine(press_threshold=0.45, release_threshold=0.60)

        self.assertTrue(state.update(0.40, 0.0).pressed)
        self.assertTrue(state.update(0.50, 0.1).dragging)
        self.assertFalse(state.update(0.50, 0.2).released)
        click_release = state.update(0.61, 0.2)
        self.assertTrue(click_release.released)
        self.assertTrue(click_release.clicked)

        self.assertTrue(state.update(0.40, 1.0).pressed)
        self.assertTrue(state.update(0.40, 1.4).dragging)
        drag_release = state.update(0.61, 1.5)
        self.assertTrue(drag_release.released)
        self.assertFalse(drag_release.clicked)

        self.assertTrue(state.update(0.40, 2.0).pressed)
        lost_hand_release = state.update(float("inf"), 2.1)
        self.assertTrue(lost_hand_release.released)

    @staticmethod
    def scroll_hand() -> list[list[float]]:
        landmarks = [[0.0, 0.0, 0.0] for _ in range(21)]
        landmarks[6] = [0.15, 0.15, 0.0]
        landmarks[8] = [0.30, 0.30, 0.0]
        landmarks[10] = [-0.15, 0.15, 0.0]
        landmarks[12] = [-0.30, 0.30, 0.0]
        landmarks[14] = [-0.15, -0.15, 0.0]
        landmarks[16] = [-0.10, -0.10, 0.0]
        landmarks[18] = [0.15, -0.15, 0.0]
        landmarks[20] = [0.10, -0.10, 0.0]
        return landmarks

    @staticmethod
    def fist_hand() -> list[list[float]]:
        landmarks = [[0.0, 0.0, 0.0] for _ in range(21)]
        landmarks[5] = [0.2, 0.0, 0.0]
        landmarks[9] = [0.0, 0.2, 0.0]
        landmarks[13] = [-0.1, 0.1, 0.0]
        landmarks[17] = [-0.2, 0.0, 0.0]
        for pip in (6, 10, 14, 18):
            landmarks[pip] = [0.12, 0.12, 0.0]
        for tip in (8, 12, 16, 20):
            landmarks[tip] = [0.02, 0.02, 0.0]
        landmarks[4] = [0.02, 0.02, 0.0]
        landmarks[3] = [0.08, 0.08, 0.0]
        return landmarks

    @staticmethod
    def point_hand_with_index_out() -> list[list[float]]:
        landmarks = GestureTests.fist_hand()
        landmarks[8] = [0.55, 0.1, 0.0]
        landmarks[6] = [0.2, 0.05, 0.0]
        landmarks[4] = [0.56, 0.11, 0.0]
        return landmarks

    def test_scroll_pose_requires_extended_index_middle_and_curled_others(self) -> None:
        landmarks = self.scroll_hand()
        self.assertTrue(is_scroll_pose(landmarks))
        self.assertFalse(is_scroll_pose(landmarks, pinch_active=True))
        landmarks[16] = [0.30, 0.30, 0.0]
        self.assertFalse(is_scroll_pose(landmarks))

    def test_scroll_pose_at_tilted_hand_angle(self) -> None:
        landmarks = self.scroll_hand()
        tilted = [[point[0] - 0.10, point[1] + 0.25, point[2]] for point in landmarks]
        for index in (8, 12):
            tilted[index][0] += 0.20
            tilted[index][1] += 0.20
        self.assertTrue(is_scroll_pose(tilted))

    def test_scroll_dead_zone_and_direction_inversion(self) -> None:
        landmarks = self.scroll_hand()
        state = ScrollStateMachine(100.0, dead_zone=0.01)
        self.assertTrue(state.update(landmarks, 0.0).started)
        self.assertEqual(state.update(landmarks, 1.0).delta, 0.0)
        landmarks[8][1] += 0.1
        landmarks[12][1] += 0.1
        natural = state.update(landmarks, 2.0).delta
        self.assertLess(natural, 0.0)

        inverted = ScrollStateMachine(100.0, dead_zone=0.01, invert=True)
        inverted.update(self.scroll_hand(), 0.0)
        inverted_landmarks = self.scroll_hand()
        inverted_landmarks[8][1] += 0.1
        inverted_landmarks[12][1] += 0.1
        self.assertGreater(inverted.update(inverted_landmarks, 2.0).delta, 0.0)

    def test_pinch_disables_scroll_and_scroll_ends_before_cursor_mode(self) -> None:
        landmarks = self.scroll_hand()
        state = ScrollStateMachine(100.0, dead_zone=0.0)
        self.assertTrue(state.update(landmarks, 0.0).active)
        self.assertTrue(state.update(landmarks, 1.0, pinch_active=True).ended)
        self.assertFalse(state.update(landmarks, 2.0, pinch_active=True).active)

        pinch = PinchStateMachine(0.45, 0.60)
        pinch_press = pinch.update(0.40, 3.0)
        self.assertTrue(pinch_press.pressed)
        self.assertFalse(
            state.update(landmarks, 3.0, pinch_active=pinch.pressed).active
        )

    def test_interaction_states_click_drag_and_right_click_exclusivity(self) -> None:
        state = HandInteractionStateMachine(
            0.45,
            0.60,
            0.48,
            0.63,
            drag_hold_ms=250,
            click_max_duration=0.30,
            click_flash_ms=400,
        )
        self.arm_open_pinch_gates(state, 0.0)
        pressed = state.update(0.40, 0.70, 0.0)
        self.assertEqual(pressed.state, "PINCHING")
        dragging = state.update(0.40, 0.70, 0.26)
        self.assertEqual(dragging.state, "PINCHING")
        click_end = state.update(0.61, 0.70, 0.299)
        self.assertTrue(click_end.left_clicked)

        right = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63, drag_hold_ms=250
        )
        self.arm_open_pinch_gates(right, 1.0)
        self.assertEqual(right.update(0.70, 0.40, 1.0).state, "PINCHING")
        right_click = right.update(0.70, 0.64, 1.1)
        self.assertTrue(right_click.right_clicked)

        exclusive = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63
        )
        self.arm_open_pinch_gates(exclusive, 2.0)
        event = exclusive.update(0.40, 0.40, 2.0)
        self.assertEqual(event.state, "PINCHING")
        self.assertTrue(exclusive.mode == "left")

    def test_pinches_are_pose_independent_but_require_open_dwell(self) -> None:
        ok_hand = self.ok_sign_hand()
        metrics = finger_extension_metrics(ok_hand)
        self.assertEqual(classify_hand_pose(ok_hand, finger_metrics=metrics), "OPEN")
        left_pinch_ratio = normalized_pinch_distance(ok_hand)
        right_pinch_ratio = normalized_thumb_middle_distance(ok_hand)
        self.assertLess(left_pinch_ratio, 0.45)
        self.assertGreater(right_pinch_ratio, 0.63)
        self.assertTrue(pinch_input_allowed("NONE", paused=False, hand_present=True))
        self.assertFalse(pinch_input_allowed("SCROLL", False, True))
        self.assertFalse(pinch_input_allowed("THREE", False, True))
        self.assertFalse(pinch_input_allowed("NONE", True, True))
        self.assertFalse(pinch_input_allowed("NONE", False, False))

        interaction = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63, min_pinch_ms=40, pinch_open_ms=100
        )
        self.assertEqual(interaction.update(0.8, 0.8, 0.0).state, "READY")
        self.assertEqual(interaction.update(0.8, 0.8, 0.11).state, "READY")
        pressed = interaction.update(left_pinch_ratio, right_pinch_ratio, 0.12)
        self.assertTrue(pressed.left_pressed)
        self.assertEqual(displayed_pose("UNKNOWN", interaction.mode is not None), "PINCH")
        released = interaction.update(0.80, 0.80, 0.22)
        self.assertTrue(released.left_clicked)

        drifting = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63, min_pinch_ms=40, pinch_open_ms=100
        )
        drift = (
            (0.70, 0.80, 0.00),
            (0.62, 0.80, 0.04),
            (0.58, 0.80, 0.08),
            (0.52, 0.80, 0.12),
            (0.44, 0.80, 0.16),
            (0.40, 0.80, 0.30),
        )
        events = [drifting.update(left, right, timestamp) for left, right, timestamp in drift]
        self.assertFalse(any(event.left_pressed or event.left_clicked for event in events))

    def test_thumb_middle_wins_when_it_is_the_closer_armed_pinch(self) -> None:
        interaction = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63, pinch_open_ms=100
        )
        self.arm_open_pinch_gates(interaction, 1.0)
        pressed = interaction.update(0.40, 0.30, 1.0)
        self.assertTrue(pressed.right_pressed)
        self.assertEqual(interaction.mode, "right")
        released = interaction.update(0.80, 0.80, 1.1)
        self.assertTrue(released.right_clicked)

    def test_finger_readout_uses_classifier_metrics_for_open_fist_and_ok(self) -> None:
        open_hand = self.pose_hand(4)
        open_hand[4] = [0.3, 0.0, 0.0]
        open_hand[3] = [0.1, 0.0, 0.0]
        fist = self.fist_hand()
        ok_hand = self.ok_sign_hand()

        for hand, expected_pose in (
            (open_hand, "OPEN"),
            (fist, "FIST"),
            (ok_hand, "OPEN"),
        ):
            with self.subTest(pose=expected_pose):
                metrics = finger_extension_metrics(hand)
                self.assertEqual(
                    classify_hand_pose(hand, finger_metrics=metrics),
                    expected_pose,
                )
                expected_readout = "fingers " + finger_extension_readout(metrics)
                text = []
                scroll_event = SimpleNamespace(
                    active=False,
                    finger_states={},
                    raw_midpoint_delta=0.0,
                    deadzone_delta=0.0,
                    scaled_delta=0.0,
                    sent_amount=0,
                    delta=0.0,
                )
                with patch(
                    "main.cv2.putText",
                    side_effect=lambda image, label, *args, **kwargs: (
                        text.append(label) or image
                    ),
                ):
                    draw_debug_overlay(
                        np.zeros((480, 640, 3), dtype=np.uint8),
                        None,
                        (100.0, 100.0),
                        640.0,
                        480.0,
                        0.3,
                        0.45,
                        0.60,
                        30.0,
                        10.0,
                        120.0,
                        scroll_event=scroll_event,
                        finger_metrics=metrics,
                    )
                self.assertIn(expected_readout, text)

                if hand is ok_hand:
                    self.assertEqual(displayed_pose(expected_pose, True), "PINCH")

    @staticmethod
    def ok_sign_hand() -> list[list[float]]:
        landmarks = [[0.0, 0.0, 0.0] for _ in range(21)]
        landmarks[5] = [0.2, 0.0, 0.0]
        landmarks[17] = [-0.2, 0.0, 0.0]
        landmarks[9] = [0.0, 0.3, 0.0]
        landmarks[4] = [0.56, 0.11, 0.0]
        landmarks[3] = [0.04, 0.04, 0.0]
        landmarks[6] = [0.1, 0.1, 0.0]
        landmarks[8] = [0.55, 0.10, 0.0]
        landmarks[10] = [0.1, 0.1, 0.0]
        landmarks[12] = [0.3, 0.3, 0.0]
        landmarks[14] = [-0.1, 0.1, 0.0]
        landmarks[16] = [-0.3, 0.3, 0.0]
        landmarks[18] = [-0.1, 0.05, 0.0]
        landmarks[20] = [-0.3, 0.15, 0.0]
        return landmarks

    def test_scroll_remainder_carries_fractional_amount(self) -> None:
        landmarks = self.scroll_hand()
        state = ScrollStateMachine(100.0, dead_zone=0.0)
        state.update(landmarks, 0.0)
        landmarks[8][1] += 0.002
        landmarks[12][1] += 0.002
        first = state.update(landmarks, 1.0)
        self.assertLessEqual(abs(first.sent_amount), 1)
        landmarks[8][1] += 0.002
        landmarks[12][1] += 0.002
        second = state.update(landmarks, 2.0)
        combined = first.sent_amount + second.sent_amount
        self.assertGreaterEqual(combined, 0)

    def test_calibration_threshold_math(self) -> None:
        press, release = calibrated_pinch_thresholds(1.0, 0.2)
        self.assertAlmostEqual(press, 0.48)
        self.assertAlmostEqual(release, 0.64)

    def test_median_filter_uses_time_window(self) -> None:
        median_filter = RatioMedianFilter(100)
        self.assertEqual(median_filter.update(0.8, 0.00), 0.8)
        self.assertEqual(median_filter.update(0.2, 0.03), 0.5)
        self.assertEqual(median_filter.update(0.4, 0.06), 0.4)
        self.assertEqual(median_filter.update(0.1, 0.20), 0.1)

    def test_minimum_pinch_duration_guard(self) -> None:
        state = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63,
            drag_hold_ms=400,
            click_max_duration=0.350,
            min_pinch_ms=40,
        )
        self.arm_open_pinch_gates(state, 1.0)
        self.assertTrue(state.update(0.40, 0.70, 1.0).left_pressed)
        ignored = state.update(0.61, 0.70, 1.039)
        self.assertEqual(ignored.state, "READY")
        self.assertTrue(ignored.left_released)
        self.assertFalse(ignored.left_clicked)

    def test_fist_suppresses_and_cancels_pinches_with_post_fist_guard(self) -> None:
        fist = self.fist_hand()
        self.assertTrue(is_fist_pose(fist))
        self.assertEqual(classify_hand_pose(fist, pinch_active=True), "FIST")
        ratios = fist_tip_palm_ratios(fist)
        self.assertEqual(set(ratios), {"index", "middle", "ring", "pinky"})
        self.assertTrue(all(ratio < 0.8 for ratio in ratios.values()))
        fist[4] = [1.0, 1.0, 0.0]
        self.assertTrue(is_fist_pose(fist))

        interaction = HandInteractionStateMachine(
            0.45,
            0.60,
            0.48,
            0.63,
            min_pinch_ms=40,
            pinch_open_ms=100,
            fist_guard_ms=200,
        )
        idle = HandInteractionStateMachine(
            0.45,
            0.60,
            0.48,
            0.63,
            pinch_open_ms=100,
            fist_guard_ms=200,
        )
        idle.cancel_for_fist(0.95)
        self.assertFalse(idle.update(0.4, 0.4, 0.96).left_pressed)
        self.arm_open_pinch_gates(interaction, 1.0)
        self.assertTrue(interaction.update(0.40, 0.8, 1.0).left_pressed)
        cancelled = interaction.cancel_for_fist(1.05)
        self.assertTrue(cancelled.cancelled)
        self.assertFalse(cancelled.left_clicked)
        self.assertEqual(interaction.update(0.8, 0.8, 1.10).state, "READY")
        self.assertEqual(interaction.update(0.4, 0.8, 1.30).state, "READY")
        interaction.update(0.8, 0.8, 1.31)
        interaction.update(0.8, 0.8, 1.42)
        self.assertTrue(interaction.update(0.4, 0.8, 1.43).left_pressed)

    def test_index_pinch_with_index_out_and_other_fingers_curled_is_not_fist(self) -> None:
        hand = self.point_hand_with_index_out()
        ratios = fist_tip_palm_ratios(hand)
        self.assertGreater(ratios["index"], 0.8)
        self.assertTrue(all(ratios[name] < 0.8 for name in ("middle", "ring", "pinky")))
        self.assertFalse(is_fist_pose(hand))
        self.assertEqual(classify_hand_pose(hand), "POINT")
        left_ratio = normalized_pinch_distance(hand)
        right_ratio = normalized_thumb_middle_distance(hand)
        self.assertLess(left_ratio, 0.45)
        interaction = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63, min_pinch_ms=40
        )
        self.arm_open_pinch_gates(interaction, 1.0)
        self.assertTrue(interaction.update(left_ratio, right_ratio, 1.0).left_pressed)
        self.assertTrue(
            interaction.update(0.8, 0.8, 1.1).left_clicked
        )

    def test_click_and_drag_boundaries(self) -> None:
        click_state = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63,
            drag_hold_ms=400,
            click_max_duration=0.350,
            min_pinch_ms=40,
        )
        self.arm_open_pinch_gates(click_state, 0.0)
        click_state.update(0.40, 0.70, 0.0)
        under = click_state.update(0.61, 0.70, 0.349)
        self.assertTrue(under.left_clicked)

        at_drag = HandInteractionStateMachine(
            0.45, 0.60, 0.48, 0.63,
            drag_hold_ms=400,
            click_max_duration=0.350,
            min_pinch_ms=40,
        )
        self.arm_open_pinch_gates(at_drag, 0.0)
        at_drag.update(0.40, 0.70, 0.0)
        at_boundary = at_drag.update(0.40, 0.70, 0.400)
        self.assertEqual(at_boundary.state, "PINCHING")

    @staticmethod
    def pose_hand(count: int) -> list[list[float]]:
        landmarks = [[0.0, 0.0, 0.0] for _ in range(21)]
        landmarks[5] = [0.2, 0.0, 0.0]
        landmarks[9] = [0.0, 0.2, 0.0]
        landmarks[13] = [-0.1, 0.1, 0.0]
        landmarks[17] = [-0.2, 0.0, 0.0]
        wrists = (8, 12, 16, 20)
        pips = (6, 10, 14, 18)
        for finger, (tip, pip) in enumerate(zip(wrists, pips)):
            landmarks[pip] = [0.2, 0.0, 0.0]
            landmarks[tip] = [0.1, 0.0, 0.0]
        for finger, (tip, pip) in enumerate(zip(wrists, pips)):
            if finger < count:
                landmarks[pip] = [0.1, 0.0, 0.0]
                landmarks[tip] = [0.3, 0.0, 0.0]
        landmarks[0] = [0.0, 0.0, 0.0]
        return landmarks

    def test_pose_classification_all_modes_and_tilt(self) -> None:
        self.assertEqual(classify_hand_pose(self.pose_hand(1)), "POINT")
        self.assertEqual(classify_hand_pose(self.pose_hand(2)), "SCROLL")
        self.assertEqual(classify_hand_pose(self.pose_hand(3)), "THREE")
        self.assertEqual(classify_hand_pose(self.pose_hand(4)), "FOUR")
        open_hand = self.pose_hand(4)
        open_hand[20] = [0.3, 0.0, 0.0]
        open_hand[18] = [0.1, 0.0, 0.0]
        open_hand[4] = [0.3, 0.0, 0.0]
        open_hand[3] = [0.1, 0.0, 0.0]
        self.assertEqual(classify_hand_pose(open_hand), "OPEN")
        fist = self.fist_hand()
        self.assertEqual(classify_hand_pose(fist), "FIST")

    def test_pose_debounce_and_exit_hysteresis_are_time_based(self) -> None:
        debounce = PoseDebouncer(stable_ms=120, exit_ms=100)
        self.assertIsNone(debounce.update("POINT", 0.0))
        self.assertIsNone(debounce.update("POINT", 0.10))
        self.assertEqual(debounce.update("POINT", 0.12), "POINT")
        self.assertEqual(debounce.update("SCROLL", 0.13), "POINT")
        self.assertEqual(debounce.update("SCROLL", 0.22), "POINT")
        self.assertIsNone(debounce.update("SCROLL", 0.23))

    def test_time_debounce_is_similar_at_15_and_30_fps(self) -> None:
        active_times = []
        for fps in (15, 30):
            debounce = PoseDebouncer(stable_ms=120, exit_ms=100)
            active_at = None
            timestamp = 0.0
            while timestamp <= 0.25:
                if debounce.update("POINT", timestamp) == "POINT":
                    active_at = timestamp
                    break
                timestamp += 1.0 / fps
            self.assertIsNotNone(active_at)
            self.assertGreaterEqual(active_at, 0.12)
            self.assertLess(active_at, 0.12 + 1.0 / fps)
            active_times.append(active_at)
        self.assertLessEqual(abs(active_times[0] - active_times[1]), 1.0 / 15)

    def test_point_mode_lock_handles_curled_index_pinch_and_grace(self) -> None:
        landmarks = self.point_hand_with_index_out()
        self.assertFalse(is_fist_pose(landmarks))
        self.assertEqual(classify_hand_pose(landmarks), "POINT")

        mode = ModeStateMachine()
        mode.update_pose("POINT", 1.0)
        interaction = HandInteractionStateMachine(0.45, 0.60, 0.48, 0.63)
        self.arm_open_pinch_gates(interaction, 1.01)
        interaction.update(0.40, 0.70, 1.01)
        released = interaction.update(0.61, 0.70, 1.10)
        self.assertTrue(released.left_clicked)

        lock = PointPoseLock(grace_ms=150)
        self.assertTrue(lock.update("POINT", 0.40, 0.45, 0.60, 2.0, True))
        self.assertTrue(lock.update("FIST", 0.61, 0.45, 0.60, 2.01, True))
        self.assertTrue(lock.update("FIST", 0.90, 0.45, 0.60, 2.15, True))
        self.assertFalse(lock.update("FIST", 0.90, 0.45, 0.60, 2.161, True))

    def test_three_finger_drag_lifecycle_and_hand_loss(self) -> None:
        state = ModeStateMachine(clutch_hold_ms=700)
        entered = state.update_pose("THREE", 1.0)
        self.assertTrue(entered.drag_started)
        self.assertEqual(entered.mode, "THREE")
        ended = state.update_pose("POINT", 2.0)
        self.assertTrue(ended.drag_ended)
        state.update_pose("THREE", 3.0)
        lost = state.hand_lost()
        self.assertTrue(lost.drag_ended)
        self.assertEqual(lost.pose, "NO HAND")

    def test_mode_exclusivity_and_double_click(self) -> None:
        state = ModeStateMachine(double_click_ms=400)
        state.update_pose("POINT", 0.0)
        self.assertEqual(state.mode, "POINT")
        self.assertEqual(state.left_click(1.0), 1)
        self.assertEqual(state.left_click(1.3), 2)
        state.update_pose("SCROLL", 2.0)
        self.assertEqual(state.mode, "SCROLL")

    def test_clutch_toggle_timing(self) -> None:
        state = ModeStateMachine(clutch_hold_ms=700, clutch_rearm_ms=300)
        state.update_pose("FIST", 0.0)
        short_hold = state.update_pose("FIST", 0.300)
        self.assertFalse(short_hold.clutch_toggled)
        self.assertAlmostEqual(short_hold.clutch_progress, 300 / 700)
        self.assertEqual(state.clutch_state, "holding")
        state.update_pose("FIST", 0.699)
        self.assertFalse(state.paused)
        toggled = state.update_pose("FIST", 0.700)
        self.assertTrue(toggled.clutch_toggled)
        self.assertTrue(state.paused)
        held = state.update_pose("FIST", 0.900)
        self.assertFalse(held.clutch_toggled)
        self.assertEqual(held.clutch_progress, 1.0)
        self.assertEqual(state.clutch_state, "fired")
        self.assertFalse(state.update_pose("FIST", 1.8).clutch_toggled)
        state.update_pose("POINT", 2.0)
        self.assertEqual(state.clutch_state, "waiting for release")
        state.update_pose("POINT", 2.299)
        self.assertEqual(state.clutch_state, "waiting for release")
        state.update_pose("POINT", 2.3)
        self.assertEqual(state.clutch_state, "armed")
        state.update_pose("FIST", 2.31)
        resumed = state.update_pose("FIST", 3.011)
        self.assertTrue(resumed.clutch_toggled)
        self.assertFalse(state.paused)

    def test_clutch_short_fist_does_not_toggle_or_require_rearm(self) -> None:
        state = ModeStateMachine(clutch_hold_ms=700, clutch_rearm_ms=300)
        state.update_pose("FIST", 1.0)
        released = state.update_pose("POINT", 1.3)

        self.assertFalse(released.clutch_toggled)
        self.assertFalse(state.paused)
        self.assertEqual(state.clutch_state, "armed")

    def test_fist_hold_fires_exactly_once_until_release_and_rearm(self) -> None:
        state = ModeStateMachine(clutch_hold_ms=700, clutch_rearm_ms=300)
        toggles = []
        for timestamp in (0.0, 0.7, 1.0, 2.0, 5.0):
            event = state.update_pose("FIST", timestamp)
            if event.clutch_toggled:
                toggles.append(timestamp)

        self.assertEqual(toggles, [0.7])
        self.assertTrue(state.paused)
        self.assertEqual(state.clutch_state, "fired")

    def test_pause_then_resume_requires_full_release_window(self) -> None:
        state = ModeStateMachine(clutch_hold_ms=700, clutch_rearm_ms=300)
        state.update_pose("FIST", 0.0)
        self.assertTrue(state.update_pose("FIST", 0.7).clutch_toggled)
        state.update_pose("POINT", 0.8)
        self.assertEqual(state.clutch_state, "waiting for release")

        early_fist = state.update_pose("FIST", 1.0)
        self.assertFalse(early_fist.clutch_toggled)
        self.assertTrue(state.paused)
        self.assertEqual(state.clutch_state, "fired")

        state.update_pose("POINT", 1.1)
        state.update_pose("POINT", 1.4)
        self.assertEqual(state.clutch_state, "armed")
        state.update_pose("FIST", 1.5)
        resumed = state.update_pose("FIST", 2.2)
        self.assertTrue(resumed.clutch_toggled)
        self.assertFalse(state.paused)


if __name__ == "__main__":
    unittest.main()
