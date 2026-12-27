import unittest

from gestures import (
    HandInteractionStateMachine,
    InteractionEvent,
    ModeStateMachine,
    pinch_input_allowed,
)
from main import format_pinch_rejection


class InteractionReleaseSafetyTests(unittest.TestCase):
    @staticmethod
    def armed_interaction(min_pinch_ms: float = 40.0) -> HandInteractionStateMachine:
        interaction = HandInteractionStateMachine(
            0.45,
            0.60,
            0.48,
            0.63,
            min_pinch_ms=min_pinch_ms,
        )
        interaction.update(0.8, 0.8, 0.0)
        interaction.update(0.8, 0.8, 0.11)
        return interaction

    def test_quick_click_has_duration_and_formats_without_error(self) -> None:
        interaction = self.armed_interaction()
        self.assertTrue(interaction.update(0.4, 0.8, 0.2).left_pressed)
        released = interaction.update(0.8, 0.8, 0.3)

        self.assertTrue(released.left_clicked)
        self.assertAlmostEqual(released.held_ms, 100.0)
        self.assertEqual(format_pinch_rejection(released, 40.0), "none")
        self.assertAlmostEqual(interaction.press_releases[-1][0], 100.0)

    def test_double_click_records_and_formats_both_releases(self) -> None:
        interaction = self.armed_interaction()
        mode = ModeStateMachine(double_click_ms=400)
        click_times = (0.2, 0.45)
        release_events = []
        click_counts = []
        for timestamp in click_times:
            interaction.update(0.8, 0.8, timestamp - 0.11)
            self.assertTrue(interaction.update(0.4, 0.8, timestamp).left_pressed)
            event = interaction.update(0.8, 0.8, timestamp + 0.1)
            release_events.append(event)
            click_counts.append(mode.left_click(timestamp + 0.1))

        self.assertEqual(click_counts, [1, 2])
        self.assertTrue(all(event.left_clicked for event in release_events))
        self.assertTrue(
            all(format_pinch_rejection(event, 40.0) == "none" for event in release_events)
        )
        self.assertEqual(len(interaction.press_releases), 2)

    def test_right_click_release_has_its_own_flag_and_timing_record(self) -> None:
        interaction = self.armed_interaction()
        self.assertTrue(interaction.update(0.8, 0.4, 0.2).right_pressed)
        released = interaction.update(0.8, 0.8, 0.3)

        self.assertTrue(released.right_released)
        self.assertFalse(released.left_released)
        self.assertTrue(released.right_clicked)
        self.assertAlmostEqual(released.held_ms, 100.0)
        self.assertEqual(format_pinch_rejection(released, 40.0), "none")
        self.assertAlmostEqual(interaction.press_releases[-1][0], 100.0)

    def test_fist_cancellation_records_duration_and_formats_block(self) -> None:
        interaction = self.armed_interaction()
        interaction.update(0.4, 0.8, 0.2)
        cancelled = interaction.cancel_for_fist(0.23)

        self.assertTrue(cancelled.cancelled)
        self.assertEqual(cancelled.held_ms, 30.0)
        self.assertEqual(format_pinch_rejection(cancelled, 40.0), "blocked: FIST")
        self.assertEqual(interaction.press_releases[-1][0], 30.0)

    def test_pinch_shorter_than_minimum_is_formatted_safely(self) -> None:
        interaction = self.armed_interaction(min_pinch_ms=40.0)
        interaction.update(0.4, 0.8, 0.2)
        released = interaction.update(0.8, 0.8, 0.23)

        self.assertTrue(released.left_released)
        self.assertFalse(released.left_clicked)
        self.assertEqual(format_pinch_rejection(released, 40.0), "too short: 30 ms")
        self.assertEqual(interaction.press_releases[-1][0], 30.0)

    def test_paused_pinch_is_not_started_and_formatter_accepts_empty_history(self) -> None:
        interaction = self.armed_interaction()
        mode = ModeStateMachine(clutch_hold_ms=700)
        mode.update_pose("FIST", 0.0)
        self.assertTrue(mode.update_pose("FIST", 0.7).paused)

        pinch_ratio = 0.4
        if not pinch_input_allowed("NONE", mode.paused, hand_present=True):
            event = InteractionEvent(state="READY")
        else:
            self.fail("paused input should not be allowed")
        self.assertLessEqual(pinch_ratio, interaction.left_press)
        self.assertIsNone(event.held_ms)
        self.assertEqual(format_pinch_rejection(event, 40.0), "none")
        self.assertEqual(len(interaction.press_releases), 0)

    def test_hand_loss_mid_pinch_records_release_duration(self) -> None:
        interaction = self.armed_interaction()
        interaction.update(0.4, 0.8, 0.2)
        lost = interaction.reset(0.25)

        self.assertTrue(lost.left_released)
        self.assertAlmostEqual(lost.held_ms, 50.0)
        self.assertEqual(format_pinch_rejection(lost, 40.0), "window exceeded")
        self.assertAlmostEqual(interaction.press_releases[-1][0], 50.0)

    def test_release_formatter_handles_missing_timing_record_explicitly(self) -> None:
        interaction = self.armed_interaction()
        interaction.update(0.4, 0.8, 0.2)
        interaction.press_releases.clear()
        released = interaction.update(0.8, 0.8, 0.23)
        released_without_duration = type(released)(
            state=released.state,
            left_released=True,
            left_clicked=False,
            held_ms=None,
        )

        self.assertEqual(
            format_pinch_rejection(released_without_duration, 40.0),
            "release without press timing",
        )


if __name__ == "__main__":
    unittest.main()
