import sys
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from controller import Controller, CursorOutput, PostedEventLogger, resolve_live_mode


class ControllerTests(unittest.TestCase):
    def test_untrusted_accessibility_falls_back_to_preview(self) -> None:
        warnings = []
        live = resolve_live_mode(
            True,
            trust_check=lambda: False,
            warn=warnings.append,
        )

        self.assertFalse(live)
        self.assertIn("Terminal, iTerm, or Visual Studio Code", warnings[0])
        self.assertIn(
            "System Settings > Privacy & Security > Accessibility",
            warnings[0],
        )
        self.assertIn("DRY RUN", warnings[0])

    def test_preview_mode_does_not_check_accessibility(self) -> None:
        def fail_if_checked() -> bool:
            raise AssertionError("trust should not be checked in preview mode")

        self.assertFalse(resolve_live_mode(False, trust_check=fail_if_checked))

    def test_controller_counts_posted_event_categories(self) -> None:
        posted = []
        posted_types = []

        def create_mouse_event(_source, event_type, point, button):
            return (event_type, point, button)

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
            CGEventCreateMouseEvent=create_mouse_event,
            CGEventCreateScrollWheelEvent=lambda *args: ("scroll", args),
            CGEventSetIntegerValueField=lambda *args: None,
            CGEventSetLocation=lambda *args: None,
        )
        controller = Controller(
            live=True,
            event_poster=lambda event_type, position, _quartz, event: (
                posted_types.append((event_type, position)),
                posted.append(event),
            ),
        )

        with patch.dict(sys.modules, {"Quartz": quartz}):
            controller.move_mouse(10, 20)
            controller.mouse_down(10, 20)
            controller.mouse_dragged(11, 20)
            controller.mouse_up(11, 20)
            controller.left_click(12, 20)
            controller.left_click(12, 20, click_count=2)
            controller.right_click(13, 20)
            controller.scroll(4, 13, 20)

        self.assertEqual(
            controller.event_counters.snapshot(),
            {"moves": 1, "clicks": 4, "scrolls": 1, "drags": 3},
        )
        self.assertEqual(len(posted), 11)
        self.assertEqual(
            [event_type for event_type, _ in posted_types],
            [
                "mouse_moved",
                "left_mouse_down",
                "left_mouse_dragged",
                "left_mouse_up",
                "left_mouse_down",
                "left_mouse_up",
                "left_mouse_down",
                "left_mouse_up",
                "right_mouse_down",
                "right_mouse_up",
                "scroll",
            ],
        )
        self.assertTrue(all(position is not None for _, position in posted_types))

    def test_main_display_bounds_include_origin(self) -> None:
        bounds = SimpleNamespace(
            origin=SimpleNamespace(x=-1200.0, y=40.0),
            size=SimpleNamespace(width=1200.0, height=800.0),
        )
        quartz = SimpleNamespace(
            CGDisplayBounds=lambda _display: bounds,
            CGMainDisplayID=lambda: 1,
        )
        controller = Controller(live=True)
        with patch.dict(sys.modules, {"Quartz": quartz}):
            self.assertEqual(
                controller.screen_bounds(),
                (-1200.0, 40.0, 1200.0, 800.0),
            )
            self.assertEqual(controller.screen_size(), (1200.0, 800.0))

    def test_event_logger_limits_details_and_reports_rate_summaries(self) -> None:
        output = StringIO()
        ticks = iter(index * 0.1 for index in range(32))
        with (
            patch("controller.monotonic", side_effect=lambda: next(ticks)),
            redirect_stdout(output),
        ):
            logger = PostedEventLogger()
            for index in range(31):
                logger.record("mouse_moved", (float(index), 20.0))

        lines = output.getvalue().splitlines()
        self.assertIn("Saigai event 1: mouse_moved", lines[0])
        self.assertTrue(any("Saigai event 30:" in line for line in lines))
        self.assertFalse(any("Saigai event 31:" in line for line in lines))
        self.assertGreaterEqual(
            sum("Saigai event summary:" in line for line in lines),
            3,
        )

    def test_event_posting_failure_is_logged_once_and_disables_live(self) -> None:
        quartz = SimpleNamespace(
            kCGHIDEventTap=1,
            kCGMouseButtonLeft=0,
            kCGEventMouseMoved=2,
            CGPoint=lambda **point: point,
            CGEventCreateMouseEvent=lambda *args: object(),
            CGEventPost=lambda *args: (_ for _ in ()).throw(
                RuntimeError("Quartz post failed")
            ),
        )
        controller = Controller(live=True)
        errors = StringIO()

        with patch.dict(sys.modules, {"Quartz": quartz}), redirect_stderr(errors):
            with self.assertRaisesRegex(RuntimeError, "Quartz post failed"):
                controller.move_mouse(10, 20)
            self.assertFalse(controller.is_live)
            self.assertFalse(controller.move_mouse(10, 20))

        self.assertEqual(errors.getvalue().count("Quartz post failed"), 1)

    def test_cursor_output_reports_actual_event_rate(self) -> None:
        output = CursorOutput(
            Controller(live=True),
            (0.0, 0.0),
            rate_hz=100.0,
        )
        start = time.monotonic() - 0.1
        for index in range(11):
            output._record_output(start + index * 0.01)

        self.assertAlmostEqual(output.actual_hz, 100.0, delta=1.0)

    def test_live_output_thread_runs_while_pointer_output_is_gated(self) -> None:
        output = CursorOutput(Controller(live=True), (100.0, 100.0), rate_hz=100.0)
        output.set_enabled(False)
        output.start()
        try:
            time.sleep(0.03)
            self.assertTrue(output.running)
            self.assertEqual(output.target_position, (100.0, 100.0))
        finally:
            output.stop()

    def test_cursor_output_thread_logs_failure_and_stops(self) -> None:
        controller = Controller(live=True)
        output = CursorOutput(controller, (0.0, 0.0), rate_hz=100.0)
        errors = StringIO()

        with patch.object(
            Controller,
            "move_mouse",
            side_effect=RuntimeError("output thread failed"),
        ), redirect_stderr(errors):
            output.start()
            deadline = time.monotonic() + 1.0
            while output.error is None and time.monotonic() < deadline:
                time.sleep(0.005)
            output.stop()

        self.assertIsNotNone(output.error)
        matching_lines = [
            line
            for line in errors.getvalue().splitlines()
            if "output thread failed" in line
        ]
        self.assertEqual(len(matching_lines), 1)


if __name__ == "__main__":
    unittest.main()
