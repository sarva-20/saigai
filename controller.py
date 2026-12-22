"""Quartz mouse and scroll control with a live-action safety gate."""

import sys
from collections import deque
from dataclasses import dataclass, field
from math import exp
from threading import Event, Lock, Thread
from time import monotonic
from typing import Optional


class EventCounters:
    def __init__(self) -> None:
        self._counts = {
            "moves": 0,
            "clicks": 0,
            "scrolls": 0,
            "drags": 0,
        }
        self._lock = Lock()

    def increment(self, category: str, amount: int = 1) -> None:
        with self._lock:
            self._counts[category] += amount

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return self._counts.copy()


class EventErrorReporter:
    def __init__(self) -> None:
        self._lock = Lock()
        self._reported = False

    @property
    def failed(self) -> bool:
        with self._lock:
            return self._reported

    def report_once(self, source: str, error: Exception) -> None:
        with self._lock:
            if self._reported:
                return
            self._reported = True
        print(
            f"Saigai {source} failed: {type(error).__name__}: {error}",
            file=sys.stderr,
        )


@dataclass(frozen=True)
class Controller:
    live: bool = False
    screen_width: Optional[float] = None
    screen_height: Optional[float] = None
    event_counters: EventCounters = field(
        default_factory=EventCounters,
        compare=False,
        repr=False,
    )
    error_reporter: EventErrorReporter = field(
        default_factory=EventErrorReporter,
        compare=False,
        repr=False,
    )

    def require_live(self) -> None:
        if not self.is_live:
            raise RuntimeError("OS control is disabled; pass --live to enable it")

    @property
    def is_live(self) -> bool:
        return self.live and not self.error_reporter.failed

    def screen_size(self) -> tuple[float, float]:
        if self.screen_width is not None and self.screen_height is not None:
            return self.screen_width, self.screen_height

        try:
            import Quartz

            bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
            return bounds.size.width, bounds.size.height
        except ImportError as exc:
            raise RuntimeError("Quartz mouse control requires macOS") from exc

    def move_mouse(self, x: float, y: float) -> bool:
        if not self.is_live:
            return False

        quartz = self._quartz()
        point = quartz.CGPoint(x=x, y=y)
        event = quartz.CGEventCreateMouseEvent(
            None,
            quartz.kCGEventMouseMoved,
            point,
            quartz.kCGMouseButtonLeft,
        )
        self._post_event(quartz, event)
        self.event_counters.increment("moves")
        return True

    def _mouse_event(
        self,
        event_type: int,
        x: float,
        y: float,
        category: str,
    ) -> bool:
        if not self.is_live:
            return False

        quartz = self._quartz()
        point = quartz.CGPoint(x=x, y=y)
        event = quartz.CGEventCreateMouseEvent(
            None,
            event_type,
            point,
            quartz.kCGMouseButtonLeft,
        )
        self._post_event(quartz, event)
        self.event_counters.increment(category)
        return True

    def mouse_down(self, x: float, y: float) -> bool:
        if not self.is_live:
            return False
        return self._mouse_event(
            self._quartz().kCGEventLeftMouseDown,
            x,
            y,
            "drags",
        )

    def mouse_dragged(self, x: float, y: float) -> bool:
        if not self.is_live:
            return False
        return self._mouse_event(
            self._quartz().kCGEventLeftMouseDragged,
            x,
            y,
            "drags",
        )

    def mouse_up(self, x: float, y: float) -> bool:
        if not self.is_live:
            return False
        return self._mouse_event(
            self._quartz().kCGEventLeftMouseUp,
            x,
            y,
            "drags",
        )

    def right_click(self, x: float, y: float) -> bool:
        if not self.is_live:
            return False
        quartz = self._quartz()
        for event_type in (
            quartz.kCGEventRightMouseDown,
            quartz.kCGEventRightMouseUp,
        ):
            point = quartz.CGPoint(x=x, y=y)
            event = quartz.CGEventCreateMouseEvent(
                None,
                event_type,
                point,
                quartz.kCGMouseButtonRight,
            )
            self._post_event(quartz, event)
        self.event_counters.increment("clicks")
        return True

    def left_click(self, x: float, y: float, click_count: int = 1) -> bool:
        if not self.is_live:
            return False
        quartz = self._quartz()
        point = quartz.CGPoint(x=x, y=y)
        for event_type in (
            quartz.kCGEventLeftMouseDown,
            quartz.kCGEventLeftMouseUp,
        ):
            event = quartz.CGEventCreateMouseEvent(
                None,
                event_type,
                point,
                quartz.kCGMouseButtonLeft,
            )
            quartz.CGEventSetIntegerValueField(
                event,
                quartz.kCGMouseEventClickState,
                click_count,
            )
            self._post_event(quartz, event)
        self.event_counters.increment("clicks", click_count)
        return True

    def scroll(self, delta: float, x: Optional[float] = None, y: Optional[float] = None) -> bool:
        if not self.is_live:
            return False

        quartz = self._quartz()
        event = quartz.CGEventCreateScrollWheelEvent(
            None,
            quartz.kCGScrollEventUnitPixel,
            1,
            int(round(delta)),
        )
        if hasattr(quartz, "CGEventSetLocation"):
            quartz.CGEventSetLocation(
                event,
                quartz.CGPoint(
                    x=float(x if x is not None else 0),
                    y=float(y if y is not None else 0),
                ),
            )
        self._post_event(quartz, event)
        self.event_counters.increment("scrolls")
        return True

    def _quartz(self):
        try:
            import Quartz
        except ImportError as exc:
            error = RuntimeError("Quartz mouse control requires macOS")
            self.error_reporter.report_once("event posting", error)
            raise error from exc
        return Quartz

    def _post_event(self, quartz, event) -> None:
        try:
            if event is None:
                raise RuntimeError("Quartz did not create an event")
            quartz.CGEventPost(quartz.kCGHIDEventTap, event)
        except Exception as exc:
            self.error_reporter.report_once("event posting", exc)
            raise


def accessibility_trusted() -> bool:
    try:
        from ApplicationServices import AXIsProcessTrusted
    except ImportError as exc:
        raise RuntimeError(
            "Accessibility checks require pyobjc-framework-ApplicationServices"
        ) from exc
    return bool(AXIsProcessTrusted())


def resolve_live_mode(
    requested: bool,
    trust_check=accessibility_trusted,
    warn=print,
) -> bool:
    if not requested:
        return False
    try:
        trusted = trust_check()
    except RuntimeError as exc:
        warn(
            f"{exc}. Live mode disabled; continuing in DRY RUN. "
            "Install requirements and restart Saigai."
        )
        return False
    if not trusted:
        warn(
            "Accessibility permission is not enabled for the host app "
            "(Terminal, iTerm, or Visual Studio Code). Enable it at "
            "System Settings > Privacy & Security > Accessibility, then "
            "restart Saigai. Continuing in DRY RUN."
        )
        return False
    return True


class CursorOutput:
    """Live-only output loop that smoothly follows the latest target."""

    def __init__(
        self,
        controller: Controller,
        initial_position: tuple[float, float],
        rate_hz: float = 120.0,
        smoothing_time_constant: float = 0.08,
    ) -> None:
        if rate_hz <= 0 or smoothing_time_constant <= 0:
            raise ValueError("output rate and smoothing time constant must be positive")
        self.controller = controller
        self.rate_hz = rate_hz
        self.smoothing_time_constant = smoothing_time_constant
        self._target = initial_position
        self._actual = initial_position
        self._enabled = True
        self._dragging = False
        self._lock = Lock()
        self._stop = Event()
        self._thread: Optional[Thread] = None
        self._output_times: deque[float] = deque()
        self._error: Optional[Exception] = None

    @property
    def actual_hz(self) -> float:
        with self._lock:
            now = monotonic()
            while self._output_times and now - self._output_times[0] > 1.0:
                self._output_times.popleft()
            if len(self._output_times) < 2:
                return 0.0
            span = self._output_times[-1] - self._output_times[0]
            return (len(self._output_times) - 1) / span if span > 0 else 0.0

    @property
    def error(self) -> Optional[Exception]:
        with self._lock:
            return self._error

    @property
    def actual_position(self) -> tuple[float, float]:
        with self._lock:
            return self._actual

    def set_target(self, position: tuple[float, float]) -> None:
        with self._lock:
            self._target = position

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = enabled

    def set_dragging(self, dragging: bool) -> None:
        with self._lock:
            self._dragging = dragging

    def start(self) -> None:
        if not self.controller.is_live or self._thread is not None:
            return
        self._thread = Thread(target=self._run, name="saigai-cursor-output", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self) -> None:
        interval = 1.0 / self.rate_hz
        previous = monotonic()
        while not self._stop.is_set():
            try:
                now = monotonic()
                delta_time = max(now - previous, 0.0)
                previous = now
                with self._lock:
                    alpha = 1.0 - exp(-delta_time / self.smoothing_time_constant)
                    self._actual = (
                        self._actual[0] + (self._target[0] - self._actual[0]) * alpha,
                        self._actual[1] + (self._target[1] - self._actual[1]) * alpha,
                    )
                    position = self._actual
                    enabled = self._enabled
                    dragging = self._dragging
                if enabled:
                    posted = (
                        self.controller.mouse_dragged(*position)
                        if dragging
                        else self.controller.move_mouse(*position)
                    )
                    if posted:
                        self._record_output(monotonic())
            except Exception as exc:
                with self._lock:
                    self._error = exc
                    self._output_times.clear()
                self.controller.error_reporter.report_once(
                    "cursor output thread",
                    exc,
                )
                self._stop.set()
                break
            self._stop.wait(interval)

    def _record_output(self, timestamp: float) -> None:
        with self._lock:
            self._output_times.append(timestamp)
            while self._output_times and timestamp - self._output_times[0] > 1.0:
                self._output_times.popleft()
