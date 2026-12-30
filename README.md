# Saigai

Saigai is a macOS hand-gesture controller for Apple Silicon. It uses a webcam
preview and MediaPipe hand landmarks to move and click the pointer, scroll, and
perform three-finger drags.

## Setup and run

Use Python 3.11 or 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

The default is preview-only: Saigai shows the intended pointer movement but
sends no operating-system events. After checking the preview, pass `--live` to
enable Quartz input events. If Accessibility permission is missing, Saigai
identifies the likely host app and stays in preview mode. Grant permission in
**System Settings > Privacy & Security > Accessibility**, then restart the host
app.

If the camera is unavailable, enable it for the host app in
**System Settings > Privacy & Security > Camera**. Fully quit and reopen the
host app after changing permissions, and close other apps using the camera.

## Gestures

- **POINT:** move the cursor. Thumb-index pinches click; thumb-middle pinches
  right-click. Two quick left clicks can register as a double-click.
- **SCROLL:** with index and middle fingers extended, move vertically to scroll.
- **THREE:** drag using the three-fingertip centroid.
- **FIST:** hold to pause or resume. Release the fist for the configured
  re-arm interval before toggling again.
- **FOUR** and **OPEN:** detected and displayed; no action is assigned yet.

Pinches require a deliberate closing motion and are suppressed during scroll,
three-finger drag, pause, or hand loss. A fist cancels an in-progress pinch.
Cursor movement defaults to the palm anchor; adjust `pointer_anchor`,
`pointer_mode`, and gesture thresholds in `config.py`.

Live coordinates are mapped and clamped in macOS screen points. Saigai targets
the main display only; secondary displays are not included.

## Calibration and diagnostics

```bash
python main.py --calibrate
python main.py --calibrate-pinch
```

The first command calibrates the active screen region. Pinch calibration
measures both left- and right-click thresholds. Results are saved to the local,
Git-ignored `calibration.json` and loaded automatically.

Press `d` in the preview to show pointer, pinch, finger-pose, timing, FPS, and
capture-age diagnostics. The preview also shows whether it is `LIVE` or `DRY RUN`.
Inference uses a configurable downscaled frame while preserving the full-size
preview; adjust the inference dimensions and MediaPipe `model_complexity` in
`config.py`.

For live troubleshooting:

```bash
python main.py --live --log-events
python main.py --selftest-move --log-events
python main.py --selftest-scroll --log-events
```

`--selftest-move` sweeps the real cursor; `--selftest-scroll` sends scroll
events. Both require Accessibility permission. `--log-events` prints posted
event types and coordinates, followed by a per-second rate and last-position
summary.
