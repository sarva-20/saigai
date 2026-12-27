# saigai

A macOS hand-gesture controller for Apple Silicon.

## Setup

Requires Python 3.11 or 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If macOS reports that the camera is not authorized, open **System Settings >
Privacy & Security > Camera** and enable access for the app running the terminal
(for example, Terminal or Visual Studio Code). Fully quit and reopen that app,
then run `python main.py` again. Close apps that may already be using the camera.

The viewer does not control the cursor by default. Reserved live control can be
enabled later with `python main.py --live`.

Without `--live`, saigai draws a preview dot where the cursor would move. Pass
`--live` only after verifying the preview, since it enables real Quartz cursor
movement. A quick thumb-index pinch performs a left click; a thumb-middle
pinch performs a right click. Pinch is click-only. Three-finger drag is
available in `THREE` pose, and OS events are only sent with `--live`.
Pinches work independently of the other fingers except during SCROLL, THREE
drag, pause, or hand loss. Each pinch must be preceded by an open ratio held
for `pinch_open_ms` before it can register.
Live mode checks macOS Accessibility permission at startup. If it is missing,
Saigai names the likely host app and continues in preview-only mode. The preview
shows `LIVE` or `DRY RUN`; press `d` for sent-event counters and the cursor
output thread's measured rate. Run `python main.py --selftest-move` to sweep the
real cursor across the screen without opening the camera; this command still
requires Accessibility permission.

With two fingers extended and the ring and pinky curled, vertical movement
scrolls instead of moving the cursor. Scroll events are also live-only.

The pointer defaults to a palm anchor, which avoids the index fingertip moving
when pinching. Set `pointer_anchor` to `fingertip` or `mcp` in `config.py` if
needed. `pointer_mode` can be `absolute` or `relative`; relative mode uses the
configured gain and speed acceleration.

Live pointer coordinates are mapped and clamped in macOS screen points using
`CGDisplayBounds(CGMainDisplayID())`. Saigai targets the main display only;
secondary displays are not included in the gesture mapping. At startup, it logs
the requested/effective live state, whether the output thread started, and the
main display bounds. Pass `--log-events` with `--live` to print the first 30
posted event types and coordinates, followed by an event-rate and last-position
summary each second. The same option works with either self-test command.

Press `d` in the preview window to toggle raw/actual pointer positions,
pinch-ratio thresholds and history, finger extension booleans/ratios, stage
timings, FPS, and capture age. A capture thread continuously replaces stale
frames with the latest frame and requests 30 FPS through AVFoundation when
available.

Record privacy-preserving landmarks and gesture diagnostics as JSONL (no camera
images are saved):

```bash
python main.py --record-landmarks session.jsonl
python main.py --replay session.jsonl
```

Replay runs the gesture state machines offline using the recorded timestamps,
without opening a camera or sending OS events. It prints a timestamped timeline
of pose changes, clicks, pause/resume toggles, and blocked pinches, followed by
a summary count.
Inference runs on a configurable 640x360 copy of the camera frame; the full-size
frame remains the preview. Adjust inference dimensions and `model_complexity`
in `config.py` for the installed MediaPipe API. The Tasks API uses its bundled
model and does not expose a model-complexity setting.

Use `python main.py --calibrate` to sample the four screen corners. The saved
`calibration.json` active region is loaded automatically and is ignored by Git.
The live output worker runs at the configured 120 Hz rate; it is disabled
without `--live`.

Press `d` for pinch, finger-pose, scroll-delta, FPS, and latency diagnostics.
The preview and debug overlay show `READY`, `PINCHING`, `CLICK`, `DRAGGING`,
`NO HAND`, and the last event log.

Run `python main.py --selftest-scroll` to post down/up Quartz scroll events
every 0.5 seconds for approximately 5 seconds without opening the camera.

Run `python main.py --calibrate-pinch` to sample relaxed and pinched poses twice.
The saved left/right press and release thresholds are loaded from
`calibration.json` automatically.

Saigai uses time-based debounced hand poses (`pose_stable_ms` and
`pose_exit_ms`): POINT moves and clicks, SCROLL scrolls, THREE enables
three-finger drag, FOUR/OPEN/FIST are detected, and a held FIST toggles pause.
The POINT pose is held through an index pinch and its configured grace period.
Cursor movement is limited by `pointer_poses` (default `POINT` and `PINCH`);
`OPEN` remains available for a future gesture.
FIST is detected from all four fingertip-to-palm ratios (`fist_tip_palm_ratio`,
default 0.8), suppresses/cancels pinches, and toggles pause after
`clutch_hold_ms`. Each fist hold toggles at most once; another toggle requires
a non-fist pose held for `clutch_rearm_ms` (default 300 ms). While paused, a
high-contrast banner stays visible, and a sustained fist shows the RESUMING
progress bar. The debug overlay shows the clutch state and the four fist ratios.
Pinch presses are ignored for `fist_guard_ms` after leaving a fist.
