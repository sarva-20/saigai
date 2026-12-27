import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import main
from recording import (
    print_replay_timeline,
    read_landmark_recording,
    replay_landmark_file,
    write_landmark_frame,
)
from test_live_pipeline import fist_hand, point_hand


class LandmarkRecordingTests(unittest.TestCase):
    def test_jsonl_recording_replays_click_pause_pose_and_blocked_events(self) -> None:
        frames = [
            (0.00, point_hand()),
            (0.10, point_hand()),
            (0.20, point_hand()),
            (0.30, point_hand()),
            (0.40, point_hand()),
            (0.50, point_hand()),
            (0.60, point_hand(pinch=True)),
            (0.70, point_hand(pinch=True)),
            (0.80, point_hand(pinch=True)),
            (0.90, point_hand()),
            (1.00, point_hand()),
            (1.10, point_hand()),
            (1.20, point_hand()),
            (1.30, fist_hand()),
            (1.70, fist_hand()),
            (2.00, fist_hand()),
        ]
        states = {
            "pose": "POINT",
            "mode": "POINT",
            "pinch_ratio": 0.2,
            "press_threshold": 0.45,
            "release_threshold": 0.60,
            "right_pinch_ratio": 0.8,
            "right_press_threshold": 0.48,
            "right_release_threshold": 0.63,
            "fist_ratios": {"index": 0.9, "middle": 0.9, "ring": 0.9, "pinky": 0.9},
            "clutch_state": "armed",
            "blocked_reason": "none",
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "session.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for timestamp, landmarks in frames:
                    write_landmark_frame(stream, timestamp, landmarks, states)

            recorded_frames = read_landmark_recording(path)
            self.assertEqual(len(recorded_frames), len(frames))
            self.assertEqual(len(recorded_frames[0].landmarks), 21)
            self.assertEqual(len(recorded_frames[0].landmarks[0]), 3)
            self.assertEqual(recorded_frames[0].states["clutch_state"], "armed")

            events, counts = replay_landmark_file(path)

        categories = [category for _, category, _ in events]
        self.assertIn("pose", categories)
        self.assertIn("click", categories)
        self.assertIn("pause", categories)
        self.assertIn("blocked", categories)
        self.assertEqual(counts["clicks"], 1)
        self.assertEqual(counts["pauses"], 1)
        self.assertGreater(counts["pose_changes"], 1)
        self.assertGreater(counts["blocked"], 0)

        timeline = []
        print_replay_timeline(events, counts, timeline.append)
        self.assertTrue(any("CLICK" in line for line in timeline))
        self.assertTrue(any("PAUSED" in line for line in timeline))
        self.assertTrue(any("blocked:" in line for line in timeline))
        self.assertTrue(timeline[-1].startswith("Summary:"))

    def test_handless_frames_write_null_landmarks_without_image_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "session.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                write_landmark_frame(stream, 1.25, None, {"pose": "NO HAND"})
            entry = json.loads(path.read_text(encoding="utf-8"))

        self.assertFalse(entry["hand_present"])
        self.assertIsNone(entry["landmarks"])
        self.assertNotIn("image", entry)

    def test_malformed_landmark_count_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "bad.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "timestamp": 1.0,
                        "hand_present": True,
                        "landmarks": [[0.0, 0.0, 0.0]],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "21 xyz landmarks"):
                read_landmark_recording(path)

    def test_replay_cli_runs_without_opening_camera(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "session.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                write_landmark_frame(stream, 1.0, point_hand(), {})
            args = SimpleNamespace(replay=path, record_landmarks=None)
            output = StringIO()
            with (
                patch.object(main, "parse_args", return_value=args),
                patch.object(
                    main.cv2,
                    "VideoCapture",
                    side_effect=AssertionError("replay must not open camera"),
                ),
                patch.object(
                    main,
                    "Controller",
                    side_effect=AssertionError("replay must not create a controller"),
                ),
                redirect_stdout(output),
            ):
                main.main()

        self.assertIn("Summary:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
