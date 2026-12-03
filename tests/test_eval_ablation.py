"""Unit tests for offline ablation metrics, frame timestamp loading & premature alarm handling."""

import json
import tempfile
import unittest
from pathlib import Path

from fall_recog.protocol import make_event
from pc.eval_ablation import _summarize, evaluate_clip_streams, load_frame_timestamps_ms
from pc.recorder import frame_timestamps_path_for


class TestEvalAblation(unittest.TestCase):
    def test_premature_alarm_not_counted_as_negative_latency(self) -> None:
        radar_seq = [
            (2.0, make_event(device_id="ws63-1", t_ms=2000, frame_id=1, state="normal", action="still", reason="idle", human=1)),
            (13.0, make_event(device_id="ws63-1", t_ms=13000, frame_id=2, state="alarm", action="fall", reason="fast_then_still", human=1)),
        ]
        # Camera falsely alarmed at t=1.0s (before fall_start_s=5.0s), recovered, then caught real fall at t=13.5s
        cam_seq = [
            (1.0, make_event(device_id="cam-1", t_ms=1000, frame_id=1, state="alarm", action="fall", reason="posture_change", human=1)),
            (2.0, make_event(device_id="cam-1", t_ms=2000, frame_id=2, state="normal", action="stand", reason="recovered", human=1)),
            (13.5, make_event(device_id="cam-1", t_ms=13500, frame_id=3, state="alarm", action="fall", reason="fast_then_still", human=1)),
        ]
        r_res, c_res, f_res = evaluate_clip_streams(
            clip_id="fall_01",
            label="fall",
            fall_start_s=5.0,
            radar_seq=radar_seq,
            camera_seq=cam_seq,
        )
        self.assertTrue(r_res.alarmed)
        self.assertAlmostEqual(r_res.latency_s, 8.0)
        self.assertFalse(r_res.early_fp)

        self.assertTrue(c_res.alarmed)
        self.assertTrue(c_res.early_fp)
        self.assertAlmostEqual(c_res.latency_s, 8.5)

        # Fusion vetoed the premature 1.0s camera alarm (radar was normal at 2.0s) and confirmed true fall
        self.assertTrue(f_res.alarmed)
        self.assertGreaterEqual(f_res.latency_s, 0.0)

    def test_missing_radar_excluded_from_radar_only_denominator(self) -> None:
        cam_seq = [
            (1.0, make_event(device_id="cam-1", t_ms=1000, frame_id=1, state="alarm", action="fall", reason="fast_then_still", human=1)),
        ]
        r_res, c_res, f_res = evaluate_clip_streams(
            clip_id="urfall_01",
            label="fall",
            fall_start_s=0.0,
            radar_seq=[],
            camera_seq=cam_seq,
        )
        self.assertFalse(r_res.applicable)
        self.assertTrue(c_res.applicable)
        self.assertTrue(f_res.applicable)
        summary = _summarize("仅雷达", [r_res])
        self.assertEqual(summary["clips"], 0)
        self.assertEqual(summary["recall"], "-")

    def test_load_frame_timestamps_ms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vp = Path(tmp) / "clip1.mp4"
            vp.write_bytes(b"")
            ts_path = frame_timestamps_path_for(vp)
            ts_path.write_text(
                json.dumps({"frame_id": 1, "t_ms": 0}) + "\n" + json.dumps({"frame_id": 2, "t_ms": 67}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(load_frame_timestamps_ms(vp), [0, 67])


if __name__ == "__main__":
    unittest.main()
