"""Unit tests for FusionArbiter (confirm, sliding window, veto, degraded, occluded fallback)."""

import tempfile
import unittest
from pathlib import Path

from fall_recog.protocol import make_event
from pc.fusion import FusionArbiter, FusionConfig


class TestFusionArbiter(unittest.TestCase):
    def test_degraded_mode_on_radar_absent_or_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "fusion.jsonl"
            arb = FusionArbiter(
                config=FusionConfig(window_s=2.0, radar_timeout_s=5.0),
                log_path=str(log_file),
            )
            try:
                cam_suspect = make_event(
                    device_id="cam-1",
                    t_ms=1000,
                    frame_id=10,
                    state="suspect",
                    action="fall",
                    reason="fast_then_still",
                    human=1,
                )
                fev = arb.update_camera(cam_suspect, now_s=1.0)
                self.assertEqual(fev["state"], "suspect")
                self.assertTrue(fev["reason"].startswith("degraded:"))
                self.assertEqual(arb.get_status(1.0)["mode"], "DEGRADED")
                self.assertIn("DEGRADED", log_file.read_text(encoding="utf-8"))
            finally:
                arb.close()

    def test_radar_veto_holds_suspect_and_logs_veto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "fusion.jsonl"
            arb = FusionArbiter(
                config=FusionConfig(window_s=2.0, radar_timeout_s=5.0),
                log_path=str(log_file),
            )
            try:
                radar_norm = make_event(
                    device_id="ws63-1",
                    t_ms=1000,
                    frame_id=1,
                    state="normal",
                    action="still",
                    reason="idle",
                    rng=2.1,
                    vel=0.02,
                    human=1,
                )
                arb.update_radar(radar_norm, now_s=1.0)

                cam_alarm = make_event(
                    device_id="cam-1",
                    t_ms=1500,
                    frame_id=20,
                    state="alarm",
                    action="fall",
                    reason="posture_change",
                    human=1,
                )
                fev = arb.update_camera(cam_alarm, now_s=1.5)
                self.assertEqual(fev["state"], "suspect")
                self.assertEqual(fev["reason"], "radar_veto")
                self.assertTrue(arb.get_status(1.5)["veto_active"])
                self.assertIn("VETO", log_file.read_text(encoding="utf-8"))
            finally:
                arb.close()

    def test_both_suspect_within_window_upgrades_to_alarm(self) -> None:
        arb = FusionArbiter(config=FusionConfig(window_s=2.0, radar_timeout_s=5.0))
        cam_suspect = make_event(
            device_id="cam-1",
            t_ms=2000,
            frame_id=30,
            state="suspect",
            action="fall",
            reason="fast_then_still",
            human=1,
        )
        radar_suspect = make_event(
            device_id="ws63-1",
            t_ms=2800,
            frame_id=5,
            state="suspect",
            action="fall",
            reason="fast_then_still",
            rng=1.5,
            vel=0.01,
            human=1,
        )
        arb.update_camera(cam_suspect, now_s=2.0)
        fev = arb.update_radar(radar_suspect, now_s=2.8)
        self.assertEqual(fev["state"], "alarm")
        self.assertEqual(fev["reason"], "fusion_confirmed")

    def test_sliding_window_survives_brief_non_recovery_normal(self) -> None:
        arb = FusionArbiter(config=FusionConfig(window_s=2.0, radar_timeout_s=5.0))
        radar_suspect = make_event(
            device_id="ws63-1",
            t_ms=1000,
            frame_id=1,
            state="suspect",
            action="fall",
            reason="fast_then_still",
            rng=1.5,
            vel=0.02,
            human=1,
        )
        radar_normal_glitch = make_event(
            device_id="ws63-1",
            t_ms=1400,
            frame_id=2,
            state="normal",
            action="move",
            reason="moving",
            rng=1.6,
            vel=0.25,
            human=1,
        )
        cam_suspect = make_event(
            device_id="cam-1",
            t_ms=2200,
            frame_id=15,
            state="suspect",
            action="fall",
            reason="fast_then_still",
            human=1,
        )
        arb.update_radar(radar_suspect, now_s=1.0)
        arb.update_radar(radar_normal_glitch, now_s=1.4)
        # Still within 2.0s of radar_suspect (t=1.0 -> t=2.2) -> fusion_confirmed!
        fev = arb.update_camera(cam_suspect, now_s=2.2)
        self.assertEqual(fev["state"], "alarm")
        self.assertEqual(fev["reason"], "fusion_confirmed")

    def test_tick_with_change_detects_timeout_degradation(self) -> None:
        arb = FusionArbiter(config=FusionConfig(window_s=2.0, radar_timeout_s=5.0))
        arb.update_radar(
            make_event(device_id="ws63-1", t_ms=1000, frame_id=1, state="normal", action="still", reason="idle", human=1),
            now_s=1.0,
        )
        arb.update_camera(
            make_event(device_id="cam-1", t_ms=1500, frame_id=2, state="alarm", action="fall", reason="fast_then_still", human=1),
            now_s=1.5,
        )
        # Before timeout: radar_veto holds at suspect
        ev1, ch1 = arb.tick_with_change(now_s=3.0)
        self.assertFalse(ch1)
        self.assertEqual(ev1["state"], "suspect")

        # After 5s radar timeout: degrades to DEGRADED and passes through camera alarm!
        ev2, ch2 = arb.tick_with_change(now_s=6.5)
        self.assertTrue(ch2)
        self.assertEqual(ev2["state"], "alarm")
        self.assertEqual(ev2["reason"], "degraded:fast_then_still")

    def test_occluded_camera_falls_back_to_radar_suspect(self) -> None:
        arb = FusionArbiter(config=FusionConfig(window_s=2.0, radar_timeout_s=5.0))
        cam_lost = make_event(
            device_id="cam-1",
            t_ms=1000,
            frame_id=10,
            state="normal",
            action="none",
            reason="no_human",
            human=0,
        )
        radar_suspect = make_event(
            device_id="ws63-1",
            t_ms=1200,
            frame_id=3,
            state="suspect",
            action="fall",
            reason="fast_then_still",
            rng=1.4,
            vel=0.02,
            human=1,
        )
        arb.update_camera(cam_lost, now_s=1.0)
        fev = arb.update_radar(radar_suspect, now_s=1.2)
        self.assertEqual(fev["state"], "suspect")
        self.assertEqual(fev["reason"], "radar_occluded_fallback")


if __name__ == "__main__":
    unittest.main()
