"""API integration tests for FastAPI server, dual-modal sync, recorder, config, and alerts."""

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from fall_recog.protocol import EVENT_KEYS, MonotonicClock, make_event
from pc.alerts import AlertDispatcher
from pc.fusion import FusionArbiter, FusionConfig
from pc.recorder import SessionRecorder, frame_timestamps_path_for
from pc.server import EventStore, create_app
from pc.udp_source import UdpRadarSource


class _FakeCameraSource:
    def __init__(self) -> None:
        self._profile = {"profile": "standard", "suspect_sec": 3.0, "alarm_sec": 8.0, "jitter_tolerance_s": 1.2}
        self._jpeg = b"\xff\xd8\xff\xe0FAKEJPEGDATA\xff\xd9"
        self._privacy = False
        self._safe_zones: list[list[float]] = []
        self._wh_fall = 1.2

    def get_latest_jpeg(self) -> bytes:
        return self._jpeg

    def get_latest_state(self):
        return None, {
            "fps": 20.0,
            "privacy_mode": self._privacy,
            "safe_zones": list(self._safe_zones),
        }

    def get_telemetry_series(self, limit: int = 80):
        return [{"t_ms": 100, "wh_ratio": 0.45, "torso_angle_deg": 5.0, "hip_vy": 0.01, "lying_elapsed_s": 0.0, "state": "normal"}]

    def reset(self) -> None:
        pass

    def set_profile(self, profile: str, suspect_sec=None, alarm_sec=None) -> dict:
        if profile == "demo":
            self._profile.update({"profile": "demo", "suspect_sec": 1.0, "alarm_sec": 3.0})
        else:
            self._profile.update({"profile": "standard", "suspect_sec": 3.0, "alarm_sec": 8.0})
        return dict(self._profile)

    def get_profile(self) -> dict:
        return dict(self._profile)

    def set_privacy_mode(self, enabled: bool) -> bool:
        self._privacy = bool(enabled)
        return self._privacy

    def update_thresholds(self, params: dict) -> dict:
        if "wh_fall_thresh" in params:
            self._wh_fall = float(params["wh_fall_thresh"])
        if "safe_zones" in params:
            self._safe_zones = list(params["safe_zones"])
        if "privacy_mode" in params:
            self._privacy = bool(params["privacy_mode"])
        return self.get_config_snapshot()

    def get_config_snapshot(self) -> dict:
        return {
            **self._profile,
            "wh_fall_thresh": self._wh_fall,
            "privacy_mode": self._privacy,
            "safe_zones": list(self._safe_zones),
        }


class _ManualClock(MonotonicClock):
    def __init__(self) -> None:
        super().__init__(start_s=0.0)
        self._t_s = 0.0

    def advance(self, delta_s: float) -> None:
        self._t_s += delta_s

    def now_s(self) -> float:
        return self._t_s


class TestServerApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.clock = _ManualClock()
        self.fusion = FusionArbiter(config=FusionConfig(window_s=2.0, radar_timeout_s=5.0))
        self.fake_cam = _FakeCameraSource()
        self.udp_src = UdpRadarSource(clock=self.clock)
        self.recorder = SessionRecorder(base_dir=str(self.tmp_dir / "recorded"))
        self.snap_dir = str(self.tmp_dir / "snapshots")
        self.alerts = AlertDispatcher(voice_enabled=False)
        self.log_file = str(self.tmp_dir / "events.jsonl")
        self.store = EventStore(
            clock=self.clock,
            fusion=self.fusion,
            camera_source=self.fake_cam,
            udp_source=self.udp_src,
            recorder=self.recorder,
            alert_dispatcher=self.alerts,
            log_path=self.log_file,
            snapshots_dir=self.snap_dir,
        )
        self.app = create_app(
            store=self.store,
            fusion=self.fusion,
            camera_source=self.fake_cam,
            udp_source=self.udp_src,
            recorder=self.recorder,
            alert_dispatcher=self.alerts,
            clock=self.clock,
            snapshots_dir=self.snap_dir,
            config_path=str(self.tmp_dir / "config.json"),
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        if self.recorder.is_recording():
            self.recorder.stop(discard=True)
        self.alerts.stop()
        self.store.close()
        self.fusion.close()
        self._tmp.cleanup()

    def test_root_event_contract_and_auto_snapshot(self) -> None:
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("跌倒监测系统", r_home.text)

        bad_missing = {"device_id": "cam-1", "t_ms": 100}
        self.assertEqual(self.client.post("/api/events", json=bad_missing).status_code, 422)

        bad_extra = make_event(device_id="cam-1", t_ms=100, frame_id=1)
        bad_extra["extra_field"] = 123
        self.assertEqual(self.client.post("/api/events", json=bad_extra).status_code, 422)

        cam_ev = make_event(
            device_id="cam-1",
            t_ms=500,
            frame_id=12,
            state="suspect",
            action="fall",
            reason="fast_then_still",
            human=1,
        )
        self.assertEqual(self.client.post("/api/events", json=cam_ev).status_code, 200)
        self.assertEqual(self.client.post("/api/simulate/radar", json={"mode": "suspect"}).status_code, 200)

        r_state = self.client.get("/api/state")
        self.assertEqual(r_state.status_code, 200)
        body = r_state.json()
        self.assertIn("cam-1", body["devices"])
        self.assertIn("ws63-1", body["devices"])
        self.assertIn("fusion-1", body["devices"])
        self.assertEqual(body["devices"]["fusion-1"]["state"], "alarm")
        self.assertEqual(tuple(body["devices"]["cam-1"].keys()), EVENT_KEYS)
        self.assertIn("radar_diag", body)
        self.assertIn("alert_status", body)

        snaps = self.client.get("/api/snapshots").json()["snapshots"]
        self.assertGreaterEqual(len(snaps), 1)
        r_img = self.client.get(snaps[0]["url"])
        self.assertEqual(r_img.status_code, 200)
        self.assertTrue(r_img.content.startswith(b"\xff\xd8"))

        r_reset = self.client.post("/api/reset")
        self.assertEqual(r_reset.status_code, 200)
        self.assertEqual(r_reset.json()["snapshot"]["devices"]["fusion-1"]["state"], "normal")

    def test_mode_syncs_camera_and_radar_and_recording_mark_discard(self) -> None:
        r_mode = self.client.post("/api/mode", json={"profile": "demo"})
        self.assertEqual(r_mode.status_code, 200)
        self.assertEqual(r_mode.json()["profile"]["suspect_sec"], 1.0)
        self.assertEqual(r_mode.json()["profile"]["alarm_sec"], 3.0)
        # Verify radar detector was synchronized too!
        self.assertEqual(self.udp_src.get_profile()["profile"], "demo")
        self.assertEqual(self.udp_src.get_profile()["suspect_sec"], 1.0)

        # Record + Mark + Save
        r_start = self.client.post("/api/record/start", json={"scenario": "fall"})
        self.assertEqual(r_start.status_code, 200)
        self.assertTrue(r_start.json()["recording"]["active"])

        dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.recorder.write_frame(dummy_frame, t_ms=10)
        self.recorder.write_frame(dummy_frame, t_ms=80)
        self.recorder.write_radar("[RADAR_SAMPLE] gear=2 rng=1.7 vel=-1.2 snr=18.0 hm=1", {"gear": 2})

        r_mark = self.client.post("/api/record/mark", json={"fall_start_s": 1.25})
        self.assertEqual(r_mark.status_code, 200)
        self.assertEqual(r_mark.json()["fall_start_s"], 1.25)

        r_stop = self.client.post("/api/record/stop", json={})
        self.assertEqual(r_stop.status_code, 200)
        saved = r_stop.json()["result"]["saved"]
        self.assertIsNotNone(saved)
        self.assertEqual(saved["frames"], 2)
        self.assertEqual(saved["fall_start_s"], 1.25)
        self.assertTrue(Path(saved["video_path"]).exists())
        self.assertTrue(Path(saved["radar_log_path"]).exists())
        self.assertTrue(frame_timestamps_path_for(saved["video_path"]).exists())
        self.assertTrue((self.tmp_dir / "recorded" / "manifest.csv").exists())

        # Record + Discard -> must clean up files and keep clip_count at 1
        self.client.post("/api/record/start", json={"scenario": "walk"})
        self.recorder.write_frame(dummy_frame, t_ms=15)
        r_disc = self.client.post("/api/record/stop", json={"discard": True})
        self.assertEqual(r_disc.status_code, 200)
        self.assertTrue(r_disc.json()["result"]["discarded"])
        self.assertEqual(r_disc.json()["result"]["clip_count"], 1)

    def test_privacy_hot_config_telemetry_and_timeout_degradation_event(self) -> None:
        r_priv = self.client.post("/api/privacy", json={"enabled": True})
        self.assertEqual(r_priv.status_code, 200)
        self.assertTrue(r_priv.json()["privacy_mode"])

        r_cfg = self.client.post(
            "/api/config",
            json={
                "save": True,
                "camera": {"wh_fall_thresh": 1.35, "safe_zones": [[0.1, 0.5, 0.5, 0.9]]},
                "alerts": {"webhook_url": "https://example.com/hook", "voice_enabled": False},
            },
        )
        self.assertEqual(r_cfg.status_code, 200)
        self.assertTrue((self.tmp_dir / "config.json").exists())
        self.assertAlmostEqual(self.fake_cam._wh_fall, 1.35)

        r_tel = self.client.get("/api/telemetry")
        self.assertEqual(r_tel.status_code, 200)
        self.assertEqual(len(r_tel.json()["camera"]), 1)

        # Simulate radar online -> cam alarm (veto) -> 6s later radar times out -> step_fusion_tick logs alarm!
        self.clock.advance(1.0)
        self.client.post(
            "/api/events",
            json=make_event(device_id="ws63-1", t_ms=1000, frame_id=1, state="normal", action="still", reason="idle", human=1),
        )
        self.client.post(
            "/api/events",
            json=make_event(device_id="cam-1", t_ms=1000, frame_id=1, state="alarm", action="fall", reason="fast_then_still", human=1),
        )
        self.assertEqual(self.client.get("/api/state").json()["devices"]["fusion-1"]["state"], "suspect")

        self.clock.advance(6.0)
        st = self.client.get("/api/state").json()
        self.assertEqual(st["devices"]["fusion-1"]["state"], "alarm")
        self.assertEqual(st["devices"]["fusion-1"]["reason"], "degraded:fast_then_still")
        log_lines = Path(self.log_file).read_text(encoding="utf-8")
        self.assertIn("degraded:fast_then_still", log_lines)

    def test_webhook_delivery_on_test_alert(self) -> None:
        received: list[dict] = []

        class _HookHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                received.append(json.loads(body))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, format, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _HookHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            self.alerts.update_settings(webhook_url=f"http://127.0.0.1:{port}/hook")
            r = self.client.post("/api/alerts/test")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["queued"])
            for _ in range(40):
                if received:
                    break
                threading.Event().wait(0.05)
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["event"]["reason"], "manual_test")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
