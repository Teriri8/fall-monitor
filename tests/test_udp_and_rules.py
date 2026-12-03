"""Unit and integration tests for board_log parser, FallDetector, and UDP receiver."""

import time
import unittest

from fall_recog.board_log import parse_radar_payload
from fall_recog.protocol import EVENT_KEYS
from fall_recog.rules import FallDetector
from pc.serial_udp_bridge import should_forward_line
from pc.udp_source import UdpRadarSource, send_udp_payload


class TestUdpAndRadarRules(unittest.TestCase):
    def test_parse_text_and_json_formats(self) -> None:
        s1 = parse_radar_payload("[RADAR_SAMPLE] gear=2 rng=1.85 vel=-1.20 snr=18.5 hm=1", fallback_frame_id=7)
        self.assertIsNotNone(s1)
        assert s1 is not None
        self.assertEqual(s1.frame_id, 7)
        self.assertEqual(s1.gear, 2)
        self.assertAlmostEqual(s1.rng, 1.85)
        self.assertAlmostEqual(s1.vel, -1.20)
        self.assertEqual(s1.human, 1)

        s2 = parse_radar_payload('{"gear": 0, "rng": 0.0, "vel": 0.0, "snr": 2.0, "human": 0}', fallback_frame_id=8)
        self.assertIsNotNone(s2)
        assert s2 is not None
        self.assertEqual(s2.human, 0)

        # Nested recorder JSON format should also parse cleanly via raw fallback
        s3 = parse_radar_payload('{"t_ms": 120, "raw": "[RADAR_SAMPLE] gear=2 rng=1.60 vel=-1.1 snr=17.0 hm=1"}', 9)
        self.assertIsNotNone(s3)
        assert s3 is not None
        self.assertAlmostEqual(s3.vel, -1.1)

        self.assertIsNone(parse_radar_payload("random noise line"))

    def test_radar_fall_snr_guard_and_rebound_debounce(self) -> None:
        det = FallDetector()
        base = parse_radar_payload("[RADAR_SAMPLE] gear=1 rng=2.20 vel=0.04 snr=17.0 hm=1", 1)
        assert base is not None
        det.update(base, t_ms=0)

        # Low-SNR spike must be ignored and NOT trigger fall impact
        noisy = parse_radar_payload("[RADAR_SAMPLE] gear=2 rng=0.80 vel=-2.10 snr=2.1 hm=1", 2)
        assert noisy is not None
        ev_noisy = det.update(noisy, t_ms=400)
        self.assertEqual(ev_noisy["reason"], "low_snr_ignored")
        self.assertFalse(det._impact_detected)

        impact = parse_radar_payload("[RADAR_SAMPLE] gear=2 rng=1.60 vel=-1.30 snr=21.0 hm=1", 3)
        assert impact is not None
        det.update(impact, t_ms=800)

        still = parse_radar_payload("[RADAR_SAMPLE] gear=2 rng=1.58 vel=0.03 snr=18.0 hm=1", 4)
        assert still is not None
        det.update(still, t_ms=1400)
        ev_susp = det.update(still, t_ms=4500)
        self.assertEqual(ev_susp["state"], "suspect")
        self.assertEqual(tuple(ev_susp.keys()), EVENT_KEYS)

        ev_alarm = det.update(still, t_ms=9600)
        self.assertEqual(ev_alarm["state"], "alarm")

        # Single-frame mild rebound glitch (vel < rebound_fast_vel) does NOT cancel immediately
        mild_glitch = parse_radar_payload("[RADAR_SAMPLE] gear=1 rng=2.15 vel=0.30 snr=19.0 hm=1", 6)
        assert mild_glitch is not None
        ev_hold = det.update(mild_glitch, t_ms=10000)
        self.assertEqual(ev_hold["state"], "alarm")

        # 2nd consecutive rebound frame cancels cleanly
        ev_cancel = det.update(mild_glitch, t_ms=10500)
        self.assertEqual(ev_cancel["state"], "normal")
        self.assertEqual(ev_cancel["reason"], "rebound")

    def test_radar_impact_expiration_and_profile_sync(self) -> None:
        det = FallDetector()
        prof = det.set_profile("demo")
        self.assertEqual(prof["suspect_sec"], 1.0)
        self.assertEqual(prof["alarm_sec"], 3.0)

        base = parse_radar_payload("[RADAR_SAMPLE] gear=1 rng=2.20 vel=0.04 snr=17.0 hm=1", 1)
        impact = parse_radar_payload("[RADAR_SAMPLE] gear=2 rng=1.60 vel=-1.20 snr=20.0 hm=1", 2)
        walking = parse_radar_payload("[RADAR_SAMPLE] gear=2 rng=1.50 vel=-0.35 snr=18.0 hm=1", 3)
        assert base is not None and impact is not None and walking is not None

        det.update(base, t_ms=0)
        det.update(impact, t_ms=500)
        # Keep moving past impact_expire_sec (2.5s) -> impact should expire
        ev = det.update(walking, t_ms=3300)
        self.assertEqual(ev["state"], "normal")
        self.assertEqual(ev["reason"], "impact_expired")

    def test_real_udp_loopback_multiline_and_diagnostics(self) -> None:
        received: list[dict] = []
        src = UdpRadarSource(host="127.0.0.1", port=0, on_event=received.append)
        src.set_profile("demo")
        src.start()
        try:
            assert src._sock is not None
            bound_port = src._sock.getsockname()[1]
            batch = (
                "[RADAR_SAMPLE] gear=1 rng=2.20 vel=0.04 snr=18.0 hm=1\n"
                "[RADAR_SAMPLE] gear=2 rng=1.65 vel=-1.25 snr=19.5 hm=1\n"
            )
            send_udp_payload("127.0.0.1", bound_port, batch)
            deadline = time.monotonic() + 2.0
            while len(received) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(len(received), 2)
            self.assertEqual(received[0]["device_id"], "ws63-1")
            self.assertEqual(tuple(received[1].keys()), EVENT_KEYS)
            diag = src.get_diagnostics()
            self.assertEqual(diag["rx_count"], 2)
            self.assertEqual(diag["profile"]["profile"], "demo")
            self.assertGreater(diag["packet_hz"], 0.0)
        finally:
            src.stop()

    def test_serial_bridge_line_filter(self) -> None:
        self.assertTrue(should_forward_line("[RADAR_SAMPLE] gear=2 rng=1.85 vel=-1.20 snr=18.5 hm=1"))
        self.assertTrue(should_forward_line('{"gear":1,"rng":2.0,"vel":0.1,"snr":16.0,"human":1}'))
        self.assertFalse(should_forward_line("booting ws63 wifi driver..."))


if __name__ == "__main__":
    unittest.main()
