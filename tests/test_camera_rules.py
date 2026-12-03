"""Unit tests for CameraFallDetector and MultiPersonFallManager."""

import unittest

import numpy as np

from fall_recog.protocol import EVENT_KEYS
from pc.camera_source import (
    CameraFallConfig,
    CameraFallDetector,
    MultiPersonFallManager,
    PoseObservation,
    compute_torso_angle_deg,
)


def _make_kps(
    shoulder: tuple[float, float],
    hip: tuple[float, float],
    visible_count: int = 17,
) -> np.ndarray:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[5] = [shoulder[0] - 15, shoulder[1], 0.9]
    kps[6] = [shoulder[0] + 15, shoulder[1], 0.9]
    kps[11] = [hip[0] - 12, hip[1], 0.9]
    kps[12] = [hip[0] + 12, hip[1], 0.9]
    for i in range(17):
        if i in (5, 6, 11, 12):
            continue
        kps[i] = [shoulder[0], shoulder[1], 0.8]
    if visible_count < 17:
        for i in range(17 - visible_count):
            idx = 16 - i
            kps[idx, 2] = 0.05
    return kps


class TestCameraRules(unittest.TestCase):
    def test_torso_angle_geometry_and_single_side_occlusion(self) -> None:
        upright = _make_kps((300, 120), (300, 260))
        lying = _make_kps((200, 380), (360, 380))
        self.assertAlmostEqual(compute_torso_angle_deg(upright), 0.0, delta=1.0)
        self.assertAlmostEqual(compute_torso_angle_deg(lying), 90.0, delta=1.0)

        # Left side completely vertical, right shoulder occluded -> should use left-side (5->11) = 0 deg
        side_occ = np.zeros((17, 3), dtype=np.float32)
        side_occ[5] = [280, 100, 0.95]
        side_occ[6] = [330, 100, 0.05]  # occluded right shoulder
        side_occ[11] = [280, 240, 0.95]
        side_occ[12] = [320, 240, 0.95]
        angle = compute_torso_angle_deg(side_occ)
        self.assertIsNotNone(angle)
        self.assertAlmostEqual(angle, 0.0, delta=1.0)

    def test_standing_and_bending_stay_normal(self) -> None:
        det = CameraFallDetector()
        for i in range(25):
            t_ms = i * 200
            obs = PoseObservation(
                bbox=(250, 80, 370, 360),
                frame_w=640,
                frame_h=480,
                keypoints=_make_kps((310, 120), (310, 230)),
            )
            ev, _m = det.update(obs, t_ms=t_ms, frame_id=i + 1)
            self.assertEqual(tuple(ev.keys()), EVENT_KEYS)
            self.assertEqual(ev["state"], "normal")

        # Bending/squatting: w/h = 0.857, angle ~35.5 deg -> still normal over 4s
        for j in range(20):
            t_ms = 5000 + j * 200
            obs = PoseObservation(
                bbox=(250, 200, 370, 340),
                frame_w=640,
                frame_h=480,
                keypoints=_make_kps((345, 220), (295, 290)),
            )
            ev, _m = det.update(obs, t_ms=t_ms, frame_id=30 + j)
            self.assertEqual(ev["state"], "normal")

    def test_rapid_fall_suspect_alarm_and_recover(self) -> None:
        det = CameraFallDetector()
        for i in range(5):
            obs = PoseObservation(
                bbox=(260, 80, 360, 340),
                frame_w=640,
                frame_h=480,
                keypoints=_make_kps((310, 120), (310, 200)),
            )
            det.update(obs, t_ms=i * 200, frame_id=i + 1)

        drop_obs = PoseObservation(
            bbox=(200, 310, 440, 420),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((220, 385), (380, 390)),
        )
        ev, m = det.update(drop_obs, t_ms=1200, frame_id=6)
        self.assertGreaterEqual(m["hip_vy"], 0.45)
        self.assertEqual(ev["state"], "normal")

        seen_suspect = False
        seen_alarm = False
        for step in range(1, 45):
            t_ms = 1200 + step * 200
            ev, _ = det.update(drop_obs, t_ms=t_ms, frame_id=6 + step)
            if t_ms == 4200:
                self.assertEqual(ev["state"], "suspect")
                self.assertEqual(ev["reason"], "fast_then_still")
                seen_suspect = True
            if t_ms == 9200:
                self.assertEqual(ev["state"], "alarm")
                self.assertEqual(ev["reason"], "fast_then_still")
                seen_alarm = True
        self.assertTrue(seen_suspect and seen_alarm)

        stand_obs = PoseObservation(
            bbox=(260, 80, 360, 340),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((310, 120), (310, 200)),
        )
        stand_reasons = []
        for k in range(6):
            ev, _ = det.update(stand_obs, t_ms=10200 + k * 200, frame_id=60 + k)
            stand_reasons.append(ev["reason"])
        self.assertEqual(ev["state"], "normal")
        self.assertIn("recovered", stand_reasons)

    def test_axial_front_back_fall_and_seated_recovery(self) -> None:
        det = CameraFallDetector()
        stand_obs = PoseObservation(
            bbox=(260, 60, 360, 340),  # bh = 280 (0.583)
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((310, 110), (310, 200)),  # hip_y = 200/480 = 0.417
        )
        for i in range(4):
            det.update(stand_obs, t_ms=i * 200, frame_id=i + 1)

        # Person falls directly toward camera: w/h stays 0.85 (<1.2), angle 42 deg (<55),
        # but bbox height drops 280->120 (0.43x) and hip drops to 380/480=0.79 (+0.37)
        axial_obs = PoseObservation(
            bbox=(255, 310, 357, 430),  # w/h = 102/120 = 0.85
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((270, 340), (310, 385)),  # atan2(40,45) = 41.6 deg
        )
        ev, m = det.update(axial_obs, t_ms=1000, frame_id=5)
        self.assertTrue(m["axial_drop"])
        for step in range(1, 20):
            ev, _ = det.update(axial_obs, t_ms=1000 + step * 200, frame_id=5 + step)
        self.assertEqual(ev["state"], "suspect")

        # Sit back upright (intermediate pose: not lying, not standing) for 4.2s -> recovered_seated
        sit_obs = PoseObservation(
            bbox=(250, 200, 370, 330),  # w/h = 0.923
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((310, 220), (310, 290)),
        )
        for k in range(22):
            ev, _ = det.update(sit_obs, t_ms=5200 + k * 200, frame_id=30 + k)
        self.assertEqual(ev["state"], "normal")
        self.assertEqual(ev["reason"], "recovered_seated")

    def test_safe_zone_suppresses_calm_lying(self) -> None:
        cfg = CameraFallConfig(safe_zones=[[0.1, 0.5, 0.9, 0.95]])
        det = CameraFallDetector(config=cfg)
        sofa_lie = PoseObservation(
            bbox=(200, 310, 440, 420),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((220, 380), (380, 385)),
        )
        for step in range(25):
            ev, m = det.update(sofa_lie, t_ms=step * 200, frame_id=step + 1)
            self.assertTrue(m["in_safe_zone"])
            self.assertEqual(ev["state"], "normal")
        self.assertEqual(ev["reason"], "safe_zone")

    def test_keypoint_loss_plus_bbox_jump_triggers_suspect(self) -> None:
        det = CameraFallDetector()
        stand_obs = PoseObservation(
            bbox=(260, 80, 360, 340),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((310, 120), (310, 200), visible_count=15),
        )
        det.update(stand_obs, t_ms=0, frame_id=1)
        det.update(stand_obs, t_ms=200, frame_id=2)

        lost_obs = PoseObservation(
            bbox=(180, 340, 420, 470),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((220, 390), (380, 395), visible_count=2),
        )
        for idx in range(18):
            ev, _ = det.update(lost_obs, t_ms=400 + idx * 200, frame_id=3 + idx)
        self.assertEqual(ev["state"], "suspect")
        self.assertEqual(ev["reason"], "posture_change")

    def test_brief_jitter_does_not_reset_lying_timer(self) -> None:
        det = CameraFallDetector()
        lying_obs = PoseObservation(
            bbox=(200, 320, 440, 430),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((220, 385), (380, 390)),
        )
        det.update(lying_obs, t_ms=0, frame_id=1)
        det.update(lying_obs, t_ms=1500, frame_id=2)
        det.update(PoseObservation(bbox=None, frame_w=640, frame_h=480), t_ms=2500, frame_id=3)
        ev, _ = det.update(lying_obs, t_ms=3100, frame_id=4)
        self.assertEqual(ev["state"], "suspect")

    def test_demo_profile_and_immediate_standing_action(self) -> None:
        det = CameraFallDetector()
        prof = det.set_profile("demo")
        self.assertEqual(prof["suspect_sec"], 1.0)
        self.assertEqual(prof["alarm_sec"], 3.0)

        lying_obs = PoseObservation(
            bbox=(200, 320, 440, 430),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((220, 385), (380, 390)),
        )
        stand_obs = PoseObservation(
            bbox=(260, 80, 360, 340),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((310, 120), (310, 200)),
        )
        det.update(lying_obs, t_ms=0, frame_id=1)
        ev_lie, _ = det.update(lying_obs, t_ms=400, frame_id=2)
        self.assertEqual(ev_lie["action"], "lying")
        ev_stand, _ = det.update(stand_obs, t_ms=600, frame_id=3)
        self.assertEqual(ev_stand["state"], "normal")
        self.assertEqual(ev_stand["action"], "stand")

        det.reset()
        det.set_profile("demo")
        det.update(lying_obs, t_ms=1000, frame_id=10)
        ev_s, _ = det.update(lying_obs, t_ms=2000, frame_id=11)
        self.assertEqual(ev_s["state"], "suspect")
        ev_a, _ = det.update(lying_obs, t_ms=4000, frame_id=12)
        self.assertEqual(ev_a["state"], "alarm")

    def test_multiperson_manager_isolates_tracks(self) -> None:
        mgr = MultiPersonFallManager()
        mgr.set_profile("demo")
        person_stand = PoseObservation(
            bbox=(60, 80, 160, 340),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((110, 120), (110, 200)),
            track_id=1,
        )
        person_fall = PoseObservation(
            bbox=(300, 320, 520, 430),
            frame_w=640,
            frame_h=480,
            keypoints=_make_kps((330, 385), (470, 390)),
            track_id=2,
        )
        for step in range(8):
            ev, m, people = mgr.update_observations([person_stand, person_fall], t_ms=step * 250, frame_id=step + 1)
        self.assertEqual(len(people), 2)
        self.assertEqual(m["person_count"], 2)
        self.assertEqual(m["track_id"], 2)
        self.assertEqual(ev["state"], "suspect")


if __name__ == "__main__":
    unittest.main()
