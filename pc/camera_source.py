"""Camera capture, YOLOv8n-pose tracking, multi-person fall detection & privacy overlay."""

from __future__ import annotations

import argparse
import collections
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from fall_recog.protocol import MonotonicClock, make_event, resolve_profile_thresholds

DEFAULT_USB_CAMERA_INDEX = 1  # Verified external USB camera ("HD video") via DirectShow

COCO_SKELETON: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def parse_camera_source(source: str | int) -> tuple[str, int | str]:
    """Classify a camera source spec into ('usb'|'rtsp'|'http'|'file', value)."""
    if isinstance(source, int):
        return ("usb", source)
    text = str(source).strip()
    if text.lower().startswith("usb:"):
        return ("usb", int(text.split(":", 1)[1]))
    if text.isdigit():
        return ("usb", int(text))
    lower = text.lower()
    if lower.startswith("rtsp://"):
        return ("rtsp", text)
    if lower.startswith("http://") or lower.startswith("https://"):
        return ("http", text)
    return ("file", text)


def list_cameras(max_index: int = 4) -> list[dict[str, Any]]:
    """Probe available camera indices and match DirectShow names on Windows."""
    dshow_names: dict[int, str] = {}
    if os.name == "nt":
        ps_script = (
            "$code = @'\n"
            "using System; using System.Collections.Generic; using System.Runtime.InteropServices; using System.Runtime.InteropServices.ComTypes;\n"
            "public class DShowEnum {\n"
            "  [ComImport, Guid(\"62BE5D10-60EB-11d0-BD3B-00A0C911CE86\")] class CreateDevEnum {}\n"
            "  [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid(\"29840822-5B84-11D0-BD3B-00A0C911CE86\")]\n"
            "  interface ICreateDevEnum { [PreserveSig] int CreateClassEnumerator(ref Guid pType, out IEnumMoniker ppEnumMoniker, int dwFlags); }\n"
            "  [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid(\"55272A00-42CB-11CE-8135-00AA004BB851\")]\n"
            "  interface IPropertyBag { [PreserveSig] int Read([MarshalAs(UnmanagedType.LPWStr)] string pszPropName, out object pVar, IntPtr pErrorLog); [PreserveSig] int Write([MarshalAs(UnmanagedType.LPWStr)] string pszPropName, ref object pVar); }\n"
            "  public static List<string> List() {\n"
            "    var res = new List<string>(); Guid clsid = new Guid(\"860BB310-5D01-11d0-BD3B-00A0C911CE86\");\n"
            "    var dev = (ICreateDevEnum)new CreateDevEnum(); IEnumMoniker em;\n"
            "    if (dev.CreateClassEnumerator(ref clsid, out em, 0) != 0 || em == null) return res;\n"
            "    IMoniker[] m = new IMoniker[1]; Guid bg = typeof(IPropertyBag).GUID; int i = 0;\n"
            "    while (em.Next(1, m, IntPtr.Zero) == 0) {\n"
            "      object b; m[0].BindToStorage(null, null, ref bg, out b); var bag = (IPropertyBag)b;\n"
            "      object n = \"\"; try { bag.Read(\"FriendlyName\", out n, IntPtr.Zero); } catch {}\n"
            "      res.Add(i + \"|\" + n); i++; Marshal.ReleaseComObject(bag); Marshal.ReleaseComObject(m[0]);\n"
            "    } return res;\n"
            "  }\n"
            "}\n"
            "'@\n"
            "Add-Type -TypeDefinition $code; [DShowEnum]::List()"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if "|" in line:
                        idx_s, name = line.split("|", 1)
                        if idx_s.strip().isdigit():
                            dshow_names[int(idx_s.strip())] = name.strip()
        except Exception:
            pass

    results: list[dict[str, Any]] = []
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ret, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        results.append(
            {
                "index": idx,
                "name": dshow_names.get(idx, f"Camera {idx}"),
                "opened": True,
                "readable": bool(ret and frame is not None),
                "width": w,
                "height": h,
            }
        )
    return results


@dataclass(slots=True)
class PoseObservation:
    """Single-person pose observation passed into CameraFallDetector."""

    bbox: tuple[float, float, float, float] | None  # x1, y1, x2, y2
    frame_w: int
    frame_h: int
    keypoints: np.ndarray | None = None  # shape (17, 3) -> x, y, conf
    track_id: int | None = None


@dataclass(slots=True)
class CameraFallConfig:
    """Thresholds for v2.2 multi-criterion fall state machine."""

    wh_fall_thresh: float = 1.20
    wh_stand_thresh: float = 0.85
    torso_lying_min_deg: float = 55.0
    torso_high_angle_deg: float = 65.0
    torso_high_angle_wh: float = 0.95
    torso_stand_max_deg: float = 35.0
    hip_vy_fall_thresh: float = 0.45
    hip_vy_window_s: float = 0.40
    impact_memory_s: float = 1.20
    kp_conf_thresh: float = 0.30
    kp_loss_thresh: int = 6
    kp_prev_min: int = 8
    kp_loss_wh_jump: float = 0.35
    slow_slump_confirm_s: float = 1.00
    slow_slump_extra_suspect_s: float = 1.50
    slow_slump_extra_alarm_s: float = 4.00
    axial_height_drop_ratio: float = 0.52
    axial_hip_drop_norm: float = 0.18
    axial_min_wh: float = 0.60
    suspect_sec: float = 3.0
    alarm_sec: float = 8.0
    jitter_tolerance_s: float = 1.20
    recover_sec: float = 0.80
    intermediate_recover_sec: float = 4.00
    missing_normal_frames: int = 15
    missing_normal_sec: float = 0.60
    missing_alarm_hold_sec: float = 8.0
    min_box_area_ratio: float = 0.015
    privacy_mode: bool = False
    mjpeg_max_width: int = 854
    safe_zones: list[list[float]] = field(default_factory=list)
    profile: str = "standard"


PROFILE_PRESETS: dict[str, tuple[float, float]] = {
    "standard": (3.0, 8.0),
    "demo": (1.0, 3.0),
}


def _valid_kp(keypoints: np.ndarray, idx: int, conf_thresh: float) -> tuple[float, float] | None:
    if keypoints is None or len(keypoints) <= idx:
        return None
    x, y, c = float(keypoints[idx, 0]), float(keypoints[idx, 1]), float(keypoints[idx, 2])
    if c >= conf_thresh and (x > 0.0 or y > 0.0):
        return (x, y)
    return None


def _extract_midpoint(
    keypoints: np.ndarray | None,
    idx_a: int,
    idx_b: int,
    conf_thresh: float,
) -> tuple[float, float] | None:
    if keypoints is None or len(keypoints) <= max(idx_a, idx_b):
        return None
    pts: list[tuple[float, float]] = []
    for idx in (idx_a, idx_b):
        pt = _valid_kp(keypoints, idx, conf_thresh)
        if pt is not None:
            pts.append(pt)
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def compute_torso_angle_deg(
    keypoints: np.ndarray | None,
    conf_thresh: float = 0.30,
) -> float | None:
    """Compute torso angle relative to vertical downward axis (0=upright, 90=horizontal).

    Uses shoulder/hip midpoints when symmetric keypoints are visible, and falls back to
    same-side pairs (5->11 or 6->12) on single-side occlusion to avoid cross-body skew.
    """
    if keypoints is None or len(keypoints) <= 12:
        return None

    l_sh = _valid_kp(keypoints, 5, conf_thresh)
    r_sh = _valid_kp(keypoints, 6, conf_thresh)
    l_hp = _valid_kp(keypoints, 11, conf_thresh)
    r_hp = _valid_kp(keypoints, 12, conf_thresh)

    if l_sh and r_sh and l_hp and r_hp:
        shoulder = ((l_sh[0] + r_sh[0]) * 0.5, (l_sh[1] + r_sh[1]) * 0.5)
        hip = ((l_hp[0] + r_hp[0]) * 0.5, (l_hp[1] + r_hp[1]) * 0.5)
    elif l_sh and l_hp and not (r_sh and r_hp):
        shoulder, hip = l_sh, l_hp
    elif r_sh and r_hp and not (l_sh and l_hp):
        shoulder, hip = r_sh, r_hp
    else:
        shoulder = _extract_midpoint(keypoints, 5, 6, conf_thresh)
        hip = _extract_midpoint(keypoints, 11, 12, conf_thresh)
        if shoulder is None or hip is None:
            return None

    dx = hip[0] - shoulder[0]
    dy = hip[1] - shoulder[1]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None
    return math.degrees(math.atan2(abs(dx), dy))


def normalize_safe_zones(zones: Any) -> list[list[float]]:
    """Normalize ROI safe zones into clipped [x1, y1, x2, y2] in 0..1 coordinates."""
    out: list[list[float]] = []
    if not isinstance(zones, (list, tuple)):
        return out
    for z in zones:
        if not isinstance(z, (list, tuple)) or len(z) != 4:
            continue
        try:
            x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in z]
        except (TypeError, ValueError):
            continue
        if x2 > x1 + 0.02 and y2 > y1 + 0.02:
            out.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
    return out


class CameraFallDetector:
    """Multi-criterion fall detector (bbox ratio, torso angle, hip velocity, axial drop, ROI)."""

    def __init__(
        self,
        config: CameraFallConfig | None = None,
        device_id: str = "cam-1",
    ) -> None:
        self.cfg = config or CameraFallConfig()
        self.device_id = device_id
        self.reset()

    def reset(self) -> None:
        self.state = "normal"
        self.action = "none"
        self.reason = "idle"
        self._hip_history: collections.deque[tuple[float, float]] = collections.deque(maxlen=64)
        self._pose_history: collections.deque[tuple[float, float, int]] = collections.deque(maxlen=64)
        self._recent_impact_s: float | None = None
        self._recent_impact_reason: str = "fast_then_still"
        self._lying_start_s: float | None = None
        self._last_lying_seen_s: float | None = None
        self._stand_start_s: float | None = None
        self._non_lying_start_s: float | None = None
        self._missing_frames = 0
        self._missing_start_s: float | None = None
        self._had_standing_baseline = False
        self._stand_bh_norm: float | None = None
        self._stand_hip_y_norm: float | None = None

    def set_profile(
        self,
        profile: str,
        suspect_sec: float | None = None,
        alarm_sec: float | None = None,
    ) -> dict[str, Any]:
        """Switch timing preset ('standard' 3s/8s or 'demo' 1s/3s) or custom thresholds."""
        mode, s_sec, a_sec = resolve_profile_thresholds(
            profile,
            suspect_sec=suspect_sec,
            alarm_sec=alarm_sec,
            current_suspect=self.cfg.suspect_sec,
            current_alarm=self.cfg.alarm_sec,
        )
        self.cfg.profile = mode
        self.cfg.suspect_sec = s_sec
        self.cfg.alarm_sec = a_sec
        return self.get_profile()

    def get_profile(self) -> dict[str, Any]:
        return {
            "profile": self.cfg.profile,
            "suspect_sec": self.cfg.suspect_sec,
            "alarm_sec": self.cfg.alarm_sec,
            "jitter_tolerance_s": self.cfg.jitter_tolerance_s,
        }

    def is_tracking_fall(self) -> bool:
        return self.state in ("suspect", "alarm") or self._lying_start_s is not None

    def _compute_hip_vy(self, now_s: float, hip_y_norm: float) -> float:
        self._hip_history.append((now_s, hip_y_norm))
        while self._hip_history and (now_s - self._hip_history[0][0]) > 1.2:
            self._hip_history.popleft()

        best_t: float | None = None
        best_y: float | None = None
        best_err = 999.0
        for t_prev, y_prev in self._hip_history:
            dt = now_s - t_prev
            if 0.15 <= dt <= 0.70:
                err = abs(dt - self.cfg.hip_vy_window_s)
                if err < best_err:
                    best_err = err
                    best_t = t_prev
                    best_y = y_prev

        if best_t is None or best_y is None:
            return 0.0
        dt = now_s - best_t
        if dt <= 1e-6:
            return 0.0
        return (hip_y_norm - best_y) / dt

    def _check_keypoint_loss_jump(
        self,
        now_s: float,
        wh_ratio: float,
        visible_kps: int,
    ) -> bool:
        self._pose_history.append((now_s, wh_ratio, visible_kps))
        while self._pose_history and (now_s - self._pose_history[0][0]) > 1.5:
            self._pose_history.popleft()

        if visible_kps > self.cfg.kp_loss_thresh or wh_ratio < self.cfg.wh_fall_thresh:
            return False

        for t_prev, prev_wh, prev_kps in self._pose_history:
            if t_prev >= now_s:
                continue
            if prev_kps >= self.cfg.kp_prev_min and (wh_ratio - prev_wh) >= self.cfg.kp_loss_wh_jump:
                return True
        return False

    def _point_in_safe_zone(self, cx_norm: float, cy_norm: float) -> bool:
        for z in self.cfg.safe_zones:
            if len(z) == 4 and z[0] <= cx_norm <= z[2] and z[1] <= cy_norm <= z[3]:
                return True
        return False

    def update(
        self,
        obs: PoseObservation,
        t_ms: int,
        frame_id: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Update fall state machine from one frame's PoseObservation."""
        cfg = self.cfg
        t_ms = max(0, int(t_ms))
        now_s = t_ms / 1000.0

        if obs.bbox is None:
            self._missing_frames += 1
            if self._missing_start_s is None:
                self._missing_start_s = now_s
            missing_elapsed = now_s - self._missing_start_s
            human = 0 if (missing_elapsed >= cfg.missing_normal_sec or self._missing_frames >= cfg.missing_normal_frames) else 1

            if self.state in ("suspect", "alarm"):
                if missing_elapsed >= cfg.missing_alarm_hold_sec:
                    self.state = "normal"
                    self.action = "none"
                    self.reason = "no_human"
                    self._lying_start_s = None
                    self._last_lying_seen_s = None
                    self._recent_impact_s = None
                    self._non_lying_start_s = None
            else:
                if human == 0:
                    self.action = "none"
                    self.reason = "no_human"
                if (
                    self._last_lying_seen_s is not None
                    and (now_s - self._last_lying_seen_s) > cfg.jitter_tolerance_s
                ):
                    self._lying_start_s = None
                    self._last_lying_seen_s = None

            event = make_event(
                device_id=self.device_id,
                t_ms=t_ms,
                frame_id=frame_id,
                state=self.state,
                action=self.action,
                reason=self.reason,
                rng=0,
                vel=0,
                human=human,
            )
            metrics = {
                "human": human,
                "wh_ratio": None,
                "hw_ratio": None,
                "torso_angle_deg": None,
                "hip_vy": 0.0,
                "visible_kps": 0,
                "lying_elapsed_s": 0.0 if self._lying_start_s is None else round(now_s - self._lying_start_s, 2),
                "in_safe_zone": False,
                "axial_drop": False,
                "track_id": obs.track_id,
                "profile": cfg.profile,
                "suspect_sec": cfg.suspect_sec,
                "alarm_sec": cfg.alarm_sec,
            }
            return event, metrics

        self._missing_frames = 0
        self._missing_start_s = None

        x1, y1, x2, y2 = obs.bbox
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        wh_ratio = bw / bh
        hw_ratio = bh / bw
        frame_h = max(1.0, float(obs.frame_h))
        frame_w = max(1.0, float(obs.frame_w))
        bh_norm = bh / frame_h
        cx_norm = ((x1 + x2) * 0.5) / frame_w

        torso_angle_deg = compute_torso_angle_deg(obs.keypoints, cfg.kp_conf_thresh)
        hip_mid = _extract_midpoint(obs.keypoints, 11, 12, cfg.kp_conf_thresh)
        hip_y_px = hip_mid[1] if hip_mid is not None else (y1 + y2) * 0.5
        hip_y_norm = hip_y_px / frame_h
        hip_vy = self._compute_hip_vy(now_s, hip_y_norm)

        visible_kps = 0
        if obs.keypoints is not None and len(obs.keypoints) > 0:
            visible_kps = int(np.sum(obs.keypoints[:, 2] >= cfg.kp_conf_thresh))

        kp_loss_hit = self._check_keypoint_loss_jump(now_s, wh_ratio, visible_kps)

        if hip_vy >= cfg.hip_vy_fall_thresh:
            self._recent_impact_s = now_s
            self._recent_impact_reason = "fast_then_still"
        elif kp_loss_hit:
            self._recent_impact_s = now_s
            self._recent_impact_reason = "posture_change"

        is_standing = (
            wh_ratio <= cfg.wh_stand_thresh
            and (torso_angle_deg is None or torso_angle_deg <= cfg.torso_stand_max_deg)
        )
        if is_standing:
            self._had_standing_baseline = True
            self._stand_bh_norm = (
                bh_norm if self._stand_bh_norm is None else (0.85 * self._stand_bh_norm + 0.15 * bh_norm)
            )
            self._stand_hip_y_norm = (
                hip_y_norm
                if self._stand_hip_y_norm is None
                else (0.85 * self._stand_hip_y_norm + 0.15 * hip_y_norm)
            )

        # Axial (front/back toward camera) fall pose check
        axial_drop = False
        if self._stand_bh_norm is not None and self._stand_hip_y_norm is not None:
            height_ratio = bh_norm / max(1e-3, self._stand_bh_norm)
            hip_drop = hip_y_norm - self._stand_hip_y_norm
            if (
                height_ratio <= cfg.axial_height_drop_ratio
                and hip_drop >= cfg.axial_hip_drop_norm
                and wh_ratio >= cfg.axial_min_wh
                and (torso_angle_deg is None or torso_angle_deg >= 38.0)
            ):
                axial_drop = True

        is_lying = (
            (
                wh_ratio >= cfg.wh_fall_thresh
                and (torso_angle_deg is None or torso_angle_deg >= cfg.torso_lying_min_deg)
            )
            or (
                torso_angle_deg is not None
                and torso_angle_deg >= cfg.torso_high_angle_deg
                and wh_ratio >= cfg.torso_high_angle_wh
            )
            or axial_drop
        )

        in_safe_zone = self._point_in_safe_zone(cx_norm, hip_y_norm)

        if is_lying:
            self._non_lying_start_s = None
            if self._lying_start_s is None:
                self._lying_start_s = now_s
            self._last_lying_seen_s = now_s
            self._stand_start_s = None
            lying_elapsed = now_s - self._lying_start_s

            has_impact = (
                self._recent_impact_s is not None
                and (self._lying_start_s - self._recent_impact_s) <= cfg.impact_memory_s
            )
            if has_impact:
                fall_reason = self._recent_impact_reason
            elif axial_drop:
                fall_reason = "axial_drop"
            elif self._had_standing_baseline:
                fall_reason = "slow_slump"
            else:
                fall_reason = "posture_change"

            if in_safe_zone and not has_impact:
                # Inside sofa/bed ROI without rapid impact -> suppress false fall alarm
                if self.state == "normal":
                    self.action = "lying_safe"
                    self.reason = "safe_zone"
            else:
                # Apply slightly longer confirmation for slow non-impact slumps when we saw prior standing
                is_slow_slump = self._had_standing_baseline and not has_impact and not kp_loss_hit and not axial_drop
                if is_slow_slump:
                    extra_s = 0.5 if cfg.profile == "demo" else cfg.slow_slump_extra_suspect_s
                    extra_a = 1.0 if cfg.profile == "demo" else cfg.slow_slump_extra_alarm_s
                    eff_suspect = cfg.suspect_sec + extra_s
                    eff_alarm = cfg.alarm_sec + extra_a
                else:
                    eff_suspect = cfg.suspect_sec
                    eff_alarm = cfg.alarm_sec

                eligible = has_impact or kp_loss_hit or axial_drop or lying_elapsed >= cfg.slow_slump_confirm_s

                if eligible and (lying_elapsed + 1e-6) >= eff_alarm:
                    self.state = "alarm"
                    self.action = "fall"
                    self.reason = fall_reason
                elif eligible and (lying_elapsed + 1e-6) >= eff_suspect:
                    self.state = "suspect"
                    self.action = "fall"
                    self.reason = fall_reason
                elif self.state == "normal":
                    self.action = "lying" if lying_elapsed >= 0.3 else "move"
                    self.reason = fall_reason if has_impact else "posture_change"
        else:
            lying_elapsed = 0.0
            if is_standing:
                self._non_lying_start_s = None
                if self._stand_start_s is None:
                    self._stand_start_s = now_s
                if (now_s - self._stand_start_s) >= cfg.recover_sec:
                    was_alert = self.state in ("suspect", "alarm")
                    self._lying_start_s = None
                    self._last_lying_seen_s = None
                    self._recent_impact_s = None
                    self.state = "normal"
                    self.action = "stand"
                    self.reason = "recovered" if was_alert else "idle"
                elif self.state == "normal":
                    self.action = "stand"
                    self.reason = "idle"
            else:
                self._stand_start_s = None
                if self._non_lying_start_s is None:
                    self._non_lying_start_s = now_s
                non_lying_dur = now_s - self._non_lying_start_s

                if self.state in ("suspect", "alarm") and non_lying_dur >= cfg.intermediate_recover_sec:
                    self._lying_start_s = None
                    self._last_lying_seen_s = None
                    self._recent_impact_s = None
                    self.state = "normal"
                    self.action = "sit"
                    self.reason = "recovered_seated"
                elif (
                    self._lying_start_s is not None
                    and self._last_lying_seen_s is not None
                    and (now_s - self._last_lying_seen_s) <= cfg.jitter_tolerance_s
                ):
                    lying_elapsed = now_s - self._lying_start_s
                else:
                    self._lying_start_s = None
                    self._last_lying_seen_s = None
                    if self.state == "normal":
                        self.action = "move"
                        self.reason = "idle"

        event = make_event(
            device_id=self.device_id,
            t_ms=t_ms,
            frame_id=frame_id,
            state=self.state,
            action=self.action,
            reason=self.reason,
            rng=0,
            vel=0,
            human=1,
        )
        metrics = {
            "human": 1,
            "wh_ratio": round(wh_ratio, 3),
            "hw_ratio": round(hw_ratio, 3),
            "torso_angle_deg": None if torso_angle_deg is None else round(torso_angle_deg, 1),
            "hip_vy": round(hip_vy, 3),
            "visible_kps": visible_kps,
            "lying_elapsed_s": round(lying_elapsed, 2),
            "in_safe_zone": in_safe_zone,
            "axial_drop": axial_drop,
            "track_id": obs.track_id,
            "profile": cfg.profile,
            "suspect_sec": cfg.suspect_sec,
            "alarm_sec": cfg.alarm_sec,
        }
        return event, metrics


class MultiPersonFallManager:
    """Maintains independent CameraFallDetector instances per ByteTrack track_id."""

    _RISK_RANK = {"normal": 0, "suspect": 1, "alarm": 2}

    def __init__(
        self,
        config: CameraFallConfig | None = None,
        device_id: str = "cam-1",
        stale_track_sec: float = 6.0,
    ) -> None:
        self.cfg = config or CameraFallConfig()
        self.device_id = device_id
        self.stale_track_sec = stale_track_sec
        self.primary_detector = CameraFallDetector(config=self.cfg, device_id=device_id)
        self._tracks: dict[int, CameraFallDetector] = {}
        self._track_last_seen_s: dict[int, float] = {}
        self._active_track_id: int | None = None

    def reset(self) -> None:
        self.primary_detector.reset()
        self._tracks.clear()
        self._track_last_seen_s.clear()
        self._active_track_id = None

    def set_profile(
        self,
        profile: str,
        suspect_sec: float | None = None,
        alarm_sec: float | None = None,
    ) -> dict[str, Any]:
        res = self.primary_detector.set_profile(profile, suspect_sec=suspect_sec, alarm_sec=alarm_sec)
        for det in self._tracks.values():
            det.set_profile(profile, suspect_sec=suspect_sec, alarm_sec=alarm_sec)
        return res

    def get_profile(self) -> dict[str, Any]:
        return self.primary_detector.get_profile()

    def is_tracking_fall(self) -> bool:
        if self.primary_detector.is_tracking_fall():
            return True
        return any(det.is_tracking_fall() for det in self._tracks.values())

    def _prune_stale(self, now_s: float) -> None:
        stale = [
            tid
            for tid, seen_s in self._track_last_seen_s.items()
            if (now_s - seen_s) > self.stale_track_sec
        ]
        for tid in stale:
            self._tracks.pop(tid, None)
            self._track_last_seen_s.pop(tid, None)
            if self._active_track_id == tid:
                self._active_track_id = None

    def update_observations(
        self,
        observations: list[PoseObservation],
        t_ms: int,
        frame_id: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any], list[tuple[PoseObservation, dict[str, Any], dict[str, Any]]]]:
        """Advance state machines for all tracked persons and return highest-risk cam-1 summary."""
        now_s = max(0, int(t_ms)) / 1000.0
        self._prune_stale(now_s)

        if not observations or all(o.bbox is None for o in observations):
            empty_obs = PoseObservation(
                bbox=None,
                frame_w=observations[0].frame_w if observations else 640,
                frame_h=observations[0].frame_h if observations else 480,
            )
            if self._active_track_id is not None and self._active_track_id in self._tracks:
                det = self._tracks[self._active_track_id]
            else:
                det = self.primary_detector
            ev, m = det.update(empty_obs, t_ms=t_ms, frame_id=frame_id)
            m["person_count"] = 0
            return ev, m, []

        per_person: list[tuple[PoseObservation, dict[str, Any], dict[str, Any]]] = []
        for obs in observations:
            if obs.bbox is None:
                continue
            if obs.track_id is None:
                det = self.primary_detector
            else:
                tid = int(obs.track_id)
                if tid not in self._tracks:
                    self._tracks[tid] = CameraFallDetector(config=self.cfg, device_id=self.device_id)
                det = self._tracks[tid]
                self._track_last_seen_s[tid] = now_s
            ev, m = det.update(obs, t_ms=t_ms, frame_id=frame_id)
            per_person.append((obs, ev, m))

        if not per_person:
            return self.update_observations([], t_ms=t_ms, frame_id=frame_id)

        def _priority_key(item: tuple[PoseObservation, dict[str, Any], dict[str, Any]]) -> tuple[int, float, float]:
            obs, ev, m = item
            x1, y1, x2, y2 = obs.bbox or (0.0, 0.0, 0.0, 0.0)
            area = max(0.0, (x2 - x1) * (y2 - y1))
            return (
                self._RISK_RANK.get(ev["state"], 0),
                float(m.get("lying_elapsed_s") or 0.0),
                area,
            )

        best_obs, best_ev, best_m = max(per_person, key=_priority_key)
        if best_obs.track_id is not None:
            self._active_track_id = int(best_obs.track_id)
        best_m["person_count"] = len(per_person)
        return best_ev, best_m, per_person


class LatestFrameGrabber:
    """Low-latency camera reader keeping only the freshest frame for live streams."""

    def __init__(
        self,
        source: str | int = DEFAULT_USB_CAMERA_INDEX,
        clock: MonotonicClock | None = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.kind, self.value = parse_camera_source(source)
        self.clock = clock or MonotonicClock()
        self.width = width
        self.height = height
        self.fps = fps
        self.is_live = self.kind != "file"

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_t_ms = 0
        self._frame_seq = 0
        self._file_fps = 30.0
        self._connected = False

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    def _open_capture(self) -> cv2.VideoCapture:
        if self.kind == "rtsp":
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
            cap = cv2.VideoCapture(str(self.value), cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        if self.kind == "http":
            cap = cv2.VideoCapture(str(self.value))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        if self.kind == "usb":
            backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            cap = cv2.VideoCapture(int(self.value), backend)
            if not cap.isOpened() and backend != cv2.CAP_ANY:
                cap.release()
                cap = cv2.VideoCapture(int(self.value))
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        cap = cv2.VideoCapture(str(self.value))
        fps_val = cap.get(cv2.CAP_PROP_FPS)
        self._file_fps = fps_val if fps_val and fps_val > 1.0 else 30.0
        return cap

    def start(self) -> None:
        if not self.is_live:
            self._cap = self._open_capture()
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video file: {self.value}")
            self._connected = True
            return

        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._cap = self._open_capture()
        if self._cap.isOpened():
            self._connected = True
        else:
            print(f"[CAM] Source {self.value} not ready yet; background auto-reconnect enabled.")
            self._cap.release()
            self._cap = None
            self._connected = False
        self._thread = threading.Thread(target=self._reader_loop, name="frame-grabber", daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                with self._lock:
                    self._connected = False
                self._stop_event.wait(0.8)
                if self._stop_event.is_set():
                    break
                try:
                    cap = self._open_capture()
                    if cap.isOpened():
                        self._cap = cap
                        with self._lock:
                            self._connected = True
                        print(f"[CAM] Reconnected camera source: {self.value}")
                    else:
                        cap.release()
                        continue
                except Exception:
                    continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                self._cap.release()
                self._cap = None
                with self._lock:
                    self._connected = False
                self._stop_event.wait(0.3)
                continue

            now_ms = self.clock.now_ms()
            with self._lock:
                self._frame_seq += 1
                self._latest_frame = frame
                self._latest_t_ms = now_ms
                self._connected = True

    def get_latest(self, last_seq: int = -1) -> tuple[np.ndarray | None, int, int]:
        """Return (frame_copy, t_ms, frame_id) if newer than last_seq, or next sequential file frame."""
        if not self.is_live:
            if self._cap is None:
                return (None, 0, self._frame_seq)
            ret, frame = self._cap.read()
            if not ret or frame is None:
                return (None, 0, self._frame_seq)
            self._frame_seq += 1
            t_ms = int(round((self._frame_seq - 1) * (1000.0 / self._file_fps)))
            return (frame, t_ms, self._frame_seq)

        with self._lock:
            if self._latest_frame is None or self._frame_seq == last_seq:
                return (None, self._latest_t_ms, self._frame_seq)
            return (self._latest_frame.copy(), self._latest_t_ms, self._frame_seq)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._connected = False


class YoloPoseRunner:
    """Wrapper over Ultralytics YOLOv8n-pose supporting ByteTrack multi-person tracking & FP16."""

    def __init__(
        self,
        weights: str = "models/yolov8n-pose.pt",
        device: str | None = None,
        conf: float = 0.35,
        imgsz: int = 640,
        min_box_area_ratio: float = 0.015,
        use_half: bool = True,
        use_tracker: bool = True,
    ) -> None:
        import torch
        from ultralytics import YOLO

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.min_box_area_ratio = float(min_box_area_ratio)
        self.use_half = bool(use_half and "cuda" in str(device).lower())
        self.use_tracker = bool(use_tracker)
        self.model = YOLO(weights)
        self.model.to(self.device)
        self._last_center: tuple[float, float] | None = None
        self._predict_kwargs: dict[str, Any] = {}

        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        if self.use_half:
            try:
                self.model.predict(
                    dummy,
                    device=self.device,
                    conf=self.conf,
                    imgsz=self.imgsz,
                    quantize="fp16",
                    verbose=False,
                )
                self._predict_kwargs["quantize"] = "fp16"
            except Exception:
                self.use_half = False
                self.model.predict(
                    dummy, device=self.device, conf=self.conf, imgsz=self.imgsz, verbose=False
                )
        else:
            self.model.predict(dummy, device=self.device, conf=self.conf, imgsz=self.imgsz, verbose=False)

        if self.use_tracker:
            self._run_model(dummy)
            self.reset_tracker()

    def reset_tracker(self) -> None:
        """Clear ByteTrack & primary center history (e.g. between offline clips or on reset)."""
        self._last_center = None
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            try:
                for trk in predictor.trackers:
                    if hasattr(trk, "reset"):
                        trk.reset()
            except Exception:
                pass

    def _run_model(self, frame: np.ndarray):
        if self.use_tracker:
            try:
                return self.model.track(
                    frame,
                    device=self.device,
                    conf=self.conf,
                    imgsz=self.imgsz,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                    **self._predict_kwargs,
                )
            except Exception as exc:
                print(f"[CAM] ByteTrack unavailable ({exc}), falling back to single-target predict.")
                self.use_tracker = False
        return self.model.predict(
            frame,
            device=self.device,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
            **self._predict_kwargs,
        )

    def infer_all(self, frame: np.ndarray) -> tuple[list[PoseObservation], float]:
        """Run YOLOv8n-pose (+ ByteTrack if enabled) and return all filtered PoseObservations."""
        t0 = time.perf_counter()
        results = self._run_model(frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        h, w = frame.shape[:2]

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return ([], infer_ms)

        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
        track_ids = (
            results[0].boxes.id.int().cpu().tolist()
            if results[0].boxes.id is not None
            else None
        )
        kps_data = (
            results[0].keypoints.data.cpu().numpy()
            if results[0].keypoints is not None and results[0].keypoints.data is not None
            else None
        )

        frame_area = max(1.0, float(w * h))
        observations: list[PoseObservation] = []
        for i, box in enumerate(boxes_xyxy):
            bx1, by1, bx2, by2 = [float(v) for v in box[:4]]
            bw = max(1.0, bx2 - bx1)
            bh = max(1.0, by2 - by1)
            if (bw * bh) / frame_area < self.min_box_area_ratio:
                continue
            tid = int(track_ids[i]) if (track_ids is not None and i < len(track_ids)) else None
            sel_kps = kps_data[i] if (kps_data is not None and i < len(kps_data)) else None
            observations.append(
                PoseObservation(
                    bbox=(bx1, by1, bx2, by2),
                    frame_w=w,
                    frame_h=h,
                    keypoints=sel_kps,
                    track_id=tid,
                )
            )
        return (observations, infer_ms)

    def infer(self, frame: np.ndarray, *, lock_target: bool = False) -> tuple[PoseObservation, float]:
        """Run inference and return the primary selected PoseObservation."""
        h, w = frame.shape[:2]
        observations, infer_ms = self.infer_all(frame)
        if not observations:
            return PoseObservation(bbox=None, frame_w=w, frame_h=h, keypoints=None), infer_ms

        best = observations[0]
        if len(observations) > 1:
            best_score = -1e9
            dist_weight = 1.15 if lock_target else 0.35
            frame_area = max(1.0, float(w * h))
            for obs in observations:
                assert obs.bbox is not None
                bx1, by1, bx2, by2 = obs.bbox
                bw = max(1.0, bx2 - bx1)
                bh = max(1.0, by2 - by1)
                area_norm = (bw * bh) / frame_area
                wh = bw / bh
                cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                wh_bonus = 0.25 if wh >= 1.15 else 0.0
                dist_penalty = 0.0
                if self._last_center is not None:
                    dist_penalty = math.hypot(cx - self._last_center[0], cy - self._last_center[1]) / max(w, h)
                score = area_norm + wh_bonus - dist_weight * dist_penalty
                if score > best_score:
                    best_score = score
                    best = obs

        assert best.bbox is not None
        self._last_center = ((best.bbox[0] + best.bbox[2]) * 0.5, (best.bbox[1] + best.bbox[3]) * 0.5)
        return best, infer_ms


def annotate_frame(
    frame: np.ndarray,
    obs: PoseObservation,
    event: dict[str, Any],
    metrics: dict[str, Any],
    fps: float,
    infer_ms: float,
    *,
    people: list[tuple[PoseObservation, dict[str, Any], dict[str, Any]]] | None = None,
    safe_zones: list[list[float]] | None = None,
    privacy_mode: bool = False,
) -> np.ndarray:
    """Draw pose skeleton(s), safe zones, bounding box, and telemetry HUD onto frame."""
    h, w = frame.shape[:2]
    if privacy_mode:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (18, 12, 8)  # Deep navy BGR background for privacy-preserving skeleton mode
        for gx in range(80, w, 80):
            cv2.line(canvas, (gx, 0), (gx, h), (32, 24, 18), 1)
        for gy in range(80, h, 80):
            cv2.line(canvas, (0, gy), (w, gy), (32, 24, 18), 1)
    else:
        canvas = frame.copy()

    if safe_zones:
        for idx, z in enumerate(safe_zones):
            if len(z) != 4:
                continue
            zx1, zy1, zx2, zy2 = int(z[0] * w), int(z[1] * h), int(z[2] * w), int(z[3] * h)
            cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), (210, 180, 40), 2)
            cv2.putText(
                canvas,
                f"SAFE ZONE #{idx + 1}",
                (zx1 + 6, max(20, zy1 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (230, 210, 80),
                1,
                cv2.LINE_AA,
            )

    color_map = {
        "normal": (46, 204, 113),
        "suspect": (0, 180, 255),
        "alarm": (48, 48, 255),
    }

    draw_list = people if people else [(obs, event, metrics)]
    for p_obs, p_ev, p_m in draw_list:
        p_state = p_ev["state"]
        p_lie = float(p_m.get("lying_elapsed_s", 0.0) or 0.0)
        if p_state == "normal" and p_lie > 0.2:
            p_color = (245, 190, 56)
        else:
            p_color = color_map.get(p_state, (200, 200, 200))

        if p_obs.bbox is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in p_obs.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), p_color, 2)
            if p_obs.track_id is not None:
                tag = f"ID:{p_obs.track_id} {p_state.upper()}"
                if p_m.get("in_safe_zone"):
                    tag += " [SAFE]"
                cv2.putText(
                    canvas,
                    tag,
                    (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    p_color,
                    2,
                    cv2.LINE_AA,
                )

        if p_obs.keypoints is not None:
            kps = p_obs.keypoints
            for a, b in COCO_SKELETON:
                if a < len(kps) and b < len(kps):
                    xa, ya, ca = kps[a]
                    xb, yb, cb = kps[b]
                    if ca >= 0.3 and cb >= 0.3:
                        cv2.line(
                            canvas,
                            (int(round(xa)), int(round(ya))),
                            (int(round(xb)), int(round(yb))),
                            (255, 210, 60),
                            2,
                        )
            for kp in kps:
                kx, ky, kc = kp
                if kc >= 0.3:
                    cv2.circle(canvas, (int(round(kx)), int(round(ky))), 4, p_color, -1)

    state = event["state"]
    lying_elapsed = float(metrics.get("lying_elapsed_s", 0.0) or 0.0)
    suspect_sec = float(metrics.get("suspect_sec", 3.0) or 3.0)
    if state == "normal" and lying_elapsed > 0.2:
        color = (245, 190, 56)
        display_state = f"LYING {lying_elapsed:.1f}/{suspect_sec:.0f}s"
    else:
        color = color_map.get(state, (200, 200, 200))
        display_state = state.upper()

    cv2.rectangle(canvas, (8, 8), (610, 96), (14, 18, 26), -1)
    cv2.rectangle(canvas, (8, 8), (610, 96), color, 2)
    priv_tag = " | PRIVACY" if privacy_mode else ""
    line1 = f"CAM-1 | {display_state} ({event['reason']}) | FPS: {fps:.1f} | {infer_ms:.1f}ms{priv_tag}"
    line2 = (
        f"w/h: {metrics.get('wh_ratio') or '-'} | "
        f"angle: {metrics.get('torso_angle_deg') if metrics.get('torso_angle_deg') is not None else '-'} deg | "
        f"hip_vy: {metrics.get('hip_vy', 0.0):+.2f} | "
        f"kps: {metrics.get('visible_kps', 0)}/17 | "
        f"lie: {metrics.get('lying_elapsed_s', 0.0):.1f}s"
    )
    cv2.putText(canvas, line1, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, line2, (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 236, 245), 1, cv2.LINE_AA)
    return canvas


class CameraSource:
    """Runs frame grabber + YOLOv8n-pose + MultiPersonFallManager in a worker thread."""

    def __init__(
        self,
        source: str | int = DEFAULT_USB_CAMERA_INDEX,
        weights: str = "models/yolov8n-pose.pt",
        device: str | None = None,
        conf: float = 0.35,
        imgsz: int = 640,
        use_half: bool = True,
        use_tracker: bool = True,
        clock: MonotonicClock | None = None,
        config: CameraFallConfig | None = None,
        on_event: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        recorder: Any | None = None,
        show_cv: bool = False,
        heartbeat_s: float = 0.5,
    ) -> None:
        self.clock = clock or MonotonicClock()
        cfg = config or CameraFallConfig()
        self.grabber = LatestFrameGrabber(source=source, clock=self.clock)
        self.pose = YoloPoseRunner(
            weights=weights,
            device=device,
            conf=conf,
            imgsz=imgsz,
            min_box_area_ratio=cfg.min_box_area_ratio,
            use_half=use_half,
            use_tracker=use_tracker,
        )
        self.manager = MultiPersonFallManager(config=cfg, device_id="cam-1")
        self.detector = self.manager.primary_detector
        self.on_event = on_event
        self.recorder = recorder
        self.show_cv = show_cv
        self.heartbeat_s = heartbeat_s

        self._lock = threading.Lock()
        self._detector_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_event: dict[str, Any] | None = None
        self._latest_metrics: dict[str, Any] = {}
        self._last_viewer_mono: float = 0.0
        self._last_encode_mono: float = -1e9
        self._telemetry_series: collections.deque[dict[str, Any]] = collections.deque(maxlen=120)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.grabber.start()
        self._thread = threading.Thread(target=self._run_loop, name="camera-pose", daemon=True)
        self._thread.start()

    def notify_viewer_active(self) -> None:
        with self._lock:
            self._last_viewer_mono = time.monotonic()

    def _should_encode_jpeg(self, state_changed: bool, state: str, now_mono: float) -> bool:
        with self._lock:
            viewer_recent = (now_mono - self._last_viewer_mono) <= 3.0
            since_encode = now_mono - self._last_encode_mono
            has_any_jpeg = self._latest_jpeg is not None
        if not has_any_jpeg or viewer_recent or state_changed or state in ("suspect", "alarm"):
            return True
        return since_encode >= 0.5

    def _encode_jpeg_scaled(self, annotated: np.ndarray) -> bytes | None:
        max_w = int(self.manager.cfg.mjpeg_max_width or 0)
        img = annotated
        if max_w > 0 and img.shape[1] > max_w:
            scale = max_w / float(img.shape[1])
            new_h = max(1, int(round(img.shape[0] * scale)))
            img = cv2.resize(img, (max_w, new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else None

    def _run_loop(self) -> None:
        last_processed_id = -1
        last_emit_s = -1.0
        last_state: str | None = None
        fps_ema = 0.0
        prev_tick = time.perf_counter()

        while not self._stop_event.is_set():
            try:
                frame, t_ms, frame_id = self.grabber.get_latest(last_seq=last_processed_id)
                if frame is None or frame_id == last_processed_id:
                    if not self.grabber.is_live and last_processed_id > 0:
                        break
                    self._stop_event.wait(0.005)
                    continue
                last_processed_id = frame_id

                if self.recorder is not None and self.recorder.is_recording():
                    self.recorder.write_frame(frame)

                observations, infer_ms = self.pose.infer_all(frame)
                with self._detector_lock:
                    event, metrics, people = self.manager.update_observations(
                        observations, t_ms=t_ms, frame_id=frame_id
                    )
                    privacy_mode = bool(self.manager.cfg.privacy_mode)
                    safe_zones = list(self.manager.cfg.safe_zones)

                now_perf = time.perf_counter()
                dt = max(1e-4, now_perf - prev_tick)
                prev_tick = now_perf
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                full_metrics = {
                    **metrics,
                    "fps": round(fps_ema, 1),
                    "infer_ms": round(infer_ms, 1),
                    "device": str(self.pose.device),
                    "camera_connected": self.grabber.connected,
                    "privacy_mode": privacy_mode,
                    "safe_zones": safe_zones,
                    "tracker_enabled": self.pose.use_tracker,
                }

                state_changed = event["state"] != last_state
                now_mono = time.monotonic()
                need_jpeg = self._should_encode_jpeg(state_changed, event["state"], now_mono)
                annotated = None
                jpeg_bytes = None
                if need_jpeg or self.show_cv:
                    primary_obs = (
                        people[0][0]
                        if people
                        else PoseObservation(bbox=None, frame_w=frame.shape[1], frame_h=frame.shape[0])
                    )
                    if people:
                        # Prefer the observation matching the selected track_id if any
                        sel_tid = metrics.get("track_id")
                        for p_obs, _pev, _pm in people:
                            if p_obs.track_id == sel_tid:
                                primary_obs = p_obs
                                break
                    annotated = annotate_frame(
                        frame,
                        primary_obs,
                        event,
                        full_metrics,
                        fps_ema,
                        infer_ms,
                        people=people,
                        safe_zones=safe_zones,
                        privacy_mode=privacy_mode,
                    )
                    if need_jpeg:
                        jpeg_bytes = self._encode_jpeg_scaled(annotated)

                with self._lock:
                    if jpeg_bytes is not None:
                        self._latest_jpeg = jpeg_bytes
                        self._last_encode_mono = now_mono
                    self._latest_event = event
                    self._latest_metrics = full_metrics
                    self._telemetry_series.append(
                        {
                            "t_ms": event["t_ms"],
                            "wh_ratio": metrics.get("wh_ratio"),
                            "torso_angle_deg": metrics.get("torso_angle_deg"),
                            "hip_vy": metrics.get("hip_vy"),
                            "lying_elapsed_s": metrics.get("lying_elapsed_s"),
                            "state": event["state"],
                        }
                    )

                now_s = t_ms / 1000.0
                if state_changed or (now_s - last_emit_s) >= self.heartbeat_s:
                    last_state = event["state"]
                    last_emit_s = now_s
                    if self.on_event is not None:
                        self.on_event(event, full_metrics)

                if self.show_cv and annotated is not None:
                    cv2.imshow("Fall Detection v2 - cam-1", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._stop_event.set()
                        break
            except Exception as exc:
                print(f"[CAM] loop error: {exc}")
                self._stop_event.wait(0.1)

        if self.show_cv:
            cv2.destroyAllWindows()

    def get_latest_jpeg(self) -> bytes | None:
        self.notify_viewer_active()
        with self._lock:
            return self._latest_jpeg

    def get_latest_state(self) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        with self._lock:
            ev = dict(self._latest_event) if self._latest_event else None
            return ev, dict(self._latest_metrics)

    def get_telemetry_series(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._telemetry_series)[-limit:]

    def reset(self) -> None:
        with self._detector_lock:
            self.manager.reset()
        self.pose.reset_tracker()

    def set_profile(
        self,
        profile: str,
        suspect_sec: float | None = None,
        alarm_sec: float | None = None,
    ) -> dict[str, Any]:
        with self._detector_lock:
            return self.manager.set_profile(profile, suspect_sec=suspect_sec, alarm_sec=alarm_sec)

    def get_profile(self) -> dict[str, Any]:
        with self._detector_lock:
            return self.manager.get_profile()

    def set_privacy_mode(self, enabled: bool) -> bool:
        with self._detector_lock:
            self.manager.cfg.privacy_mode = bool(enabled)
            return self.manager.cfg.privacy_mode

    def get_privacy_mode(self) -> bool:
        with self._detector_lock:
            return bool(self.manager.cfg.privacy_mode)

    def set_safe_zones(self, zones: Any) -> list[list[float]]:
        normalized = normalize_safe_zones(zones)
        with self._detector_lock:
            self.manager.cfg.safe_zones = normalized
            return list(self.manager.cfg.safe_zones)

    def get_safe_zones(self) -> list[list[float]]:
        with self._detector_lock:
            return list(self.manager.cfg.safe_zones)

    def update_thresholds(self, params: dict[str, Any]) -> dict[str, Any]:
        """Hot-update numeric camera detector thresholds."""
        float_fields = (
            "wh_fall_thresh",
            "wh_stand_thresh",
            "torso_lying_min_deg",
            "torso_high_angle_deg",
            "torso_high_angle_wh",
            "torso_stand_max_deg",
            "hip_vy_fall_thresh",
            "jitter_tolerance_s",
            "recover_sec",
            "intermediate_recover_sec",
        )
        with self._detector_lock:
            for key in float_fields:
                if key in params and params[key] is not None:
                    setattr(self.manager.cfg, key, float(params[key]))
            if "privacy_mode" in params and params["privacy_mode"] is not None:
                self.manager.cfg.privacy_mode = bool(params["privacy_mode"])
            if "safe_zones" in params:
                self.manager.cfg.safe_zones = normalize_safe_zones(params["safe_zones"])
            return self.get_config_snapshot()

    def get_config_snapshot(self) -> dict[str, Any]:
        with self._detector_lock:
            c = self.manager.cfg
            return {
                "profile": c.profile,
                "suspect_sec": c.suspect_sec,
                "alarm_sec": c.alarm_sec,
                "wh_fall_thresh": c.wh_fall_thresh,
                "wh_stand_thresh": c.wh_stand_thresh,
                "torso_lying_min_deg": c.torso_lying_min_deg,
                "hip_vy_fall_thresh": c.hip_vy_fall_thresh,
                "jitter_tolerance_s": c.jitter_tolerance_s,
                "recover_sec": c.recover_sec,
                "privacy_mode": c.privacy_mode,
                "safe_zones": list(c.safe_zones),
            }

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.grabber.stop()


def _main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8n-pose camera source for Fall Detection v2")
    parser.add_argument("--list-cameras", action="store_true", help="List available camera indices")
    parser.add_argument("--source", default=str(DEFAULT_USB_CAMERA_INDEX), help="USB index, rtsp://, http://, or video path")
    parser.add_argument("--weights", default="models/yolov8n-pose.pt")
    parser.add_argument("--device", default=None, help="cuda:0 or cpu")
    parser.add_argument("--show-cv", action="store_true", help="Show local OpenCV preview window")
    parser.add_argument("--duration", type=float, default=0.0, help="Stop after N seconds (0=forever)")
    args = parser.parse_args()

    if args.list_cameras:
        for cam in list_cameras():
            print(cam)
        return

    src = CameraSource(
        source=args.source,
        weights=args.weights,
        device=args.device,
        show_cv=args.show_cv,
        on_event=lambda ev, m: print(f"[CAM] {ev} | fps={m.get('fps')} infer={m.get('infer_ms')}ms"),
    )
    src.start()
    t0 = time.monotonic()
    try:
        while True:
            time.sleep(0.2)
            if args.duration > 0 and (time.monotonic() - t0) >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()


if __name__ == "__main__":
    _main()
