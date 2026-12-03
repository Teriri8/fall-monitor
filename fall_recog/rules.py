"""Radar fall detection rule state machine (v2.2 with SNR guard, timeout & profile sync)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .board_log import RadarSample
from .protocol import make_event, resolve_profile_thresholds


@dataclass(slots=True)
class RadarFallConfig:
    """Thresholds for WS63 radar fall detection."""

    vel_fall: float = 0.80
    impact_rng: float = 0.35
    vel_still: float = 0.18
    suspect_sec: float = 3.0
    alarm_sec: float = 8.0
    rebound_rng: float = 0.40
    rebound_confirm_frames: int = 2
    rebound_fast_vel: float = 0.50
    impact_expire_sec: float = 2.5
    min_snr: float = 5.0
    motion_cancel_sec: float = 1.0
    human_loss_reset_sec: float = 3.0
    baseline_alpha: float = 0.15
    baseline_tau_s: float = 4.0
    profile: str = "standard"


class FallDetector:
    """Rule-based fall state machine consuming RadarSample frames."""

    def __init__(
        self,
        config: RadarFallConfig | None = None,
        device_id: str = "ws63-1",
    ) -> None:
        self.cfg = config or RadarFallConfig()
        self.device_id = device_id
        self.reset()

    def reset(self) -> None:
        """Reset detector internal state back to normal."""
        self.state = "normal"
        self.action = "none"
        self.reason = "idle"
        self._baseline_rng: float | None = None
        self._prev_rng: float | None = None
        self._last_t_ms: int | None = None
        self._impact_detected = False
        self._impact_rng_val = 0.0
        self._impact_t_ms: int | None = None
        self._still_start_ms: int | None = None
        self._motion_start_ms: int | None = None
        self._human_lost_start_ms: int | None = None
        self._rebound_hits = 0
        self._snr_filtered_count = 0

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
        }

    def _clear_fall_tracking(self, *, reason: str, action: str = "none") -> None:
        self.state = "normal"
        self.action = action
        self.reason = reason
        self._impact_detected = False
        self._impact_t_ms = None
        self._still_start_ms = None
        self._motion_start_ms = None
        self._rebound_hits = 0

    def _effective_baseline_alpha(self, t_ms: int) -> float:
        """Compute time-normalized EMA alpha so baseline adapts consistently across frame rates."""
        cfg = self.cfg
        if self._last_t_ms is None or cfg.baseline_tau_s <= 0.0:
            return cfg.baseline_alpha
        dt_s = max(0.05, min(2.0, (t_ms - self._last_t_ms) / 1000.0))
        return 1.0 - math.exp(-dt_s / cfg.baseline_tau_s)

    def update(self, sample: RadarSample, t_ms: int) -> dict[str, Any]:
        """Advance radar fall state machine by one sample and emit a 9-key event."""
        cfg = self.cfg
        t_ms = max(0, int(t_ms))

        if sample.human == 0:
            if self._human_lost_start_ms is None:
                self._human_lost_start_ms = t_ms
            lost_sec = (t_ms - self._human_lost_start_ms) / 1000.0
            if lost_sec >= cfg.human_loss_reset_sec:
                self._clear_fall_tracking(reason="no_human", action="none")
                self._baseline_rng = None
                self._prev_rng = None
            self._last_t_ms = t_ms
            return make_event(
                device_id=self.device_id,
                t_ms=t_ms,
                frame_id=sample.frame_id,
                state=self.state,
                action=self.action,
                reason=self.reason,
                rng=sample.rng,
                vel=sample.vel,
                human=0,
            )

        self._human_lost_start_ms = None

        # Low-SNR quality guard: ignore corrupted multipath/WiFi-interference frames
        # (only activates when SNR is actually reported > 0 so SNR-less payloads keep working)
        low_snr = cfg.min_snr > 0.0 and 0.0 < sample.snr < cfg.min_snr
        if low_snr:
            self._snr_filtered_count += 1
            self._rebound_hits = 0
            # Still allow an already-entered stillness timer to progress smoothly if low-SNR glitches occur
            if self._impact_detected and self._still_start_ms is not None:
                still_sec = (t_ms - self._still_start_ms) / 1000.0
                if still_sec >= cfg.alarm_sec:
                    self.state = "alarm"
                    self.action = "fall"
                    self.reason = "fast_then_still"
                elif still_sec >= cfg.suspect_sec:
                    self.state = "suspect"
                    self.action = "fall"
                    self.reason = "fast_then_still"
            self._last_t_ms = t_ms
            return make_event(
                device_id=self.device_id,
                t_ms=t_ms,
                frame_id=sample.frame_id,
                state=self.state,
                action=self.action,
                reason="low_snr_ignored" if self.state == "normal" else self.reason,
                rng=sample.rng,
                vel=sample.vel,
                human=1,
            )

        if self._baseline_rng is None:
            self._baseline_rng = sample.rng
        if self._prev_rng is None:
            self._prev_rng = sample.rng

        delta_base = abs(sample.rng - self._baseline_rng)
        delta_step = abs(sample.rng - self._prev_rng)
        impact_hit = abs(sample.vel) >= cfg.vel_fall and max(delta_base, delta_step) >= cfg.impact_rng

        if impact_hit and self.state == "normal":
            self._impact_detected = True
            self._impact_rng_val = sample.rng
            self._impact_t_ms = t_ms
            self._still_start_ms = None
            self._motion_start_ms = None
            self._rebound_hits = 0
            self.action = "fall_impact"
            self.reason = "impact_detected"

        if self._impact_detected:
            # Expire stale impact if person never settled into stillness within impact_expire_sec
            if (
                self._still_start_ms is None
                and self._impact_t_ms is not None
                and ((t_ms - self._impact_t_ms) / 1000.0) > cfg.impact_expire_sec
                and abs(sample.vel) > cfg.vel_still
            ):
                self._clear_fall_tracking(reason="impact_expired", action="walk")
            elif abs(sample.vel) <= cfg.vel_still:
                self._motion_start_ms = None
                self._rebound_hits = 0
                if self._still_start_ms is None:
                    self._still_start_ms = t_ms
                still_sec = (t_ms - self._still_start_ms) / 1000.0
                if (still_sec + 1e-6) >= cfg.alarm_sec:
                    self.state = "alarm"
                    self.action = "fall"
                    self.reason = "fast_then_still"
                elif (still_sec + 1e-6) >= cfg.suspect_sec:
                    self.state = "suspect"
                    self.action = "fall"
                    self.reason = "fast_then_still"
            else:
                rebound_dist_hit = (
                    self._still_start_ms is not None
                    and abs(sample.rng - self._impact_rng_val) >= cfg.rebound_rng
                )
                if rebound_dist_hit:
                    self._rebound_hits += 1
                    strong_stand_up = abs(sample.vel) >= cfg.rebound_fast_vel
                    if strong_stand_up or self._rebound_hits >= max(1, cfg.rebound_confirm_frames):
                        self._clear_fall_tracking(reason="rebound", action="stand")
                    else:
                        if self._motion_start_ms is None:
                            self._motion_start_ms = t_ms
                else:
                    self._rebound_hits = 0
                    if self._motion_start_ms is None:
                        self._motion_start_ms = t_ms
                    motion_sec = (t_ms - self._motion_start_ms) / 1000.0
                    if motion_sec >= cfg.motion_cancel_sec:
                        self._clear_fall_tracking(reason="moving", action="walk")
        else:
            if abs(sample.vel) <= cfg.vel_still:
                self.action = "still"
                self.reason = "idle"
            else:
                self.action = "move"
                self.reason = "moving"
            alpha = self._effective_baseline_alpha(t_ms)
            self._baseline_rng = (1.0 - alpha) * self._baseline_rng + alpha * sample.rng

        self._prev_rng = sample.rng
        self._last_t_ms = t_ms

        return make_event(
            device_id=self.device_id,
            t_ms=t_ms,
            frame_id=sample.frame_id,
            state=self.state,
            action=self.action,
            reason=self.reason,
            rng=sample.rng,
            vel=sample.vel,
            human=1,
        )
