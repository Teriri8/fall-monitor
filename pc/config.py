"""External JSON configuration loader/saver for Fall Detection System v2.2."""

from __future__ import annotations

import copy
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from fall_recog.protocol import resolve_profile_thresholds

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def default_config_dict() -> dict[str, Any]:
    """Return built-in default configuration matching config.json."""
    return {
        "profile": "standard",
        "camera": {
            "source": "1",
            "weights": "models/yolov8n-pose.pt",
            "device": None,
            "imgsz": 640,
            "conf": 0.35,
            "use_half": True,
            "use_tracker": True,
            "mjpeg_max_width": 854,
            "privacy_mode": False,
            "wh_fall_thresh": 1.20,
            "wh_stand_thresh": 0.85,
            "torso_lying_min_deg": 55.0,
            "torso_high_angle_deg": 65.0,
            "torso_high_angle_wh": 0.95,
            "torso_stand_max_deg": 35.0,
            "hip_vy_fall_thresh": 0.45,
            "hip_vy_window_s": 0.40,
            "impact_memory_s": 1.20,
            "kp_conf_thresh": 0.30,
            "kp_loss_thresh": 6,
            "kp_prev_min": 8,
            "kp_loss_wh_jump": 0.35,
            "slow_slump_confirm_s": 1.00,
            "slow_slump_extra_suspect_s": 1.50,
            "slow_slump_extra_alarm_s": 4.00,
            "axial_height_drop_ratio": 0.52,
            "axial_hip_drop_norm": 0.18,
            "axial_min_wh": 0.60,
            "jitter_tolerance_s": 1.20,
            "recover_sec": 0.80,
            "intermediate_recover_sec": 4.00,
            "missing_normal_sec": 0.60,
            "missing_alarm_hold_sec": 8.0,
            "min_box_area_ratio": 0.015,
            "safe_zones": [],
        },
        "radar": {
            "udp_host": "0.0.0.0",
            "udp_port": 9001,
            "vel_fall": 0.80,
            "impact_rng": 0.35,
            "vel_still": 0.18,
            "rebound_rng": 0.40,
            "rebound_confirm_frames": 2,
            "rebound_fast_vel": 0.50,
            "impact_expire_sec": 2.50,
            "min_snr": 5.0,
            "motion_cancel_sec": 1.0,
            "human_loss_reset_sec": 3.0,
            "baseline_tau_s": 4.0,
        },
        "fusion": {
            "window_s": 2.0,
            "radar_timeout_s": 5.0,
        },
        "alerts": {
            "webhook_url": "",
            "webhook_cooldown_s": 15.0,
            "voice_enabled": False,
            "voice_cooldown_s": 12.0,
            "suppress_idle_disk_log": True,
            "idle_log_interval_s": 5.0,
        },
    }


def load_config_dict(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load JSON configuration merged onto defaults."""
    base = default_config_dict()
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if target.exists():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base = _deep_merge(base, loaded)
        except Exception as exc:
            print(f"[CONFIG] Failed to parse {target}, using defaults: {exc}")
    return base


def save_config_dict(cfg: dict[str, Any], config_path: str | Path | None = None) -> Path:
    """Persist configuration dict as pretty JSON."""
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def populate_dataclass(cls: type[Any], values: dict[str, Any], **overrides: Any) -> Any:
    """Instantiate a dataclass using matching keys from values + explicit overrides."""
    valid_names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in values.items() if k in valid_names}
    for k, v in overrides.items():
        if k in valid_names and v is not None:
            kwargs[k] = v
    return cls(**kwargs)


def apply_profile_to_config(
    cfg: dict[str, Any],
    profile: str | None = None,
) -> tuple[str, float, float]:
    """Resolve top-level timing profile for camera and radar configs."""
    chosen = profile or str(cfg.get("profile", "standard"))
    mode, s_sec, a_sec = resolve_profile_thresholds(chosen)
    cfg["profile"] = mode
    return mode, s_sec, a_sec
