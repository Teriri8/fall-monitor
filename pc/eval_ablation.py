"""Offline ablation evaluator for Section 10 (Radar-only vs Camera-only vs Fusion)."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fall_recog.board_log import parse_radar_payload
from fall_recog.protocol import resolve_profile_thresholds
from fall_recog.rules import FallDetector, RadarFallConfig
from pc.camera_source import (
    CameraFallConfig,
    LatestFrameGrabber,
    MultiPersonFallManager,
    YoloPoseRunner,
)
from pc.config import load_config_dict, populate_dataclass
from pc.fusion import FusionArbiter, FusionConfig
from pc.recorder import frame_timestamps_path_for


@dataclass
class ClipResult:
    clip_id: str
    label: str  # "fall" or "normal"
    alarmed: bool
    latency_s: float | None
    applicable: bool = True
    early_fp: bool = False


def _summarize(name: str, results: list[ClipResult]) -> dict[str, Any]:
    active = [r for r in results if r.applicable]
    skipped = len(results) - len(active)
    falls = [r for r in active if r.label == "fall"]
    normals = [r for r in active if r.label != "fall"]
    tp = sum(1 for r in falls if r.alarmed)
    fp = sum(1 for r in normals if r.alarmed)
    early_fps = sum(1 for r in falls if r.early_fp)
    recall = (tp / len(falls) * 100.0) if falls else 0.0
    fpr = (fp / len(normals) * 100.0) if normals else 0.0
    latencies = [r.latency_s for r in falls if r.alarmed and r.latency_s is not None]
    mean_lat = (sum(latencies) / len(latencies)) if latencies else None
    return {
        "name": name,
        "clips": len(active),
        "skipped": skipped,
        "tp": tp,
        "fall_total": len(falls),
        "fp": fp,
        "normal_total": len(normals),
        "early_fp": early_fps,
        "recall": f"{recall:.1f}% ({tp}/{len(falls)})" if falls else "-",
        "fpr": f"{fpr:.1f}% ({fp}/{len(normals)})" if normals else "-",
        "mean_latency": f"{mean_lat:.2f} s" if mean_lat is not None else "-",
    }


def load_radar_events(
    radar_path: str | None,
    *,
    radar_cfg: RadarFallConfig | None = None,
) -> list[tuple[float, dict[str, Any]]]:
    """Load recorded radar .jsonl or raw log lines and evaluate through FallDetector."""
    if not radar_path:
        return []
    path = Path(radar_path)
    if not path.exists():
        return []
    det = FallDetector(config=radar_cfg)
    out: list[tuple[float, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            t_s = idx * 0.622
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and "t_ms" in obj:
                        t_s = float(obj["t_ms"]) / 1000.0
                except json.JSONDecodeError:
                    pass
            sample = parse_radar_payload(line, fallback_frame_id=idx)
            if sample is None:
                continue
            ev = det.update(sample, t_ms=int(round(t_s * 1000.0)))
            out.append((t_s, ev))
    return out


def load_frame_timestamps_ms(video_path: str | Path) -> list[int] | None:
    """Load exact per-frame t_ms written by SessionRecorder if sibling *_frames.jsonl exists."""
    ts_path = frame_timestamps_path_for(video_path)
    if not ts_path.exists():
        return None
    stamps: list[int] = []
    with ts_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                stamps.append(int(obj["t_ms"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return stamps if stamps else None


def _evaluate_alarm_times(
    alarm_times_s: list[float],
    *,
    label: str,
    fall_start_s: float,
    onset_grace_s: float = 0.5,
) -> tuple[bool, float | None, bool]:
    """Evaluate alarm timestamps against clip label and fall onset."""
    if label != "fall":
        return (len(alarm_times_s) > 0, None, False)

    early_fp = any(t < (fall_start_s - onset_grace_s) for t in alarm_times_s)
    valid = [t for t in alarm_times_s if t >= (fall_start_s - onset_grace_s)]
    if not valid:
        return (False, None, early_fp)
    first_t = valid[0]
    return (True, max(0.0, first_t - fall_start_s), early_fp)


def evaluate_clip_streams(
    *,
    clip_id: str,
    label: str,
    fall_start_s: float,
    radar_seq: list[tuple[float, dict[str, Any]]],
    camera_seq: list[tuple[float, dict[str, Any]]],
    fusion_cfg: FusionConfig | None = None,
) -> tuple[ClipResult, ClipResult, ClipResult]:
    """Evaluate pre-computed radar and camera event sequences for one clip."""
    has_radar = len(radar_seq) > 0
    has_camera = len(camera_seq) > 0

    r_alarms = [t for t, ev in radar_seq if ev["state"] == "alarm"]
    r_alarmed, r_lat, r_early = _evaluate_alarm_times(r_alarms, label=label, fall_start_s=fall_start_s)
    radar_res = ClipResult(
        clip_id=clip_id,
        label=label,
        alarmed=r_alarmed,
        latency_s=r_lat,
        applicable=has_radar,
        early_fp=r_early,
    )

    c_alarms = [t for t, ev in camera_seq if ev["state"] == "alarm"]
    c_alarmed, c_lat, c_early = _evaluate_alarm_times(c_alarms, label=label, fall_start_s=fall_start_s)
    cam_res = ClipResult(
        clip_id=clip_id,
        label=label,
        alarmed=c_alarmed,
        latency_s=c_lat,
        applicable=has_camera,
        early_fp=c_early,
    )

    arbiter = FusionArbiter(config=fusion_cfg)
    f_alarms: list[float] = []
    radar_idx = 0
    for t_s, cev in camera_seq:
        while radar_idx < len(radar_seq) and radar_seq[radar_idx][0] <= t_s:
            rt, rev = radar_seq[radar_idx]
            fev = arbiter.update_radar(rev, rt)
            if fev["state"] == "alarm":
                f_alarms.append(rt)
            radar_idx += 1
        fev = arbiter.update_camera(cev, t_s)
        if fev["state"] == "alarm":
            f_alarms.append(t_s)

    while radar_idx < len(radar_seq):
        rt, rev = radar_seq[radar_idx]
        fev = arbiter.update_radar(rev, rt)
        if fev["state"] == "alarm":
            f_alarms.append(rt)
        radar_idx += 1

    f_alarmed, f_lat, f_early = _evaluate_alarm_times(f_alarms, label=label, fall_start_s=fall_start_s)
    fusion_res = ClipResult(
        clip_id=clip_id,
        label=label,
        alarmed=f_alarmed,
        latency_s=f_lat,
        applicable=(has_camera or has_radar),
        early_fp=f_early,
    )
    return radar_res, cam_res, fusion_res


def evaluate_manifest(
    manifest_path: str,
    weights: str = "models/yolov8n-pose.pt",
    *,
    profile: str = "standard",
    config_path: str | None = None,
) -> list[dict[str, Any]]:
    """Run radar-only, camera-only, and fusion evaluation over a JSON or CSV clip manifest."""
    path = Path(manifest_path)
    if path.suffix.lower() == ".json":
        clips = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open("r", encoding="utf-8") as fh:
            clips = list(csv.DictReader(fh))

    raw_cfg = load_config_dict(config_path)
    mode, s_sec, a_sec = resolve_profile_thresholds(profile)
    cam_section = raw_cfg.get("camera", {})
    radar_section = raw_cfg.get("radar", {})
    fusion_section = raw_cfg.get("fusion", {})

    pose_runner = YoloPoseRunner(
        weights=weights,
        device=cam_section.get("device"),
        conf=float(cam_section.get("conf", 0.35)),
        imgsz=int(cam_section.get("imgsz", 640)),
        min_box_area_ratio=float(cam_section.get("min_box_area_ratio", 0.015)),
        use_half=bool(cam_section.get("use_half", True)),
        use_tracker=bool(cam_section.get("use_tracker", True)),
    )

    radar_res: list[ClipResult] = []
    cam_res: list[ClipResult] = []
    fusion_res: list[ClipResult] = []

    for i, item in enumerate(clips):
        clip_id = str(item.get("clip_id", f"clip-{i+1}"))
        label = str(item.get("label", "normal")).strip().lower()
        video_path = item.get("video_path")
        radar_path = item.get("radar_log_path")
        fall_start_s = float(item.get("fall_start_s", 0.0) or 0.0)

        radar_cfg = populate_dataclass(
            RadarFallConfig,
            radar_section,
            profile=mode,
            suspect_sec=s_sec,
            alarm_sec=a_sec,
        )
        radar_seq = load_radar_events(radar_path, radar_cfg=radar_cfg)

        cam_cfg = populate_dataclass(
            CameraFallConfig,
            cam_section,
            profile=mode,
            suspect_sec=s_sec,
            alarm_sec=a_sec,
        )
        cam_mgr = MultiPersonFallManager(config=cam_cfg, device_id="cam-1")
        pose_runner.reset_tracker()

        camera_seq: list[tuple[float, dict[str, Any]]] = []
        if video_path and Path(video_path).exists():
            exact_stamps = load_frame_timestamps_ms(video_path)
            grabber = LatestFrameGrabber(source=video_path)
            grabber.start()
            try:
                frame_idx = 0
                while True:
                    frame, fallback_t_ms, fid = grabber.get_latest()
                    if frame is None:
                        break
                    t_ms = (
                        exact_stamps[frame_idx]
                        if (exact_stamps is not None and frame_idx < len(exact_stamps))
                        else fallback_t_ms
                    )
                    frame_idx += 1
                    observations, _ms = pose_runner.infer_all(frame)
                    cev, _metrics, _people = cam_mgr.update_observations(
                        observations, t_ms=t_ms, frame_id=fid
                    )
                    camera_seq.append((t_ms / 1000.0, cev))
            finally:
                grabber.stop()

        fusion_cfg = populate_dataclass(FusionConfig, fusion_section)
        r_one, c_one, f_one = evaluate_clip_streams(
            clip_id=clip_id,
            label=label,
            fall_start_s=fall_start_s,
            radar_seq=radar_seq,
            camera_seq=camera_seq,
            fusion_cfg=fusion_cfg,
        )
        radar_res.append(r_one)
        cam_res.append(c_one)
        fusion_res.append(f_one)

    return [
        _summarize("仅雷达", radar_res),
        _summarize("仅摄像头", cam_res),
        _summarize("融合（三取二）", fusion_res),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline ablation benchmark for Fall Detection v2")
    parser.add_argument("--manifest", required=True, help="CSV or JSON manifest of clips")
    parser.add_argument("--weights", default="models/yolov8n-pose.pt")
    parser.add_argument("--profile", choices=("standard", "demo"), default="standard")
    parser.add_argument("--config", default=None, help="Optional config.json override")
    parser.add_argument("--json-out", default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    rows = evaluate_manifest(
        args.manifest,
        weights=args.weights,
        profile=args.profile,
        config_path=args.config,
    )
    print("| 配置 | 有效样本 | 召回率 | 误报率 | 平均报警延迟 | 提前误报 |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        print(
            f"| {row['name']} | {row['clips']} | {row['recall']} | {row['fpr']} | "
            f"{row['mean_latency']} | {row['early_fp']} |"
        )
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
