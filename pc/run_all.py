"""One-click launcher for Fall Detection System v2.2 (Camera + WS63 UDP + Fusion + Alerts)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
from datetime import datetime

import uvicorn

from fall_recog.protocol import MonotonicClock, resolve_profile_thresholds
from fall_recog.rules import RadarFallConfig
from pc.alerts import AlertDispatcher
from pc.camera_source import (
    DEFAULT_USB_CAMERA_INDEX,
    CameraFallConfig,
    CameraSource,
    list_cameras,
)
from pc.config import load_config_dict, populate_dataclass
from pc.fusion import FusionArbiter, FusionConfig
from pc.recorder import SessionRecorder
from pc.server import EventStore, create_app, get_lan_urls
from pc.udp_source import UdpRadarSource


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fall Detection v2.2 Unified Runner")
    parser.add_argument("--config", default=None, help="Path to JSON configuration file (default: config.json)")
    parser.add_argument(
        "--source",
        default=None,
        help=f"Camera source: USB index (default {DEFAULT_USB_CAMERA_INDEX}), rtsp://..., http://..., or video path",
    )
    parser.add_argument("--weights", default=None, help="YOLOv8 pose weights path")
    parser.add_argument("--device", default=None, help="Inference device: cuda:0 or cpu (auto if omitted)")
    parser.add_argument(
        "--profile",
        choices=("standard", "demo"),
        default=None,
        help="Detection timing preset: standard (3s/8s) or demo (1s/3s)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Web server bind host")
    parser.add_argument("--port", type=int, default=8000, help="Web server port")
    parser.add_argument("--udp-host", default=None, help="WS63 UDP bind host (default from config: 0.0.0.0)")
    parser.add_argument("--udp-port", type=int, default=None, help="WS63 UDP listen port (default 9001)")
    parser.add_argument("--privacy", action="store_true", help="Enable privacy-preserving skeleton mode")
    parser.add_argument("--voice", action="store_true", help="Enable local Windows voice alarm announcements")
    parser.add_argument("--webhook", default=None, help="Webhook URL for alarm notifications")
    parser.add_argument("--no-camera", action="store_true", help="Disable camera capture (API/UDP test mode)")
    parser.add_argument("--no-udp", action="store_true", help="Disable UDP radar listener")
    parser.add_argument("--show-cv", action="store_true", help="Also open local OpenCV preview window")
    parser.add_argument("--list-cameras", action="store_true", help="List available camera indices and exit")
    parser.add_argument(
        "--no-strict-9-keys",
        action="store_true",
        help="Allow extra keys in POST /api/events (default enforces exact 9-key contract)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_cameras:
        cams = list_cameras()
        if not cams:
            print("No readable camera devices found.")
        for c in cams:
            print(f"[{c['index']}] {c['name']} ({c['width']}x{c['height']}, readable={c['readable']})")
        return 0

    cfg_dict = load_config_dict(args.config)
    cam_section = cfg_dict.get("camera", {})
    radar_section = cfg_dict.get("radar", {})
    fusion_section = cfg_dict.get("fusion", {})
    alerts_section = cfg_dict.get("alerts", {})

    chosen_profile = args.profile or str(cfg_dict.get("profile", "standard"))
    mode, suspect_sec, alarm_sec = resolve_profile_thresholds(chosen_profile)

    source = args.source if args.source is not None else str(cam_section.get("source", DEFAULT_USB_CAMERA_INDEX))
    weights = args.weights if args.weights is not None else str(cam_section.get("weights", "models/yolov8n-pose.pt"))
    device = args.device if args.device is not None else cam_section.get("device")
    udp_host = args.udp_host if args.udp_host is not None else str(radar_section.get("udp_host", "0.0.0.0"))
    udp_port = args.udp_port if args.udp_port is not None else int(radar_section.get("udp_port", 9001))

    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("logs", exist_ok=True)
    event_log_path = os.path.join("logs", f"events_{run_tag}.jsonl")
    fusion_log_path = os.path.join("logs", f"fusion_{run_tag}.jsonl")

    clock = MonotonicClock()
    fusion_cfg = populate_dataclass(FusionConfig, fusion_section)
    fusion = FusionArbiter(config=fusion_cfg, log_path=fusion_log_path)
    recorder = SessionRecorder(base_dir="datasets/recorded")
    alert_dispatcher = AlertDispatcher(
        webhook_url=args.webhook if args.webhook is not None else str(alerts_section.get("webhook_url", "")),
        webhook_cooldown_s=float(alerts_section.get("webhook_cooldown_s", 15.0)),
        voice_enabled=bool(args.voice or alerts_section.get("voice_enabled", False)),
        voice_cooldown_s=float(alerts_section.get("voice_cooldown_s", 12.0)),
    )

    cam_cfg = populate_dataclass(
        CameraFallConfig,
        cam_section,
        profile=mode,
        suspect_sec=suspect_sec,
        alarm_sec=alarm_sec,
        privacy_mode=True if args.privacy else None,
    )
    radar_cfg = populate_dataclass(
        RadarFallConfig,
        radar_section,
        profile=mode,
        suspect_sec=suspect_sec,
        alarm_sec=alarm_sec,
    )

    store = EventStore(
        clock=clock,
        fusion=fusion,
        recorder=recorder,
        alert_dispatcher=alert_dispatcher,
        strict_9_keys=not args.no_strict_9_keys,
        log_path=event_log_path,
        port=args.port,
        suppress_idle_disk_log=bool(alerts_section.get("suppress_idle_disk_log", True)),
        idle_log_interval_s=float(alerts_section.get("idle_log_interval_s", 5.0)),
    )

    camera_source: CameraSource | None = None
    udp_source: UdpRadarSource | None = None

    def on_cam_event(ev: dict, metrics: dict) -> None:
        store.ingest_event(ev, camera_metrics=metrics, run_fusion=True)

    def on_udp_event(ev: dict) -> None:
        store.ingest_event(ev, run_fusion=True)

    if not args.no_camera:
        camera_source = CameraSource(
            source=source,
            weights=weights,
            device=device,
            conf=float(cam_section.get("conf", 0.35)),
            imgsz=int(cam_section.get("imgsz", 640)),
            use_half=bool(cam_section.get("use_half", True)),
            use_tracker=bool(cam_section.get("use_tracker", True)),
            clock=clock,
            config=cam_cfg,
            on_event=on_cam_event,
            recorder=recorder,
            show_cv=args.show_cv,
        )
        store.camera_source = camera_source

    if not args.no_udp:
        udp_source = UdpRadarSource(
            host=udp_host,
            port=udp_port,
            clock=clock,
            config=radar_cfg,
            on_event=on_udp_event,
            recorder=recorder,
        )
        store.udp_source = udp_source

    app = create_app(
        store=store,
        camera_source=camera_source,
        udp_source=udp_source,
        fusion=fusion,
        recorder=recorder,
        alert_dispatcher=alert_dispatcher,
        clock=clock,
        port=args.port,
        config_path=args.config,
    )

    stop_ticker = threading.Event()

    def fusion_ticker() -> None:
        while not stop_ticker.is_set():
            store.step_fusion_tick()
            stop_ticker.wait(0.5)

    ticker_thread = threading.Thread(target=fusion_ticker, name="fusion-ticker", daemon=True)

    try:
        if udp_source is not None:
            udp_source.start()
            print(f"[OK] UDP radar listener started on {udp_host}:{udp_port}")
        if camera_source is not None:
            camera_source.start()
            print(
                f"[OK] Camera source started (source={source}, "
                f"device={camera_source.pose.device}, profile={mode}, "
                f"tracker={camera_source.pose.use_tracker})"
            )
        ticker_thread.start()

        print("[OK] Web dashboard URLs (PC & Mobile):")
        for url in get_lan_urls(args.port):
            print(f"     -> {url}")
        print(f"[OK] Logs: {event_log_path} | {fusion_log_path}")

        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        stop_ticker.set()
        ticker_thread.join(timeout=1.5)
        if recorder.is_recording():
            recorder.stop()
        if camera_source is not None:
            camera_source.stop()
        if udp_source is not None:
            udp_source.stop()
        alert_dispatcher.stop()
        store.close()
        fusion.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
