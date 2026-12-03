"""FastAPI monitoring server for Fall Detection System v2.2 (HTTP + SSE + MJPEG + Hot Config)."""

from __future__ import annotations

import asyncio
import collections
import json
import os
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from fall_recog.protocol import (
    MonotonicClock,
    make_event,
    resolve_profile_thresholds,
    validate_event,
)
from pc.alerts import AlertDispatcher
from pc.config import load_config_dict, save_config_dict
from pc.recorder import SessionRecorder, list_snapshots, save_snapshot

WEB_DIR = Path(__file__).resolve().parent / "web"

_LAN_CACHE_LOCK = threading.Lock()
_LAN_CACHE: tuple[int, float, list[str]] | None = None


def get_lan_urls(port: int, *, cache_ttl_s: float = 30.0) -> list[str]:
    """Discover local/LAN HTTP URLs with short TTL caching so async routes never stall."""
    global _LAN_CACHE
    now = time.monotonic()
    with _LAN_CACHE_LOCK:
        if _LAN_CACHE is not None and _LAN_CACHE[0] == port and (now - _LAN_CACHE[1]) < cache_ttl_s:
            return list(_LAN_CACHE[2])

    urls = [f"http://127.0.0.1:{port}"]
    seen = {"127.0.0.1"}
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.2)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        if ip and ip not in seen:
            seen.add(ip)
            urls.append(f"http://{ip}:{port}")
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in seen:
                seen.add(ip)
                urls.append(f"http://{ip}:{port}")
    except OSError:
        pass

    with _LAN_CACHE_LOCK:
        _LAN_CACHE = (port, now, list(urls))
    return urls


def _make_placeholder_jpeg(text: str = "CAM-1 WAITING FOR VIDEO...") -> bytes:
    """Create a lightweight JPEG placeholder when no camera frame is available yet."""
    import cv2
    import numpy as np

    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:] = (16, 22, 34)
    cv2.putText(
        img,
        text,
        (70, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (140, 165, 195),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return buf.tobytes() if ok else b""


class EventStore:
    """Thread-safe event repository, synchronized fusion coordinator, snapshots, and SSE fan-out."""

    def __init__(
        self,
        clock: MonotonicClock | None = None,
        fusion: Any | None = None,
        camera_source: Any | None = None,
        udp_source: Any | None = None,
        recorder: SessionRecorder | None = None,
        alert_dispatcher: AlertDispatcher | None = None,
        strict_9_keys: bool = True,
        log_path: str | None = None,
        snapshots_dir: str = "logs/snapshots",
        port: int = 8000,
        suppress_idle_disk_log: bool = True,
        idle_log_interval_s: float = 5.0,
    ) -> None:
        self.clock = clock or MonotonicClock()
        self.fusion = fusion
        self.camera_source = camera_source
        self.udp_source = udp_source
        self.recorder = recorder
        self.alert_dispatcher = alert_dispatcher
        self.strict_9_keys = strict_9_keys
        self.log_path = log_path
        self.snapshots_dir = snapshots_dir
        self.port = port
        self.suppress_idle_disk_log = bool(suppress_idle_disk_log)
        self.idle_log_interval_s = max(0.5, float(idle_log_interval_s))

        self._log_fh = None
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            self._log_fh = open(self.log_path, "a", encoding="utf-8")

        self._lock = threading.Lock()
        self._fusion_lock = threading.Lock()
        self._devices: dict[str, dict[str, Any]] = {}
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=200)
        self._camera_metrics: dict[str, Any] = {}
        self._subscribers: dict[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop] = {}
        self._last_snapshot_mono: dict[str, float] = {}
        self._last_disk_log: dict[str, tuple[str, str, float]] = {}
        self._snaps_cache: tuple[float, list[dict[str, Any]]] | None = None
        self._profile_fallback: dict[str, Any] = {
            "profile": "standard",
            "suspect_sec": 3.0,
            "alarm_sec": 8.0,
            "jitter_tolerance_s": 1.2,
        }

    def close(self) -> None:
        with self._lock:
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                except OSError:
                    pass
                self._log_fh = None

    def _should_log_disk_locked(self, ev: dict[str, Any]) -> bool:
        if not self.suppress_idle_disk_log or ev["state"] != "normal":
            return True
        dev = ev["device_id"]
        now = time.monotonic()
        prev = self._last_disk_log.get(dev)
        if prev is None or prev[0] != ev["state"] or prev[1] != ev["reason"]:
            self._last_disk_log[dev] = (ev["state"], ev["reason"], now)
            return True
        if (now - prev[2]) >= self.idle_log_interval_s:
            self._last_disk_log[dev] = (ev["state"], ev["reason"], now)
            return True
        return False

    def _append_log_locked(self, event: dict[str, Any]) -> None:
        if not self.log_path or not self._should_log_disk_locked(event):
            return
        if self._log_fh is None or self._log_fh.closed:
            self._log_fh = open(self.log_path, "a", encoding="utf-8")
        self._log_fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        if event["state"] in ("suspect", "alarm"):
            self._log_fh.flush()

    def _broadcast_locked(self, event: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for queue, loop in list(self._subscribers.items()):
            if loop.is_closed():
                dead.append(queue)
                continue
            try:
                loop.call_soon_threadsafe(self._put_nowait_drop_oldest, queue, event)
            except RuntimeError:
                dead.append(queue)
        for q in dead:
            self._subscribers.pop(q, None)

    @staticmethod
    def _put_nowait_drop_oldest(queue: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        queue.put_nowait(item)

    def _maybe_capture_snapshot(self, ev: dict[str, Any]) -> str | None:
        """Auto-save annotated frame on alarm or radar_veto with a 5s cooldown."""
        if self.camera_source is None:
            return None
        tag: str | None = None
        if ev["state"] == "alarm":
            tag = f"alarm_{ev['reason']}"
        elif ev["reason"] == "radar_veto":
            tag = "radar_veto"
        if tag is None:
            return None

        now = time.monotonic()
        with self._lock:
            last_t = self._last_snapshot_mono.get(tag, -1e9)
            if (now - last_t) < 5.0:
                return None
            self._last_snapshot_mono[tag] = now

        jpeg = self.camera_source.get_latest_jpeg()
        saved = save_snapshot(jpeg, tag=tag, snapshots_dir=self.snapshots_dir)
        if saved is not None:
            with self._lock:
                self._snaps_cache = None
            return saved["name"]
        return None

    def _get_cached_snapshots(self, limit: int = 8) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if self._snaps_cache is not None and (now - self._snaps_cache[0]) < 1.5:
                return list(self._snaps_cache[1])[:limit]
        snaps = list_snapshots(self.snapshots_dir, limit=max(limit, 20))
        with self._lock:
            self._snaps_cache = (now, snaps)
        return snaps[:limit]

    def _handle_post_event_effects(self, ev: dict[str, Any]) -> None:
        snap_name = self._maybe_capture_snapshot(ev)
        if ev["state"] == "alarm" and self.alert_dispatcher is not None:
            self.alert_dispatcher.notify_alarm(ev, snapshot_name=snap_name)

    def ingest_event(
        self,
        raw_event: dict[str, Any],
        *,
        camera_metrics: dict[str, Any] | None = None,
        run_fusion: bool = False,
    ) -> dict[str, Any]:
        """Validate, store, optionally fuse, snapshot, notify, log, and broadcast an event."""
        ev = validate_event(raw_event, strict_keys=self.strict_9_keys)
        fusion_ev: dict[str, Any] | None = None

        with self._lock:
            self._devices[ev["device_id"]] = ev
            self._history.appendleft(ev)
            if camera_metrics is not None:
                self._camera_metrics = dict(camera_metrics)
            self._append_log_locked(ev)
            self._broadcast_locked(ev)

        if run_fusion and self.fusion is not None and ev["device_id"] in ("cam-1", "ws63-1"):
            with self._fusion_lock:
                now_s = self.clock.now_s()
                if ev["device_id"] == "cam-1":
                    fusion_ev = self.fusion.update_camera(ev, now_s)
                else:
                    fusion_ev = self.fusion.update_radar(ev, now_s)
                if fusion_ev is not None:
                    with self._lock:
                        self._devices[fusion_ev["device_id"]] = fusion_ev
                        self._history.appendleft(fusion_ev)
                        self._append_log_locked(fusion_ev)
                        self._broadcast_locked(fusion_ev)
            if fusion_ev is not None:
                self._handle_post_event_effects(fusion_ev)
        elif ev["device_id"] == "cam-1":
            self._handle_post_event_effects(ev)

        return ev

    def step_fusion_tick(self) -> dict[str, Any] | None:
        """Advance fusion timeout/degradation check; emit logs/SSE/snapshot if state/mode changed."""
        if self.fusion is None:
            return None
        with self._fusion_lock:
            now_s = self.clock.now_s()
            if hasattr(self.fusion, "tick_with_change"):
                fusion_ev, changed = self.fusion.tick_with_change(now_s)
            else:
                fusion_ev = self.fusion.tick(now_s)
                changed = False
            with self._lock:
                self._devices[fusion_ev["device_id"]] = fusion_ev
                if changed:
                    self._history.appendleft(fusion_ev)
                    self._append_log_locked(fusion_ev)
                    self._broadcast_locked(fusion_ev)
        if changed:
            self._handle_post_event_effects(fusion_ev)
        return fusion_ev

    def update_camera_metrics(self, metrics: dict[str, Any]) -> None:
        with self._lock:
            self._camera_metrics = dict(metrics)

    def set_profile(
        self,
        profile: str,
        suspect_sec: float | None = None,
        alarm_sec: float | None = None,
    ) -> dict[str, Any]:
        """Synchronize detection profile across camera, radar, and fallback cache."""
        cam_res: dict[str, Any] | None = None
        if self.camera_source is not None and hasattr(self.camera_source, "set_profile"):
            cam_res = self.camera_source.set_profile(profile, suspect_sec=suspect_sec, alarm_sec=alarm_sec)
        if self.udp_source is not None and hasattr(self.udp_source, "set_profile"):
            self.udp_source.set_profile(profile, suspect_sec=suspect_sec, alarm_sec=alarm_sec)

        if cam_res is not None:
            with self._lock:
                self._profile_fallback = dict(cam_res)
            return cam_res

        with self._lock:
            mode, s_sec, a_sec = resolve_profile_thresholds(
                profile,
                suspect_sec=suspect_sec,
                alarm_sec=alarm_sec,
                current_suspect=self._profile_fallback.get("suspect_sec", 3.0),
                current_alarm=self._profile_fallback.get("alarm_sec", 8.0),
            )
            self._profile_fallback["profile"] = mode
            self._profile_fallback["suspect_sec"] = s_sec
            self._profile_fallback["alarm_sec"] = a_sec
            return dict(self._profile_fallback)

    def get_profile(self) -> dict[str, Any]:
        if self.camera_source is not None and hasattr(self.camera_source, "get_profile"):
            return self.camera_source.get_profile()
        with self._lock:
            return dict(self._profile_fallback)

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        with self._lock:
            self._subscribers[queue] = loop
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.pop(queue, None)

    def snapshot(self) -> dict[str, Any]:
        now_s = self.clock.now_s()
        fusion_status = self.fusion.get_status(now_s) if self.fusion is not None else None
        recording_status = self.recorder.get_status() if self.recorder is not None else None
        radar_diag = (
            self.udp_source.get_diagnostics(now_s)
            if (self.udp_source is not None and hasattr(self.udp_source, "get_diagnostics"))
            else None
        )
        alert_status = self.alert_dispatcher.get_status() if self.alert_dispatcher is not None else None
        profile_info = self.get_profile()
        snaps = self._get_cached_snapshots(limit=8)
        with self._lock:
            return {
                "t_ms": self.clock.now_ms(),
                "devices": {k: dict(v) for k, v in self._devices.items()},
                "history": list(self._history)[:50],
                "camera_metrics": dict(self._camera_metrics),
                "fusion_status": fusion_status,
                "radar_diag": radar_diag,
                "alert_status": alert_status,
                "profile": profile_info,
                "recording": recording_status,
                "snapshots": snaps,
                "urls": get_lan_urls(self.port),
            }


def create_app(
    *,
    store: EventStore | None = None,
    camera_source: Any | None = None,
    udp_source: Any | None = None,
    fusion: Any | None = None,
    recorder: SessionRecorder | None = None,
    alert_dispatcher: AlertDispatcher | None = None,
    clock: MonotonicClock | None = None,
    snapshots_dir: str = "logs/snapshots",
    port: int = 8000,
    config_path: str | Path | None = None,
) -> FastAPI:
    """Create the FastAPI app for Fall Detection v2.2."""
    shared_clock = clock or (store.clock if store else MonotonicClock())
    shared_fusion = fusion if fusion is not None else (store.fusion if store else None)
    shared_recorder = recorder if recorder is not None else (store.recorder if store else SessionRecorder())
    shared_alerts = alert_dispatcher if alert_dispatcher is not None else (store.alert_dispatcher if store else None)
    shared_store = store or EventStore(
        clock=shared_clock,
        fusion=shared_fusion,
        camera_source=camera_source,
        udp_source=udp_source,
        recorder=shared_recorder,
        alert_dispatcher=shared_alerts,
        snapshots_dir=snapshots_dir,
        port=port,
    )
    if shared_store.camera_source is None and camera_source is not None:
        shared_store.camera_source = camera_source
    if shared_store.udp_source is None and udp_source is not None:
        shared_store.udp_source = udp_source
    if shared_store.recorder is None and shared_recorder is not None:
        shared_store.recorder = shared_recorder
    if shared_store.alert_dispatcher is None and shared_alerts is not None:
        shared_store.alert_dispatcher = shared_alerts

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(title="Fall Detection v2.2 Monitor", version="2.2.0", lifespan=lifespan)
    app.state.store = shared_store
    app.state.camera_source = camera_source
    app.state.udp_source = udp_source
    app.state.fusion = shared_fusion
    app.state.recorder = shared_recorder
    app.state.alert_dispatcher = shared_alerts
    app.state.clock = shared_clock

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/state")
    async def get_state() -> JSONResponse:
        shared_store.step_fusion_tick()
        if camera_source is not None:
            _ev, metrics = camera_source.get_latest_state()
            if metrics:
                shared_store.update_camera_metrics(metrics)
        return JSONResponse(shared_store.snapshot())

    @app.get("/api/telemetry")
    async def get_telemetry(limit: int = 80) -> JSONResponse:
        lim = max(10, min(200, int(limit)))
        cam_series = (
            camera_source.get_telemetry_series(limit=lim)
            if (camera_source is not None and hasattr(camera_source, "get_telemetry_series"))
            else []
        )
        radar_series = (
            udp_source.get_telemetry_series(limit=lim)
            if (udp_source is not None and hasattr(udp_source, "get_telemetry_series"))
            else []
        )
        return JSONResponse({"camera": cam_series, "radar": radar_series})

    @app.post("/api/events")
    async def post_event(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        try:
            ev = shared_store.ingest_event(payload, run_fusion=True)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse({"ok": True, "event": ev})

    @app.post("/api/mode")
    async def set_mode(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        profile = str(body.get("profile", "standard"))
        suspect_sec = body.get("suspect_sec")
        alarm_sec = body.get("alarm_sec")
        updated = shared_store.set_profile(profile, suspect_sec=suspect_sec, alarm_sec=alarm_sec)
        return JSONResponse({"ok": True, "profile": updated, "snapshot": shared_store.snapshot()})

    @app.post("/api/privacy")
    async def set_privacy(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        enabled = bool(body.get("enabled", False))
        if camera_source is not None and hasattr(camera_source, "set_privacy_mode"):
            enabled = camera_source.set_privacy_mode(enabled)
            _ev, metrics = camera_source.get_latest_state()
            if metrics:
                metrics["privacy_mode"] = enabled
                shared_store.update_camera_metrics(metrics)
        return JSONResponse({"ok": True, "privacy_mode": enabled, "snapshot": shared_store.snapshot()})

    @app.get("/api/config")
    async def get_config() -> JSONResponse:
        cam_cfg = (
            camera_source.get_config_snapshot()
            if (camera_source is not None and hasattr(camera_source, "get_config_snapshot"))
            else shared_store.get_profile()
        )
        alert_cfg = shared_alerts.get_status() if shared_alerts is not None else {}
        return JSONResponse({"camera": cam_cfg, "alerts": alert_cfg})

    @app.post("/api/config")
    async def update_config(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

        cam_body = body.get("camera", body)
        if camera_source is not None and hasattr(camera_source, "update_thresholds") and isinstance(cam_body, dict):
            camera_source.update_thresholds(cam_body)
            _ev, metrics = camera_source.get_latest_state()
            if metrics:
                shared_store.update_camera_metrics(metrics)

        alert_body = body.get("alerts")
        if shared_alerts is not None and isinstance(alert_body, dict):
            shared_alerts.update_settings(
                webhook_url=alert_body.get("webhook_url"),
                webhook_cooldown_s=alert_body.get("webhook_cooldown_s"),
                voice_enabled=alert_body.get("voice_enabled"),
                voice_cooldown_s=alert_body.get("voice_cooldown_s"),
            )

        saved_path = None
        if body.get("save"):
            disk_cfg = load_config_dict(config_path)
            if camera_source is not None and hasattr(camera_source, "get_config_snapshot"):
                disk_cfg["camera"].update(camera_source.get_config_snapshot())
            if shared_alerts is not None:
                st = shared_alerts.get_status()
                disk_cfg["alerts"]["webhook_url"] = st["webhook_url"]
                disk_cfg["alerts"]["webhook_cooldown_s"] = st["webhook_cooldown_s"]
                disk_cfg["alerts"]["voice_enabled"] = st["voice_enabled"]
                disk_cfg["alerts"]["voice_cooldown_s"] = st["voice_cooldown_s"]
            saved_path = str(save_config_dict(disk_cfg, config_path))

        return JSONResponse(
            {
                "ok": True,
                "saved_path": saved_path,
                "snapshot": shared_store.snapshot(),
            }
        )

    @app.post("/api/alerts/test")
    async def test_alert() -> JSONResponse:
        if shared_alerts is None:
            raise HTTPException(status_code=400, detail="Alert dispatcher not configured")
        ev = make_event(
            device_id="fusion-1",
            t_ms=shared_clock.now_ms(),
            frame_id=0,
            state="alarm",
            action="fall",
            reason="manual_test",
            rng=1.55,
            vel=-1.10,
            human=1,
        )
        queued = shared_alerts.notify_alarm(ev, force=True)
        return JSONResponse({"ok": True, "queued": queued, "alert_status": shared_alerts.get_status()})

    @app.post("/api/record/start")
    async def start_recording(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        scenario = str(body.get("scenario", "fall"))
        label = body.get("label")
        fps = float(shared_store.snapshot().get("camera_metrics", {}).get("fps") or 15.0)
        status = shared_recorder.start(scenario=scenario, label=label, fps=fps)
        return JSONResponse({"ok": True, "recording": status})

    @app.post("/api/record/mark")
    async def mark_recording_fall(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        fall_start_s = body.get("fall_start_s")
        res = shared_recorder.mark_fall(fall_start_s=None if fall_start_s is None else float(fall_start_s))
        return JSONResponse({"ok": True, **res})

    @app.post("/api/record/stop")
    async def stop_recording(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        raw_fall_s = body.get("fall_start_s")
        fall_start_s = None if raw_fall_s is None else float(raw_fall_s)
        discard = bool(body.get("discard", False))
        result = shared_recorder.stop(fall_start_s=fall_start_s, discard=discard)
        return JSONResponse({"ok": True, "result": result, "recording": shared_recorder.get_status()})

    @app.get("/api/snapshots")
    async def get_snapshots() -> JSONResponse:
        return JSONResponse({"snapshots": shared_store._get_cached_snapshots(limit=20)})

    @app.get("/api/snapshots/{filename}")
    async def get_snapshot_file(filename: str) -> FileResponse:
        if Path(filename).name != filename or not filename.endswith(".jpg"):
            raise HTTPException(status_code=400, detail="Invalid snapshot filename")
        target = Path(shared_store.snapshots_dir) / filename
        if not target.exists():
            raise HTTPException(status_code=404, detail="Snapshot not found")
        return FileResponse(target, media_type="image/jpeg")

    @app.post("/api/reset")
    async def reset_alerts() -> JSONResponse:
        now_s = shared_clock.now_s()
        now_ms = shared_clock.now_ms()
        if camera_source is not None:
            camera_source.reset()
        if udp_source is not None:
            udp_source.reset()
        if shared_fusion is not None:
            with shared_store._fusion_lock:
                fusion_ev = shared_fusion.reset(now_s)
                with shared_store._lock:
                    shared_store._devices[fusion_ev["device_id"]] = fusion_ev
                    shared_store._history.appendleft(fusion_ev)
                    shared_store._append_log_locked(fusion_ev)
                    shared_store._broadcast_locked(fusion_ev)

        snap_devices = shared_store.snapshot()["devices"]
        for dev_id in ("cam-1", "ws63-1"):
            if dev_id in snap_devices:
                prev = snap_devices[dev_id]
                shared_store.ingest_event(
                    make_event(
                        device_id=dev_id,
                        t_ms=now_ms,
                        frame_id=int(prev.get("frame_id", 0)),
                        state="normal",
                        action="none",
                        reason="manual_reset",
                        rng=0,
                        vel=0,
                        human=int(prev.get("human", 0)),
                    ),
                    run_fusion=False,
                )
        return JSONResponse({"ok": True, "snapshot": shared_store.snapshot()})

    @app.post("/api/simulate/radar")
    async def simulate_radar(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        mode = str(body.get("mode", "normal")).lower()
        now_ms = shared_clock.now_ms()
        with shared_store._lock:
            prev_ws = shared_store._devices.get("ws63-1", {})
            next_fid = int(prev_ws.get("frame_id", 0)) + 1

        if mode == "suspect":
            ev = make_event(
                device_id="ws63-1",
                t_ms=now_ms,
                frame_id=next_fid,
                state="suspect",
                action="fall",
                reason="fast_then_still",
                rng=1.55,
                vel=-1.25,
                human=1,
            )
        elif mode == "alarm":
            ev = make_event(
                device_id="ws63-1",
                t_ms=now_ms,
                frame_id=next_fid,
                state="alarm",
                action="fall",
                reason="fast_then_still",
                rng=1.52,
                vel=0.02,
                human=1,
            )
        else:
            ev = make_event(
                device_id="ws63-1",
                t_ms=now_ms,
                frame_id=next_fid,
                state="normal",
                action="still",
                reason="idle",
                rng=2.10,
                vel=0.03,
                human=1,
            )
        shared_store.ingest_event(ev, run_fusion=True)
        return JSONResponse({"ok": True, "event": ev, "snapshot": shared_store.snapshot()})

    @app.get("/api/events/stream")
    async def event_stream(request: Request) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        queue = shared_store.subscribe(loop)

        async def generator():
            try:
                init_payload = json.dumps(
                    {"type": "snapshot", "data": shared_store.snapshot()},
                    ensure_ascii=False,
                )
                yield f"event: snapshot\ndata: {init_payload}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=10.0)
                        payload = json.dumps(item, ensure_ascii=False)
                        yield f"event: device_event\ndata: {payload}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                shared_store.unsubscribe(queue)

        return StreamingResponse(generator(), media_type="text/event-stream")

    @app.get("/video/cam-1")
    async def video_feed(request: Request) -> StreamingResponse:
        placeholder = _make_placeholder_jpeg()

        async def mjpeg_generator():
            while True:
                if await request.is_disconnected():
                    break
                frame_bytes = camera_source.get_latest_jpeg() if camera_source is not None else None
                chunk = frame_bytes if frame_bytes else placeholder
                if chunk:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(chunk)}\r\n\r\n".encode("ascii")
                        + chunk
                        + b"\r\n"
                    )
                await asyncio.sleep(0.05)

        return StreamingResponse(
            mjpeg_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app


def _main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    app = create_app(port=port)
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    _main()
