"""Asynchronous alert dispatcher (Webhook push + optional Windows local TTS)."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import urllib.request
from datetime import datetime
from typing import Any


def build_webhook_payload(webhook_url: str, event: dict[str, Any], snapshot_name: str | None = None) -> dict[str, Any]:
    """Format an alert payload tailored for DingTalk, Feishu, WeCom, or generic JSON hooks."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    title = "跌倒监测报警确认"
    lines = [
        f"时间: {now_str}",
        f"设备: {event.get('device_id', 'fusion-1')}",
        f"状态: {event.get('state', 'alarm')} ({event.get('reason', '')})",
        f"动作: {event.get('action', 'fall')} | 人体: {event.get('human', 1)}",
        f"雷达: rng={event.get('rng', 0)} m, vel={event.get('vel', 0)} m/s",
    ]
    if snapshot_name:
        lines.append(f"留证快照: {snapshot_name}")
    body_text = "\n".join(lines)

    lower = webhook_url.lower()
    if "dingtalk" in lower:
        return {
            "msgtype": "markdown",
            "markdown": {
                "title": title,
                "text": f"### {title}\n" + "\n".join(f"- {ln}" for ln in lines),
            },
        }
    if "feishu" in lower or "larksuite" in lower:
        return {
            "msg_type": "text",
            "content": {"text": f"[{title}]\n{body_text}"},
        }
    if "qyapi.weixin.qq.com" in lower:
        return {
            "msgtype": "text",
            "text": {"content": f"[{title}]\n{body_text}"},
        }
    return {
        "title": title,
        "text": body_text,
        "timestamp": now_str,
        "snapshot": snapshot_name,
        "event": dict(event),
    }


class AlertDispatcher:
    """Thread-safe, non-blocking dispatcher for Webhook notifications and local TTS."""

    def __init__(
        self,
        *,
        webhook_url: str = "",
        webhook_cooldown_s: float = 15.0,
        voice_enabled: bool = False,
        voice_cooldown_s: float = 12.0,
    ) -> None:
        self._lock = threading.Lock()
        self.webhook_url = webhook_url.strip()
        self.webhook_cooldown_s = max(1.0, float(webhook_cooldown_s))
        self.voice_enabled = bool(voice_enabled)
        self.voice_cooldown_s = max(2.0, float(voice_cooldown_s))

        self._last_webhook_s = -1e9
        self._last_voice_s = -1e9
        self._sent_count = 0
        self._error_count = 0
        self._last_error: str | None = None
        self._last_sent_at: str | None = None

        self._queue: queue.Queue[tuple[str, Any] | None] = queue.Queue(maxsize=32)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._run, name="alert-dispatcher", daemon=True)
        self._worker.start()

    def update_settings(
        self,
        *,
        webhook_url: str | None = None,
        webhook_cooldown_s: float | None = None,
        voice_enabled: bool | None = None,
        voice_cooldown_s: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if webhook_url is not None:
                self.webhook_url = str(webhook_url).strip()
            if webhook_cooldown_s is not None:
                self.webhook_cooldown_s = max(1.0, float(webhook_cooldown_s))
            if voice_enabled is not None:
                self.voice_enabled = bool(voice_enabled)
            if voice_cooldown_s is not None:
                self.voice_cooldown_s = max(2.0, float(voice_cooldown_s))
            return self.get_status_locked()

    def get_status_locked(self) -> dict[str, Any]:
        return {
            "webhook_configured": bool(self.webhook_url),
            "webhook_url": self.webhook_url,
            "webhook_cooldown_s": self.webhook_cooldown_s,
            "voice_enabled": self.voice_enabled,
            "voice_cooldown_s": self.voice_cooldown_s,
            "sent_count": self._sent_count,
            "error_count": self._error_count,
            "last_error": self._last_error,
            "last_sent_at": self._last_sent_at,
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self.get_status_locked()

    def notify_alarm(
        self,
        event: dict[str, Any],
        snapshot_name: str | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Queue webhook / TTS dispatch when an alarm event occurs."""
        if not force and event.get("state") != "alarm":
            return False

        now = time.monotonic()
        queued_any = False
        with self._lock:
            url = self.webhook_url
            if url and (force or (now - self._last_webhook_s) >= self.webhook_cooldown_s):
                self._last_webhook_s = now
                payload = build_webhook_payload(url, event, snapshot_name=snapshot_name)
                try:
                    self._queue.put_nowait(("webhook", (url, payload)))
                    queued_any = True
                except queue.Full:
                    pass

            if self.voice_enabled and (force or (now - self._last_voice_s) >= self.voice_cooldown_s):
                self._last_voice_s = now
                msg = "警告，检测到人员跌倒，请立即核查现场"
                try:
                    self._queue.put_nowait(("voice", msg))
                    queued_any = True
                except queue.Full:
                    pass
        return queued_any

    def _post_json(self, url: str, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            _ = resp.read()

    def _speak_windows(self, text: str) -> None:
        if os.name != "nt":
            return
        safe_text = text.replace("'", "")
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Speak('{safe_text}')"
        )
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            timeout=10,
            creationflags=creation_flags,
        )

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            kind, data = item
            if kind == "webhook":
                url, payload = data
                try:
                    self._post_json(url, payload)
                    with self._lock:
                        self._sent_count += 1
                        self._last_error = None
                        self._last_sent_at = datetime.now().strftime("%H:%M:%S")
                except Exception as exc:
                    with self._lock:
                        self._error_count += 1
                        self._last_error = str(exc)
            elif kind == "voice":
                try:
                    self._speak_windows(str(data))
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=2.0)
