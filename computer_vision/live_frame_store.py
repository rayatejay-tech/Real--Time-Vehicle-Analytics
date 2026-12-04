"""Shared latest-frame JPEG store for low-latency live video streaming on Windows."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIVE_FRAME_DIR = PROJECT_ROOT / "outputs" / "live_stream"
DEFAULT_STALE_AFTER_SEC = 5.0


@dataclass(frozen=True)
class LiveStreamStatus:
    """Snapshot of the live YOLO analytics video stream state."""

    active: bool
    live: bool
    frame_id: int
    slot: int
    updated_at: float
    age_sec: float | None
    width: int
    height: int
    in_count: int
    out_count: int
    last_reset_id: str | None = None
    reset_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize stream status for JSON API responses."""
        return {
            "active": self.active,
            "live": self.live,
            "frame_id": self.frame_id,
            "updated_at": self.updated_at if self.updated_at > 0 else None,
            "age_sec": round(self.age_sec, 3) if self.age_sec is not None else None,
            "width": self.width,
            "height": self.height,
            "in_count": self.in_count,
            "out_count": self.out_count,
            "last_reset_id": self.last_reset_id,
            "reset_at": self.reset_at,
        }


def resolve_live_frame_dir(frame_dir: str | Path | None = None) -> Path:
    """Resolve the shared live frame directory from argument, env var, or default."""
    if frame_dir is not None:
        return Path(frame_dir)
    env_dir = os.environ.get("LIVE_FRAME_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return DEFAULT_LIVE_FRAME_DIR


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes to a temp file and atomically replace target_path (Windows-safe)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.{uuid4().hex}.tmp")
    tmp_path.write_bytes(data)
    for attempt in range(10):
        try:
            os.replace(tmp_path, target_path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(min(0.01 * (2**attempt), 0.2))


class LiveFrameStore:
    """Publishes and reads the latest annotated JPEG frame using ping-pong slots."""

    def __init__(
        self,
        frame_dir: str | Path | None = None,
        jpeg_quality: int = 80,
    ) -> None:
        self.frame_dir = resolve_live_frame_dir(frame_dir)
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))
        self.status_path = self.frame_dir / "status.json"
        self.reset_request_path = self.frame_dir / "reset_request.json"
        self.reset_state_path = self.frame_dir / "reset_state.json"
        self._last_reset_id: str | None = None
        self._reset_at: str | None = None

    def _slot_path(self, slot: int) -> Path:
        return self.frame_dir / f"frame_{slot % 2}.jpg"

    def _write_status(self, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        _atomic_write_bytes(self.status_path, encoded)

    def _read_json_safe(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        for attempt in range(3):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else None
            except (PermissionError, json.JSONDecodeError, OSError):
                if attempt == 2:
                    return None
                time.sleep(0.002)
        return None

    def _remove_file_safe(self, path: Path) -> None:
        for attempt in range(3):
            try:
                path.unlink(missing_ok=True)
                return
            except PermissionError:
                if attempt == 2:
                    return
                time.sleep(0.002)
            except OSError:
                return

    def mark_started(self) -> None:
        """Reset status at analytics startup while waiting for the first frame."""
        existing_reset = self._read_json_safe(self.reset_state_path)
        if existing_reset:
            self._last_reset_id = existing_reset.get("reset_id")
            self._reset_at = existing_reset.get("reset_at")
        self._remove_file_safe(self.reset_request_path)
        self._write_status(
            {
                "active": True,
                "frame_id": 0,
                "slot": 0,
                "updated_at": time.time(),
                "width": 0,
                "height": 0,
                "in_count": 0,
                "out_count": 0,
                "last_reset_id": self._last_reset_id,
                "reset_at": self._reset_at,
            }
        )

    def publish_frame(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        in_count: int = 0,
        out_count: int = 0,
    ) -> bool:
        """Encode an annotated BGR frame as JPEG and publish it to the inactive slot."""
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return False

        ok, buf = cv2.imencode(
            ".jpg",
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return False

        slot = int(frame_id) % 2
        self._slot_path(slot).parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(self._slot_path(slot), buf.tobytes())

        height, width = frame_bgr.shape[:2]
        self._write_status(
            {
                "active": True,
                "frame_id": int(frame_id),
                "slot": slot,
                "updated_at": time.time(),
                "width": int(width),
                "height": int(height),
                "in_count": int(in_count),
                "out_count": int(out_count),
                "last_reset_id": self._last_reset_id,
                "reset_at": self._reset_at,
            }
        )
        return True

    def mark_stopped(self) -> None:
        """Mark the live stream inactive when analytics stops."""
        existing = self.read_status(stale_after_sec=DEFAULT_STALE_AFTER_SEC)
        self._write_status(
            {
                "active": False,
                "frame_id": existing.frame_id,
                "slot": existing.slot,
                "updated_at": time.time(),
                "width": existing.width,
                "height": existing.height,
                "in_count": existing.in_count,
                "out_count": existing.out_count,
                "last_reset_id": existing.last_reset_id or self._last_reset_id,
                "reset_at": existing.reset_at or self._reset_at,
            }
        )

    def request_counter_reset(self, request_id: str | None = None) -> str:
        """Write an atomic counter reset request for the live analytics process."""
        req_id = request_id or uuid4().hex
        payload = {
            "request_id": req_id,
            "requested_at": time.time(),
        }
        _atomic_write_bytes(self.reset_request_path, json.dumps(payload).encode("utf-8"))
        return req_id

    def consume_reset_request(self, last_processed_id: str | None = None) -> str | None:
        """Consume and return a pending reset request ID at most once."""
        raw = self._read_json_safe(self.reset_request_path)
        if not raw:
            return None
        self._remove_file_safe(self.reset_request_path)
        req_id = raw.get("request_id")
        if not isinstance(req_id, str) or not req_id.strip():
            return None
        if req_id == last_processed_id or req_id == self._last_reset_id:
            return None
        return req_id

    def record_counter_reset(self, request_id: str, reset_at: str) -> None:
        """Persist the acknowledged reset timestamp and update status.json immediately."""
        self._last_reset_id = request_id
        self._reset_at = reset_at
        _atomic_write_bytes(
            self.reset_state_path,
            json.dumps({"reset_id": request_id, "reset_at": reset_at}).encode("utf-8"),
        )
        existing = self.read_status(stale_after_sec=DEFAULT_STALE_AFTER_SEC)
        self._write_status(
            {
                "active": existing.active,
                "frame_id": existing.frame_id,
                "slot": existing.slot,
                "updated_at": time.time(),
                "width": existing.width,
                "height": existing.height,
                "in_count": 0,
                "out_count": 0,
                "last_reset_id": request_id,
                "reset_at": reset_at,
            }
        )

    def read_reset_since(self) -> str | None:
        """Return the ISO 8601 timestamp of the most recent reset, if any."""
        raw = self._read_json_safe(self.reset_state_path)
        if not raw:
            return None
        val = raw.get("reset_at")
        return str(val) if isinstance(val, str) and val.strip() else None

    def read_status(self, stale_after_sec: float = DEFAULT_STALE_AFTER_SEC) -> LiveStreamStatus:
        """Read current stream metadata and determine whether a fresh live frame exists."""
        raw = self._read_json_safe(self.status_path)
        if raw is None:
            return LiveStreamStatus(
                active=False,
                live=False,
                frame_id=0,
                slot=0,
                updated_at=0.0,
                age_sec=None,
                width=0,
                height=0,
                in_count=0,
                out_count=0,
            )

        active = bool(raw.get("active", False))
        frame_id = int(raw.get("frame_id", 0))
        slot = int(raw.get("slot", 0))
        updated_at = float(raw.get("updated_at", 0.0))
        age_sec = max(0.0, time.time() - updated_at) if updated_at > 0 else None
        is_fresh = age_sec is not None and age_sec <= stale_after_sec
        live = active and frame_id > 0 and is_fresh and self._slot_path(slot).is_file()

        return LiveStreamStatus(
            active=active,
            live=live,
            frame_id=frame_id,
            slot=slot,
            updated_at=updated_at,
            age_sec=age_sec,
            width=int(raw.get("width", 0)),
            height=int(raw.get("height", 0)),
            in_count=int(raw.get("in_count", 0)),
            out_count=int(raw.get("out_count", 0)),
            last_reset_id=raw.get("last_reset_id"),
            reset_at=raw.get("reset_at"),
        )

    def read_latest_frame(
        self,
        stale_after_sec: float = DEFAULT_STALE_AFTER_SEC,
    ) -> tuple[LiveStreamStatus, bytes | None]:
        """Return (LiveStreamStatus, jpeg_bytes) if live and fresh, else (status, None)."""
        status = self.read_status(stale_after_sec=stale_after_sec)
        if not status.live:
            return status, None

        slot_file = self._slot_path(status.slot)
        for attempt in range(3):
            try:
                return status, slot_file.read_bytes()
            except (PermissionError, FileNotFoundError, OSError):
                if attempt == 2:
                    return status, None
                time.sleep(0.002)
        return status, None
