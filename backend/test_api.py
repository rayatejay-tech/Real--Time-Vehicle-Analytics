"""Unit tests for the read-only FastAPI backend in backend/api.py."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import api
from computer_vision import live_frame_store
from computer_vision.live_frame_store import LiveFrameStore


class _FakeCursor:
    """Simple fake DB cursor returning scripted fetchone/fetchall results."""

    def __init__(self, one_results=None, all_results=None) -> None:
        self._one_results = list(one_results or [])
        self._all_results = list(all_results or [])
        self.executed: list[tuple[str, object]] = []

    def execute(self, query: str, params=None) -> None:
        self.executed.append((query, params))

    def fetchone(self):
        return self._one_results.pop(0)

    def fetchall(self):
        return self._all_results.pop(0)


class TestVehicleAnalyticsApi(unittest.TestCase):
    def test_health_ok(self) -> None:
        fake_cur = _FakeCursor(one_results=[(1,)])

        @contextmanager
        def _fake_db_cursor():
            yield fake_cur

        with patch.object(api, "_db_cursor", _fake_db_cursor):
            result = api.get_health()

        self.assertEqual(result, {"status": "ok", "database": "connected"})
        self.assertIn("SELECT 1", fake_cur.executed[0][0])

    def test_db_error_never_exposes_credentials(self) -> None:
        secret_user = "secret_db_user"
        secret_pw = "super_secret_pw_123"
        fake_cfg = api.DatabaseConfig(
            host="localhost",
            port=5432,
            dbname="vehicle_analytics",
            user=secret_user,
            password=secret_pw,
        )

        class _FakePsycopg:
            @staticmethod
            def connect(**_kwargs):
                raise RuntimeError(f"user={secret_user} password={secret_pw} connection failed")

        with (
            patch.object(api, "load_dotenv_if_present"),
            patch.object(api.DatabaseConfig, "from_env", return_value=fake_cfg),
            patch.object(api, "_import_psycopg", return_value=_FakePsycopg),
        ):
            with self.assertRaises(HTTPException) as ctx:
                api.get_health()

        self.assertEqual(ctx.exception.status_code, 503)
        detail = str(ctx.exception.detail)
        self.assertNotIn(secret_pw, detail)
        self.assertNotIn(secret_user, detail)
        self.assertNotIn("vehicle_analytics", detail)

    def test_summary_returns_counts_and_breakdowns(self) -> None:
        fake_cur = _FakeCursor(
            one_results=[(3, 34, 37)],
            all_results=[
                [("car", 33), ("bus", 3), ("truck", 1)],
                [("White", 14), ("Grey", 12), ("Blue", 8), ("Silver", 3)],
            ],
        )

        @contextmanager
        def _fake_db_cursor():
            yield fake_cur

        with tempfile.TemporaryDirectory() as tmpdir:
            store = LiveFrameStore(frame_dir=tmpdir)
            with (
                patch.object(api, "_db_cursor", _fake_db_cursor),
                patch.object(api, "_get_live_frame_store", return_value=store),
            ):
                summary = api.get_summary()

        self.assertEqual(summary["in_count"], 3)
        self.assertEqual(summary["out_count"], 34)
        self.assertEqual(summary["total_count"], 37)
        self.assertEqual(summary["by_class"], {"car": 33, "bus": 3, "truck": 1})
        self.assertEqual(summary["by_color"], {"White": 14, "Grey": 12, "Blue": 8, "Silver": 3})
        self.assertIsNone(summary["reset_at"])

    def test_summary_filters_by_reset_since_when_present(self) -> None:
        fake_cur = _FakeCursor(
            one_results=[(0, 2, 2)],
            all_results=[[("car", 2)], [("White", 2)]],
        )

        @contextmanager
        def _fake_db_cursor():
            yield fake_cur

        with tempfile.TemporaryDirectory() as tmpdir:
            store = LiveFrameStore(frame_dir=tmpdir)
            store.record_counter_reset("req123", "2026-12-03T18:20:00+00:00")
            with (
                patch.object(api, "_db_cursor", _fake_db_cursor),
                patch.object(api, "_get_live_frame_store", return_value=store),
            ):
                summary = api.get_summary()

        self.assertEqual(summary["total_count"], 2)
        self.assertEqual(summary["reset_at"], "2026-12-03T18:20:00+00:00")
        sql, params = fake_cur.executed[0]
        self.assertIn("WHERE timestamp >= %s", sql)
        self.assertEqual(params, ("2026-12-03T18:20:00+00:00",))

    def test_events_filters_and_iso_timestamp(self) -> None:
        ts = datetime(2026, 12, 3, 17, 10, 0, tzinfo=timezone.utc)
        fake_cur = _FakeCursor(
            all_results=[[(15, 42, "car", "Blue", ts, "IN")]]
        )

        @contextmanager
        def _fake_db_cursor():
            yield fake_cur

        with patch.object(api, "_db_cursor", _fake_db_cursor):
            payload = api.get_events(limit=25, direction="in", color="blue", label="car")

        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["limit"], 25)
        self.assertEqual(
            payload["events"][0],
            {
                "id": 15,
                "vehicle_id": 42,
                "vehicle_label": "car",
                "vehicle_color": "Blue",
                "timestamp": "2026-12-03T17:10:00+00:00",
                "direction": "IN",
            },
        )
        sql, params = fake_cur.executed[0]
        self.assertIn("ORDER BY timestamp DESC, id DESC", sql)
        self.assertIn("LIMIT %s", sql)
        self.assertEqual(params, ("IN", "blue", "car", 25))

    def test_events_invalid_direction_returns_400(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            api.get_events(limit=50, direction="LEFT", color=None, label=None)
        self.assertEqual(ctx.exception.status_code, 400)


class TestLiveVideoStreamEndpoints(unittest.TestCase):
    def test_frame_store_retries_transient_windows_file_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "status.json"
            target.write_bytes(b"old")
            real_replace = live_frame_store.os.replace
            lock_until = time.monotonic() + 0.06

            def _replace_after_lock_releases(source, destination) -> None:
                if time.monotonic() < lock_until:
                    raise PermissionError("file is temporarily locked")
                real_replace(source, destination)

            with patch.object(
                live_frame_store.os,
                "replace",
                side_effect=_replace_after_lock_releases,
            ):
                live_frame_store._atomic_write_bytes(target, b"new")

            self.assertEqual(target.read_bytes(), b"new")

    def test_frame_store_rejects_stale_and_stopped_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LiveFrameStore(frame_dir=tmpdir)
            self.assertFalse(store.read_status().live)

            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            store.mark_started()
            self.assertTrue(store.publish_frame(frame, frame_id=1, in_count=2, out_count=3))

            status, jpeg_bytes = store.read_latest_frame(stale_after_sec=5.0)
            self.assertTrue(status.live)
            self.assertEqual(status.frame_id, 1)
            self.assertEqual((status.width, status.height), (160, 120))
            self.assertEqual((status.in_count, status.out_count), (2, 3))
            self.assertIsNotNone(jpeg_bytes)
            assert jpeg_bytes is not None
            self.assertTrue(jpeg_bytes.startswith(b"\xff\xd8"))

            # Stale timeout forces live=False even before mark_stopped().
            raw = json.loads(store.status_path.read_text(encoding="utf-8"))
            raw["updated_at"] = time.time() - 10.0
            store.status_path.write_text(json.dumps(raw), encoding="utf-8")
            stale_status, stale_bytes = store.read_latest_frame(stale_after_sec=5.0)
            self.assertFalse(stale_status.live)
            self.assertIsNone(stale_bytes)

            # Explicit stop marks stream inactive.
            store.publish_frame(frame, frame_id=2)
            store.mark_stopped()
            stopped_status, stopped_bytes = store.read_latest_frame()
            self.assertFalse(stopped_status.active)
            self.assertFalse(stopped_status.live)
            self.assertIsNone(stopped_bytes)

    def test_video_status_and_stream_inactive_returns_503(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LiveFrameStore(frame_dir=tmpdir)
            with patch.object(api, "_get_live_frame_store", return_value=store):
                status = api.get_video_status()
                self.assertFalse(status["live"])
                with self.assertRaises(HTTPException) as ctx:
                    asyncio.run(api.stream_live_video())
                self.assertEqual(ctx.exception.status_code, 503)

    def test_video_stream_returns_mjpeg_chunks_and_stops_on_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LiveFrameStore(frame_dir=tmpdir)
            frame = np.full((120, 160, 3), (0, 200, 0), dtype=np.uint8)
            store.publish_frame(frame, frame_id=1)

            with patch.object(api, "_get_live_frame_store", return_value=store):
                resp = asyncio.run(api.stream_live_video())
                self.assertEqual(resp.media_type, "multipart/x-mixed-replace; boundary=frame")

            async def _collect_until_stop() -> list[bytes]:
                gen = api._mjpeg_frame_generator(
                    store=store,
                    initial_frame_id=1,
                    initial_jpeg=store.read_latest_frame()[1] or b"",
                    poll_interval_sec=0.01,
                    max_frames=3,
                )
                chunks: list[bytes] = []
                chunks.append(await anext(gen))
                store.publish_frame(frame, frame_id=2)
                chunks.append(await anext(gen))
                store.mark_stopped()
                async for rest in gen:
                    chunks.append(rest)
                return chunks

            chunks = asyncio.run(_collect_until_stop())
            self.assertEqual(len(chunks), 2)
            for chunk in chunks:
                self.assertIn(b"--frame\r\nContent-Type: image/jpeg\r\n", chunk)
                self.assertIn(b"\xff\xd8", chunk)

    def test_frame_store_reset_request_consumed_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LiveFrameStore(frame_dir=tmpdir)
            req_id = store.request_counter_reset("reset-abc")
            self.assertEqual(req_id, "reset-abc")
            self.assertEqual(store.consume_reset_request(), "reset-abc")
            # Second read must not re-trigger.
            self.assertIsNone(store.consume_reset_request("reset-abc"))

    def test_reset_counters_returns_409_when_analytics_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LiveFrameStore(frame_dir=tmpdir)
            with patch.object(api, "_get_live_frame_store", return_value=store):
                with self.assertRaises(HTTPException) as ctx:
                    asyncio.run(api.reset_counters())
            self.assertEqual(ctx.exception.status_code, 409)

    def test_reset_counters_acknowledges_when_analytics_processes_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LiveFrameStore(frame_dir=tmpdir)
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            store.publish_frame(frame, frame_id=5, in_count=2, out_count=4)

            async def _run_reset_and_ack() -> dict:
                async def _simulate_analytics() -> None:
                    for _ in range(30):
                        req = store.consume_reset_request()
                        if req is not None:
                            store.record_counter_reset(req, "2026-12-03T18:25:00+00:00")
                            return
                        await asyncio.sleep(0.01)

                with patch.object(api, "_get_live_frame_store", return_value=store):
                    ack_task = asyncio.create_task(_simulate_analytics())
                    resp = await api.reset_counters()
                    await ack_task
                    return resp

            payload = asyncio.run(_run_reset_and_ack())
            self.assertEqual(payload["status"], "reset")
            self.assertEqual(payload["in_count"], 0)
            self.assertEqual(payload["out_count"], 0)
            self.assertEqual(payload["total_count"], 0)
            self.assertEqual(payload["reset_at"], "2026-12-03T18:25:00+00:00")


if __name__ == "__main__":
    unittest.main()
