"""任务存储：SQLite 持久化 + 线程池串行转写 + 到期清理。

数据布局（挂在宿主机 ./data）：
  /data/uploads/<job_id>/<原文件名>   上传的源文件（到期只删它，任务记录与字幕保留）
  /data/work/<job_id>/audio.wav       转写用中间音频，任务结束即删
  /data/tmp/uploads/                  分片上传会话
  /data/jobs.db                       任务与字幕结果
"""

import datetime
import json
import os
import shutil
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, errlog, transcriber


class JobCancelled(Exception):
    pass


def _now_ms() -> int:
    return int(time.time() * 1000)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    size INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT 'queued',
    progress INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    error TEXT,
    result TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER,
    elapsed_ms INTEGER,
    video_path TEXT,
    wav_path TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    files_deleted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);
"""


def _safe_name(filename: str) -> str:
    name = os.path.basename(filename or "upload").replace(os.sep, "_").strip()
    if not name:
        name = "upload"
    stem, ext = os.path.splitext(name)
    return (stem[:100] or "upload") + ext[:16]


class JobStore:
    def __init__(self):
        os.makedirs(config.DATA_DIR, exist_ok=True)
        os.makedirs(os.path.join(config.DATA_DIR, "uploads"), exist_ok=True)
        os.makedirs(config.WORK_DIR, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(config.JOBS_DB, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
        self._executor = ThreadPoolExecutor(
            max_workers=max(config.MAX_CONCURRENCY, 1), thread_name_prefix="asr-worker"
        )
        self._recover()
        threading.Thread(target=self._cleanup_loop, daemon=True, name="job-cleanup").start()

    # ---------- 对外接口 ----------
    def create(self, filename: str, size: int, upload_path: str) -> str:
        job_id = uuid.uuid4().hex[:12]
        job_dir = Path(config.DATA_DIR) / "uploads" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        target = job_dir / _safe_name(filename)
        os.replace(upload_path, target)

        work_dir = Path(config.WORK_DIR) / job_id
        work_dir.mkdir(parents=True, exist_ok=True)

        now = _now_ms()
        with self._lock:
            self._db.execute(
                "INSERT INTO jobs (id, filename, size, status, stage, progress, message, "
                "created_at, updated_at, video_path, wav_path) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id, filename, int(size or 0), "queued", "queued", 0, "排队中",
                    now, now, str(target), str(work_dir / "audio.wav"),
                ),
            )
            self._db.commit()
        self._executor.submit(self._run, job_id)
        return job_id

    def list(self):
        with self._lock:
            rows = self._db.execute(
                "SELECT id, filename, size, status, stage, progress, message, error, "
                "created_at, updated_at, started_at, finished_at, elapsed_ms, files_deleted, "
                "(result IS NOT NULL) AS has_result FROM jobs ORDER BY created_at DESC"
            ).fetchall()
        return [self._public(row, with_result=False) for row in rows]

    def get(self, job_id: str):
        row = self._row(job_id)
        return self._public(row, with_result=True) if row else None

    def delete(self, job_id: str) -> bool:
        with self._lock:
            row = self._row(job_id)
            if not row:
                return False
            self._db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            self._db.commit()
        self._remove_files(row, include_video=True)
        return True

    def cancel(self, job_id: str):
        with self._lock:
            row = self._row(job_id)
            if not row:
                return None
            if row["status"] in ("done", "error", "canceled"):
                return self._public(row, with_result=True)
            if row["status"] == "queued":
                self._db.execute(
                    "UPDATE jobs SET status='canceled', stage='done', message='已取消', "
                    "cancel_requested=1, updated_at=? WHERE id=?",
                    (_now_ms(), job_id),
                )
            else:
                self._db.execute(
                    "UPDATE jobs SET cancel_requested=1, updated_at=? WHERE id=?", (_now_ms(), job_id)
                )
            self._db.commit()
            row = self._row(job_id)
        return self._public(row, with_result=True)

    def retry(self, job_id: str):
        """重新排队失败/取消的任务。返回 None=任务不存在，False=源文件已清理。"""
        with self._lock:
            row = self._row(job_id)
            if not row:
                return None
            if row["status"] not in ("error", "canceled"):
                return self._public(row, with_result=True)
            video = row["video_path"]
            if not video or not os.path.exists(video):
                self._db.execute(
                    "UPDATE jobs SET files_deleted=1, updated_at=? WHERE id=?", (_now_ms(), job_id)
                )
                self._db.commit()
                return False
            work_dir = Path(config.WORK_DIR) / job_id
            work_dir.mkdir(parents=True, exist_ok=True)
            self._db.execute(
                "UPDATE jobs SET status='queued', stage='queued', progress=0, message='排队中', "
                "error=NULL, result=NULL, started_at=NULL, finished_at=NULL, elapsed_ms=NULL, "
                "cancel_requested=0, updated_at=?, wav_path=? WHERE id=?",
                (_now_ms(), str(work_dir / "audio.wav"), job_id),
            )
            self._db.commit()
        self._executor.submit(self._run, job_id)
        row = self._row(job_id)
        return self._public(row, with_result=True)

    def running_count(self) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','processing')"
            ).fetchone()
        return int(row["n"])

    # ---------- 内部 ----------
    def _row(self, job_id: str):
        with self._lock:
            return self._db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def _public(self, row, with_result: bool):
        if row is None:
            return None
        keys = row.keys()
        data = {
            "id": row["id"],
            "filename": row["filename"],
            "size": row["size"],
            "status": row["status"],
            "stage": row["stage"],
            "progress": row["progress"],
            "message": row["message"],
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "elapsed_ms": row["elapsed_ms"],
            "files_deleted": bool(row["files_deleted"]),
            "has_result": bool(row["has_result"]) if "has_result" in keys else bool(row["result"]),
        }
        if with_result:
            result = None
            if row["result"]:
                try:
                    result = json.loads(row["result"])
                except ValueError:
                    result = None
            data["result"] = result
            data["has_result"] = bool(result)
        return data

    def _update(self, job_id: str, **fields):
        if not fields:
            return
        fields["updated_at"] = _now_ms()
        cols = ", ".join("%s=?" % key for key in fields)
        values = list(fields.values()) + [job_id]
        with self._lock:
            self._db.execute("UPDATE jobs SET %s WHERE id=?" % cols, values)
            self._db.commit()

    def _check_cancel(self, job_id: str):
        with self._lock:
            row = self._row(job_id)
        if not row or row["cancel_requested"]:
            raise JobCancelled()

    def _run(self, job_id: str):
        row = self._row(job_id)
        if not row:
            return
        if row["cancel_requested"]:
            self._update(job_id, status="canceled", stage="done", message="已取消")
            return

        started = _now_ms()
        self._update(
            job_id, status="processing", stage="extracting", progress=5,
            message="抽取音频中", started_at=started,
        )
        try:
            video_path, wav_path = row["video_path"], row["wav_path"]
            transcriber.extract_audio(video_path, wav_path)
            self._check_cancel(job_id)

            duration_ms = transcriber.probe_duration_ms(wav_path)
            self._update(job_id, stage="transcribing", progress=20, message="语音识别中")

            last = {"p": -1}

            def on_progress(fraction: float):
                pct = 20 + int(max(0.0, min(1.0, fraction)) * 70)
                if pct != last["p"]:
                    last["p"] = pct
                    self._update(job_id, progress=pct)

            def on_stage(stage: str, message: str, progress: int):
                self._update(job_id, stage=stage, message=message, progress=progress)

            result = transcriber.transcribe_wav(
                wav_path, row["filename"], duration_ms,
                on_progress=on_progress, on_stage=on_stage,
            )
            self._check_cancel(job_id)

            elapsed = _now_ms() - started
            result["elapsed_ms"] = elapsed
            result["rtf"] = round(elapsed / duration_ms, 3) if duration_ms else None
            self._update(
                job_id, status="done", stage="done", progress=100, message="完成",
                result=json.dumps(result, ensure_ascii=False), finished_at=_now_ms(),
                elapsed_ms=elapsed,
            )
        except JobCancelled:
            self._update(job_id, status="canceled", stage="done", message="已取消", finished_at=_now_ms())
        except Exception as exc:  # noqa: BLE001 - 错误信息直接回显给前端
            errlog.log_error(
                "job", "任务失败 %s《%s》%s" % (job_id, row["filename"], exc), exc
            )
            self._update(
                job_id, status="error", stage="done", error=str(exc),
                message="失败", finished_at=_now_ms(),
            )
        finally:
            # 中间音频用完即删，源文件按保留策略处理
            shutil.rmtree(Path(config.WORK_DIR) / job_id, ignore_errors=True)

    def _remove_files(self, row, include_video: bool):
        job_id = row["id"]
        if include_video:
            video = row["video_path"]
            if video:
                try:
                    os.remove(video)
                except OSError:
                    pass
                shutil.rmtree(Path(video).parent, ignore_errors=True)
        shutil.rmtree(Path(config.WORK_DIR) / job_id, ignore_errors=True)

    def _recover(self):
        """启动时：中断的任务标为失败（可重试），清理残留的中间音频。"""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, video_path FROM jobs WHERE status IN ('queued','processing')"
            ).fetchall()
            for row in rows:
                self._db.execute(
                    "UPDATE jobs SET status='error', stage='done', message='已中断', "
                    "error='服务重启导致任务中断，可点重试', progress=0, updated_at=? WHERE id=?",
                    (_now_ms(), row["id"]),
                )
            self._db.commit()
            if rows:
                print("[jobs] 恢复：%d 个未完成任务已标记为已中断" % len(rows), flush=True)
        work_root = Path(config.WORK_DIR)
        if work_root.exists():
            for entry in work_root.iterdir():
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
        # 源文件已经不存在的记录，标记为已清理
        with self._lock:
            for row in self._db.execute(
                "SELECT id, video_path FROM jobs WHERE files_deleted=0"
            ).fetchall():
                if not row["video_path"] or not os.path.exists(row["video_path"]):
                    self._db.execute(
                        "UPDATE jobs SET files_deleted=1 WHERE id=?", (row["id"],)
                    )
            self._db.commit()

    def _cleanup_loop(self):
        while True:
            self._sleep_until(self._next_cleanup_ts())
            while True:
                try:
                    self._purge_expired()
                    self._enforce_watermark()
                    print(
                        "[cleanup] %s 定时清理完成" % time.strftime("%Y-%m-%d %H:%M:%S"),
                        flush=True,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    errlog.log_error("cleanup", "定时清理失败，5 分钟后重试：%s" % exc, exc)
                    time.sleep(300)

    @staticmethod
    def _cleanup_time():
        raw = (config.CLEANUP_AT or "03:30").strip()
        try:
            hour, minute = raw.split(":")
            return int(hour), int(minute)
        except (ValueError, AttributeError):
            return 3, 30

    def _next_cleanup_ts(self) -> float:
        hour, minute = self._cleanup_time()
        now = datetime.datetime.now()
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now:
            target += datetime.timedelta(days=1)
        return target.timestamp()

    @staticmethod
    def _sleep_until(ts: float):
        while True:
            remain = ts - time.time()
            if remain <= 0:
                return
            time.sleep(min(remain, 300))

    def _purge_expired(self):
        deadline = _now_ms() - max(config.RETENTION_DAYS, 1) * 86400 * 1000
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM jobs WHERE files_deleted=0 AND created_at < ? "
                "AND status IN ('done','error','canceled') ORDER BY created_at",
                (deadline,),
            ).fetchall()
        for row in rows:
            self._remove_files(row, include_video=True)
            with self._lock:
                self._db.execute(
                    "UPDATE jobs SET files_deleted=1, updated_at=? WHERE id=?",
                    (_now_ms(), row["id"]),
                )
                self._db.commit()
            print(
                "[cleanup] 到期清理源文件 %s《%s》%dMB"
                % (row["id"], row["filename"], row["size"] // 1024 // 1024),
                flush=True,
            )

    def _enforce_watermark(self):
        watermark = max(config.DISK_WATERMARK_GB, 0) * 1024 * 1024 * 1024
        if watermark <= 0:
            return
        try:
            free = shutil.disk_usage(config.DATA_DIR).free
        except OSError:
            return
        if free >= watermark:
            return
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM jobs WHERE files_deleted=0 AND status IN ('done','error','canceled') "
                "ORDER BY created_at"
            ).fetchall()
        for row in rows:
            if free >= watermark:
                break
            self._remove_files(row, include_video=True)
            with self._lock:
                self._db.execute(
                    "UPDATE jobs SET files_deleted=1, updated_at=? WHERE id=?",
                    (_now_ms(), row["id"]),
                )
                self._db.commit()
            print(
                "[cleanup] 磁盘水位不足，清理最旧源文件 %s《%s》%dMB"
                % (row["id"], row["filename"], row["size"] // 1024 // 1024),
                flush=True,
            )
            try:
                free = shutil.disk_usage(config.DATA_DIR).free
            except OSError:
                break


store = JobStore()
