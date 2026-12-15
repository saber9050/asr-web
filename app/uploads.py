"""分片上传会话：边收边写、支持断点续传。

上传流程（前端按此顺序调用）：
  POST /api/uploads              {filename, size}   -> {id, offset}
  PUT  /api/uploads/{id}?offset= 原始字节流          -> {offset}   可重复调用，每次带上已接收偏移
  POST /api/uploads/{id}/complete                   -> {job_id}
  DELETE /api/uploads/{id}                          丢弃会话

这样整文件只落一次盘（不像 multipart 那样先写临时文件再复制），
中断后从服务端记录的 offset 继续，不用从头重传。
"""

import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

from . import config


class UploadError(Exception):
    status = 400


class UploadNotFound(UploadError):
    status = 404


class UploadOffsetMismatch(UploadError):
    status = 409

    def __init__(self, offset: int):
        super().__init__("上传偏移不一致，服务端已接收 %d 字节" % offset)
        self.offset = offset


class UploadTooLarge(UploadError):
    status = 413


class UploadUnsupported(UploadError):
    status = 415


class UploadSpaceShort(UploadError):
    status = 507


class UploadBusy(UploadError):
    status = 429


_meta_lock = threading.Lock()
_busy = set()
_started = False


def _now_ms() -> int:
    return int(time.time() * 1000)


def _dir() -> Path:
    return Path(config.UPLOAD_DIR)


def _meta_path(upload_id: str) -> Path:
    return _dir() / (upload_id + ".json")


def _data_path(upload_id: str) -> Path:
    return _dir() / (upload_id + ".part")


def _read(upload_id: str):
    if not upload_id.isalnum():
        return None
    path = _meta_path(upload_id)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write(meta: dict) -> None:
    path = _meta_path(meta["id"])
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    os.replace(tmp, path)


def _drop(upload_id: str) -> None:
    for path in (_meta_path(upload_id), _data_path(upload_id)):
        try:
            path.unlink()
        except OSError:
            pass


def _ensure_space(need: int) -> None:
    free = shutil.disk_usage(config.UPLOAD_DIR).free
    reserve = max(config.UPLOAD_RESERVE_MB, 0) * 1024 * 1024
    if free - need < reserve:
        raise UploadSpaceShort(
            "磁盘剩余空间不足：需要 %dMB，可用 %dMB"
            % (need // 1024 // 1024, max(free - reserve, 0) // 1024 // 1024)
        )


def _start_cleaner() -> None:
    global _started
    if _started:
        return
    _started = True

    def loop():
        ttl_ms = max(config.UPLOAD_IDLE_HOURS, 1) * 3600 * 1000
        while True:
            time.sleep(600)
            deadline = _now_ms() - ttl_ms
            try:
                entries = list(_dir().glob("*.json"))
            except OSError:
                continue
            for entry in entries:
                uid = entry.stem
                meta = _read(uid)
                if not meta or meta.get("updated_at", 0) < deadline:
                    with _meta_lock:
                        if uid in _busy:
                            continue
                        _drop(uid)
            # 会话元数据已丢失的 .part 残留
            try:
                orphans = list(_dir().glob("*.part"))
            except OSError:
                continue
            for entry in orphans:
                uid = entry.stem
                if _meta_path(uid).exists():
                    continue
                try:
                    if entry.stat().st_mtime * 1000 >= deadline:
                        continue
                except OSError:
                    continue
                with _meta_lock:
                    if uid in _busy:
                        continue
                    try:
                        entry.unlink()
                    except OSError:
                        pass

    threading.Thread(target=loop, daemon=True, name="upload-cleanup").start()


def init(filename: str, size: int) -> dict:
    filename = os.path.basename(filename or "upload")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in config.MEDIA_EXTS:
        raise UploadUnsupported(
            "不支持的文件类型%s，仅支持视频 / 音频文件" % (("：" + ext) if ext else "（无扩展名）")
        )
    size = int(size or 0)
    if size <= 0:
        raise UploadError("文件为空")
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    if limit > 0 and size > limit:
        raise UploadTooLarge("文件超过上限 %dMB" % config.MAX_UPLOAD_MB)

    _dir().mkdir(parents=True, exist_ok=True)
    _ensure_space(size)
    _start_cleaner()

    upload_id = uuid.uuid4().hex[:16]
    meta = {
        "id": upload_id,
        "filename": filename,
        "size": size,
        "offset": 0,
        "created_at": _now_ms(),
        "updated_at": _now_ms(),
    }
    with _meta_lock:
        _data_path(upload_id).touch()
        _write(meta)
    return {"id": upload_id, "filename": filename, "size": size, "offset": 0}


def status(upload_id: str):
    meta = _read(upload_id)
    if not meta:
        return None
    return {
        "id": meta["id"],
        "filename": meta["filename"],
        "size": meta["size"],
        "offset": meta["offset"],
    }


async def append(upload_id: str, offset: int, stream) -> dict:
    """把请求体的字节流追加到上传文件，返回最新 offset。"""
    meta = _read(upload_id)
    if not meta:
        raise UploadNotFound("上传会话不存在或已过期")

    with _meta_lock:
        if upload_id in _busy:
            raise UploadBusy("该上传正在写入，请稍后重试")
        if offset != meta["offset"]:
            raise UploadOffsetMismatch(meta["offset"])
        _busy.add(upload_id)

    chunk_limit = max(config.UPLOAD_MAX_CHUNK_MB, config.UPLOAD_CHUNK_MB) * 1024 * 1024
    path = _data_path(upload_id)
    try:
        with open(path, "ab") as fh:
            async for chunk in stream:
                if not chunk:
                    continue
                received = fh.tell()
                if received + len(chunk) > meta["size"]:
                    raise UploadTooLarge("收到的数据超过声明的文件大小")
                if len(chunk) > chunk_limit:
                    raise UploadTooLarge("单个分片超过上限 %dMB" % config.UPLOAD_MAX_CHUNK_MB)
                _ensure_space(len(chunk))
                fh.write(chunk)
                fh.flush()
            os.fsync(fh.fileno())
    finally:
        with _meta_lock:
            _busy.discard(upload_id)
            current = _read(upload_id)
            if current:
                try:
                    current["offset"] = path.stat().st_size
                except OSError:
                    current["offset"] = meta["offset"]
                current["updated_at"] = _now_ms()
                _write(current)
                offset = current["offset"]
            else:
                offset = meta["offset"]
    return {"id": upload_id, "offset": offset, "size": meta["size"]}


def complete(upload_id: str):
    """校验长度，返回 (分片文件路径, 文件名, 大小)，由调用方移动进任务目录。"""
    meta = _read(upload_id)
    if not meta:
        raise UploadNotFound("上传会话不存在或已过期")

    with _meta_lock:
        if upload_id in _busy:
            raise UploadBusy("该上传正在写入，请稍后重试")
        _busy.add(upload_id)
    try:
        path = _data_path(upload_id)
        actual = path.stat().st_size if path.exists() else 0
        if actual != meta["size"]:
            raise UploadError("上传未完成：已接收 %d / %d 字节" % (actual, meta["size"]))
        with _meta_lock:
            try:
                _meta_path(upload_id).unlink()
            except OSError:
                pass
        return str(path), meta["filename"], actual
    finally:
        with _meta_lock:
            _busy.discard(upload_id)


def discard(upload_id: str) -> None:
    with _meta_lock:
        if upload_id in _busy:
            raise UploadBusy("该上传正在写入，请稍后重试")
        _drop(upload_id)
