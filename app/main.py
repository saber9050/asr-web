"""FastAPI 入口：登录鉴权、分片上传、任务查询、字幕导出。"""

import shutil
import threading
import time
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from . import auth, config, errlog, subtitles, uploads
from .asr_client import is_ready
from .jobs import store
from .punc_client import available as punc_available
from .spk_client import available as speaker_available

app = FastAPI(title="视频转文字服务")

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_STATIC_LOGIN = Path(__file__).resolve().parent / "static" / "login.html"

# 不需要登录的路径：登录页、登录接口、健康检查（供容器健康检查使用）
_PUBLIC_PATHS = {"/login", "/api/login", "/api/health", "/favicon.ico"}

_fail_lock = threading.Lock()
_login_fails = {}
MAX_FAILS = 5
FAIL_WINDOW = 300


def _rate_wait(ip: str) -> int:
    now = time.time()
    with _fail_lock:
        entry = _login_fails.get(ip)
        if not entry:
            return 0
        count, first = entry
        if now - first > FAIL_WINDOW:
            _login_fails.pop(ip, None)
            return 0
        if count < MAX_FAILS:
            return 0
        return max(int(FAIL_WINDOW - (now - first)) + 1, 1)


def _record_fail(ip: str) -> None:
    now = time.time()
    with _fail_lock:
        count, first = _login_fails.get(ip, (0, now))
        if now - first > FAIL_WINDOW:
            count, first = 0, now
        _login_fails[ip] = (count + 1, first)


def _clear_fails(ip: str) -> None:
    with _fail_lock:
        _login_fails.pop(ip, None)


@app.middleware("http")
async def require_login(request: Request, call_next):
    path = request.url.path
    if path in _PUBLIC_PATHS:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    token = request.cookies.get(config.AUTH_COOKIE)
    username = auth.touch_session(token)
    if not username:
        if path.startswith("/api/"):
            return JSONResponse({"detail": "未登录或会话已过期"}, status_code=401)
        return RedirectResponse(url="/login", status_code=302)

    request.state.username = username
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    if token:
        # 滑动续期：有操作就顺延空闲过期时间
        response.set_cookie(
            config.AUTH_COOKIE, token, max_age=auth.idle_ms() // 1000,
            httponly=True, samesite="lax", path="/",
        )
    return response


class LoginPayload(BaseModel):
    username: str
    password: str


@app.get("/login", response_class=HTMLResponse)
def login_page():
    return HTMLResponse(
        content=_STATIC_LOGIN.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/login")
def login(payload: LoginPayload, request: Request):
    ip = request.client.host if request.client else "unknown"
    wait = _rate_wait(ip)
    if wait:
        raise HTTPException(status_code=429, detail="尝试次数过多，请 %d 秒后再试" % wait)

    account = auth.load_account()
    if not account:
        raise HTTPException(
            status_code=503,
            detail="尚未设置登录密码，请在服务器执行：docker exec -it asr-web /opt/venv/bin/python -m app.auth set-password",
        )
    if not auth.check_password(payload.username, payload.password):
        _record_fail(ip)
        raise HTTPException(status_code=401, detail="账号或密码不正确")

    _clear_fails(ip)
    auth.purge_expired_sessions()
    token = auth.create_session(account["username"])
    resp = JSONResponse({"ok": True, "username": account["username"]})
    resp.set_cookie(
        config.AUTH_COOKIE, token, max_age=auth.idle_ms() // 1000,
        httponly=True, samesite="lax", path="/",
    )
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/api/logout")
def logout(request: Request):
    auth.destroy_session(request.cookies.get(config.AUTH_COOKIE))
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(config.AUTH_COOKIE, path="/")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/session")
def session_info(request: Request):
    return {"username": getattr(request.state, "username", "")}


@app.exception_handler(Exception)
async def on_unhandled_error(request: Request, exc: Exception):
    errlog.log_error(
        "web", "未处理异常 %s %s：%s" % (request.method, request.url.path, exc), exc
    )
    return JSONResponse(status_code=500, content={"detail": "服务内部错误，详见错误日志"})


@app.get("/", response_class=HTMLResponse)
def index():
    # 页面内嵌脚本，禁止浏览器缓存，避免部署后仍加载旧版页面
    return HTMLResponse(
        content=_STATIC_INDEX.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
    )


@app.get("/api/health")
def health():
    """容器健康检查专用：未登录只暴露总体状态，不泄露运行细节。"""
    return {"status": "ok" if is_ready() else "degraded"}


@app.get("/api/health/detail")
def health_detail():
    """登录后可见的详细状态。"""
    alive = is_ready()
    try:
        free_gb = round(shutil.disk_usage(config.DATA_DIR).free / 1024 ** 3, 1)
    except OSError:
        free_gb = None
    return {
        "status": "ok" if alive else "degraded",
        "funasr": "up" if alive else "down",
        "punc": "up" if punc_available() else "down",
        "speaker": "up" if speaker_available() else "down",
        "running_jobs": store.running_count(),
        "max_upload_mb": config.MAX_UPLOAD_MB,
        "upload_chunk_mb": config.UPLOAD_CHUNK_MB,
        "retention_days": config.RETENTION_DAYS,
        "disk_free_gb": free_gb,
    }


class UploadInit(BaseModel):
    filename: str
    size: int = 0


def _upload_error(exc: uploads.UploadError) -> HTTPException:
    detail = str(exc)
    if isinstance(exc, uploads.UploadOffsetMismatch):
        return HTTPException(status_code=exc.status, detail={"message": detail, "offset": exc.offset})
    return HTTPException(status_code=exc.status, detail=detail)


@app.post("/api/uploads")
def init_upload(payload: UploadInit):
    try:
        return uploads.init(payload.filename, payload.size)
    except uploads.UploadError as exc:
        if isinstance(exc, uploads.UploadTooLarge):
            errlog.log_error("upload", "拒绝超限文件《%s》%sMB" % (payload.filename, payload.size // 1024 // 1024))
        raise _upload_error(exc) from exc

@app.get("/api/uploads/{upload_id}")
def upload_status(upload_id: str):
    meta = uploads.status(upload_id)
    if not meta:
        raise HTTPException(status_code=404, detail="上传会话不存在或已过期")
    return meta


@app.put("/api/uploads/{upload_id}")
async def upload_chunk(upload_id: str, request: Request, offset: int = 0):
    try:
        return await uploads.append(upload_id, offset, request.stream())
    except uploads.UploadError as exc:
        raise _upload_error(exc) from exc
    except OSError as exc:
        errlog.log_error("upload", "写入上传分片失败 %s：%s" % (upload_id, exc), exc)
        raise HTTPException(status_code=500, detail="写入上传分片失败") from exc


@app.post("/api/uploads/{upload_id}/complete")
def upload_complete(upload_id: str):
    try:
        path, filename, size = uploads.complete(upload_id)
    except uploads.UploadError as exc:
        raise _upload_error(exc) from exc
    job_id = store.create(filename, size, path)
    return {"job_id": job_id}


@app.delete("/api/uploads/{upload_id}")
def upload_abort(upload_id: str):
    try:
        uploads.discard(upload_id)
    except uploads.UploadError as exc:
        raise _upload_error(exc) from exc
    return {"ok": True}


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": store.list()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if not store.delete(job_id):
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"ok": True}


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    if not is_ready():
        raise HTTPException(status_code=409, detail="识别服务正在恢复中，请稍后再试")
    job = store.retry(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job is False:
        raise HTTPException(status_code=409, detail="源文件已清理，请重新上传")
    return job


def _finished_result(job_id: str):
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")
    return job


@app.get("/api/jobs/{job_id}/srt")
def download_srt(job_id: str):
    job = _finished_result(job_id)
    content = subtitles.to_srt(job["result"])
    name = subtitles.safe_filename(job["filename"]) + ".srt"
    return Response(
        content=content.encode("utf-8"),
        media_type="application/x-subrip; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"},
    )


@app.get("/api/jobs/{job_id}/txt")
def download_txt(job_id: str):
    job = _finished_result(job_id)
    content = subtitles.to_txt(job["result"])
    name = subtitles.safe_filename(job["filename"]) + ".txt"
    return Response(
        content=content.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"},
    )
