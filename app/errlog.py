"""按天归档的错误日志。

目录结构：<LOG_DIR>/<年>/<年-月>/<年-月-日>.log
只记录错误级事件：任务失败、识别崩溃、标点服务异常、Web 未捕获异常、守护重启。
"""

import datetime
import os
import sys
import threading
import traceback
from pathlib import Path

_lock = threading.Lock()
_handle = None
_day = None


def log_dir() -> str:
    return os.getenv("LOG_DIR", "/var/log/asr-web")


def _open(day: str) -> None:
    global _handle, _day
    base = Path(log_dir()) / day[:4] / day[:7]
    base.mkdir(parents=True, exist_ok=True)
    _handle = open(base / (day + ".log"), "a", encoding="utf-8")
    _day = day


def log_error(source: str, message: str, exc=None) -> None:
    now = datetime.datetime.now()
    day = now.strftime("%Y-%m-%d")
    lines = ["%s [%s] %s" % (now.strftime("%Y-%m-%d %H:%M:%S"), source, message)]
    if exc is not None:
        lines.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip())
    text = "\n".join(lines) + "\n"
    try:
        with _lock:
            if _handle is None or _day != day:
                _open(day)
            _handle.write(text)
            _handle.flush()
    except OSError as err:
        print("[errlog] 无法写入日志文件：%s" % err, file=sys.stderr, flush=True)
    # 同时留在 docker logs 里，方便 docker logs -f 直接看
    print(text.rstrip(), file=sys.stderr, flush=True)
