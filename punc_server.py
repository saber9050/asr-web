"""标点恢复服务（stdlib HTTP，运行在镜像自带的系统 python 上）。

之所以独立成进程：funasr C++ 运行时的标点模块在部分音频上会段错误，
改用 FunASR Python 版 ct-punc 做纯文本后处理可以绕开该缺陷。

接口：
  GET  /health        -> {"ready": bool, "error": str|null}
  POST /punc          -> {"texts": [...]} -> {"texts": [...]}
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "/app")
from app.errlog import log_error  # noqa: E402

MODEL_DIR = os.getenv("PUNC_MODEL_DIR", "/workspace/models/punc_pt")
PORT = int(os.getenv("PUNC_PORT", "10097"))
THREADS = int(os.getenv("PUNC_THREADS", "2"))
MAX_ITEMS = 200
MAX_CHARS = 800

_state = {"ready": False, "error": None, "loading": True}
_model = None
_lock = threading.Lock()


def _load():
    global _model
    try:
        import torch

        torch.set_num_threads(THREADS)
        from funasr import AutoModel

        _model = AutoModel(model=MODEL_DIR, device="cpu", disable_update=True)
        _state["ready"] = True
        _state["loading"] = False
        print("[punc] 模型加载完成", flush=True)
    except Exception as exc:  # noqa: BLE001
        _state["error"] = f"{type(exc).__name__}: {exc}"
        _state["loading"] = False
        print("[punc] 模型加载失败：", _state["error"], flush=True)
        log_error("punc", "标点模型加载失败：" + _state["error"], exc)


def _punctuate(texts):
    with _lock:
        try:
            out = _model.generate(input=texts, disable_pbar=True)
        except TypeError:
            out = _model.generate(input=texts)
    results = []
    for item in out:
        results.append((item or {}).get("text", ""))
    return results


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # 静默访问日志
        return

    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] == "/health":
            self._send(200, {
                "ready": _state["ready"],
                "loading": _state["loading"],
                "error": _state["error"],
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path.split("?")[0] != "/punc":
            self._send(404, {"error": "not found"})
            return
        if not _state["ready"]:
            self._send(503, {"error": _state["error"] or "loading"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            texts = payload.get("texts") or []
            if not isinstance(texts, list) or not texts:
                raise ValueError("texts 必须是非空数组")
            texts = [str(t)[:MAX_CHARS] for t in texts[:MAX_ITEMS]]
            self._send(200, {"texts": _punctuate(texts)})
        except Exception as exc:  # noqa: BLE001
            log_error("punc", "标点请求处理失败：%s: %s" % (type(exc).__name__, exc), exc)
            self._send(400, {"error": f"{type(exc).__name__}: {exc}"})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=_load, daemon=True, name="punc-loader").start()
    print(f"[punc] 监听 127.0.0.1:{PORT}，模型目录 {MODEL_DIR}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
