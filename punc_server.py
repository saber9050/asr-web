"""Python 模型服务：标点恢复（ct-punc）+ 说话人分离（CAM++ 声纹向量 + 聚类）。

运行在镜像自带的系统 python 上，只监听 127.0.0.1。

之所以独立成进程：funasr C++ 运行时的标点模块在部分音频上会段错误，
改用 FunASR Python 版 ct-punc 做纯文本后处理可以绕开该缺陷；
说话人分离复用同一份 torch/funasr 环境，避免再起一个重型进程。

接口：
  GET  /health        -> {"ready", "loading", "error", "spk_ready", "spk_loading", "spk_error"}
  POST /punc          -> {"texts": [...]} -> {"texts": [...]}
  POST /spk           -> {"wav_path", "segments": [[start_ms, end_ms], ...], "num_speakers": 0}
                      -> {"speakers": [0, 1, ...], "n_speakers": 2}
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

SPK_MODEL_DIR = os.getenv("SPK_MODEL_DIR", "/workspace/models/campplus")
SPK_MAX_SEGMENTS = 5000
SPK_MIN_DURATION_MS = 100
# 声纹分析窗口：2.5 秒窗 / 1.25 秒移，在语音段上滑动
SPK_WINDOW_SECONDS = 2.5
SPK_WINDOW_SHIFT_SECONDS = 1.25
SPK_MIN_TAIL_SECONDS = 0.8
# 能量 VAD：采样点 RMS 阈值（-38dBFS 左右），用于过滤静音/噪声
SPK_SPEECH_THRESHOLD = 0.012
SPK_MIN_SILENCE_SECONDS = 0.35
SPK_MIN_SPEECH_SECONDS = 0.4
# 自动聚类后，质心余弦相似度高于该阈值的簇视为同一说话人被拆开，重新合并
SPK_MERGE_COS = 0.65

_state = {"ready": False, "error": None, "loading": True}
_spk_state = {"ready": False, "error": None, "loading": True}
_model = None
_spk_model = None
_lock = threading.Lock()
_spk_lock = threading.Lock()


def _load_spk():
    global _spk_model
    try:
        import torch
        from funasr import AutoModel

        torch.set_num_threads(THREADS)
        if not os.path.isdir(SPK_MODEL_DIR):
            raise FileNotFoundError("说话人模型目录不存在：%s" % SPK_MODEL_DIR)
        _spk_model = AutoModel(model=SPK_MODEL_DIR, device="cpu", disable_update=True)
        _spk_state["ready"] = True
        _spk_state["loading"] = False
        print("[spk] 说话人模型加载完成", flush=True)
    except Exception as exc:  # noqa: BLE001
        _spk_state["error"] = f"{type(exc).__name__}: {exc}"
        _spk_state["loading"] = False
        print("[spk] 说话人模型加载失败：", _spk_state["error"], flush=True)
        log_error("spk", "说话人模型加载失败：" + _spk_state["error"], exc)


def _load():
    global _model
    # 先加载轻量的说话人模型，再加载标点模型；punc ready 时两者都已就绪
    _load_spk()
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


def _embed_chunks(chunks):
    import contextlib
    import io

    import numpy as np

    embs = []
    batch = 16
    with _spk_lock:
        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                res = _spk_model.generate(input=part, disable_pbar=True)
            if not isinstance(res, list):
                res = [res]
            for item in res:
                emb = item.get("spk_embedding") if isinstance(item, dict) else None
                if emb is None:
                    raise RuntimeError("说话人模型未返回 spk_embedding")
                if hasattr(emb, "detach"):
                    emb = emb.detach().cpu().numpy()
                arr = np.asarray(emb, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[None, :]
                embs.append(arr)
    if not embs:
        raise RuntimeError("未提取到说话人向量")
    out = np.vstack(embs)
    if out.shape[0] != len(chunks):
        raise RuntimeError("说话人向量数量与音频片段不一致：%d != %d" % (out.shape[0], len(chunks)))
    return out


def _greedy_cluster(x, threshold: float = 0.45):
    import numpy as np

    centers = []
    labels = []
    for vec in x:
        best = None
        best_sim = -2.0
        for i, center in enumerate(centers):
            sim = float(np.dot(vec, center))
            if sim > best_sim:
                best_sim = sim
                best = i
        if best is None or best_sim < threshold:
            centers.append(vec)
            labels.append(len(centers) - 1)
        else:
            labels.append(best)
    return labels


def _merge_similar_clusters(x, labels, oracle: bool = False):
    """自动模式下把质心过于接近的簇合并，避免同一人被谱聚类拆成两类。"""
    import numpy as np

    labels = np.asarray(labels, dtype=np.int64)
    if oracle:
        return labels
    while True:
        uniq = sorted(set(int(v) for v in labels.tolist()))
        if len(uniq) <= 1:
            break
        cents = {}
        for lab in uniq:
            vec = x[labels == lab].mean(axis=0)
            cents[lab] = vec / max(float(np.linalg.norm(vec)), 1e-8)
        pair = None
        best_sim = SPK_MERGE_COS
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                sim = float(cents[uniq[i]] @ cents[uniq[j]])
                if sim >= best_sim:
                    best_sim = sim
                    pair = (uniq[i], uniq[j])
        if pair is None:
            break
        a, b = pair
        labels[labels == b] = a
    return labels


def _cluster(x, oracle: int = 0):
    """对归一化声纹做全局聚类，返回每个片段的说话人编号。"""
    n = len(x)
    if n <= 1:
        return [0] * n
    oracle_num = None
    if oracle and int(oracle) > 0:
        oracle_num = max(1, min(int(oracle), n))
    if oracle_num == 1:
        return [0] * n
    # 片段太少时谱聚类不稳定，直接用余弦相似度贪心聚类
    if n < 6:
        labels = _greedy_cluster(x)
    else:
        try:
            from funasr.models.campplus.cluster_backend import SpectralCluster

            labels = SpectralCluster(min_num_spks=1, max_num_spks=min(8, n))(
                x.copy(), oracle_num=oracle_num
            )
            labels = [int(v) for v in labels]
        except Exception:  # noqa: BLE001
            labels = _greedy_cluster(x)
    import numpy as np

    labels = _merge_similar_clusters(x, labels, oracle=oracle_num is not None)
    return [int(v) for v in labels]


def _speech_regions(wav_path: str, fs: int, total_frames: int):
    """分块能量 VAD，返回语音区间 [(start_sec, end_sec)]，内存占用与音频长度无关。"""
    import wave

    import numpy as np

    hop = max(int(0.025 * fs), 1)
    win = max(int(0.04 * fs), hop + 1)
    rms_parts = []
    with wave.open(wav_path, "rb") as wf:
        leftover = np.zeros(0, dtype=np.int16)
        while True:
            raw = wf.readframes(hop * 1000)
            if not raw:
                break
            pcm = np.frombuffer(raw, dtype=np.int16)
            buf = np.concatenate([leftover, pcm]) if leftover.size else pcm
            if len(buf) < win:
                leftover = buf
                continue
            n = (len(buf) - win) // hop + 1
            idx = np.arange(win)[None, :] + (np.arange(n) * hop)[:, None]
            frames = buf[idx].astype(np.float32) / 32768.0
            rms_parts.append(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
            leftover = buf[n * hop :]
        if leftover.size >= win:
            frames = leftover[:win].astype(np.float32) / 32768.0
            rms_parts.append(np.array([np.sqrt(np.mean(frames * frames) + 1e-12)], dtype=np.float32))
    if not rms_parts:
        return []
    rms = np.concatenate(rms_parts)
    speech = rms > SPK_SPEECH_THRESHOLD
    if speech.size >= 3:
        speech = np.convolve(speech.astype(np.float32), np.ones(3) / 3, mode="same") > 0.5
    runs = []
    start = None
    for i, val in enumerate(speech):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append([start * hop / fs, (i * hop + win) / fs])
            start = None
    if start is not None:
        runs.append([start * hop / fs, (total_frames / fs)])

    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < SPK_MIN_SILENCE_SECONDS:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= SPK_MIN_SPEECH_SECONDS]


def _regions_from_segments(parsed):
    merged = []
    for start_ms, end_ms in sorted(parsed):
        a, b = start_ms / 1000.0, end_ms / 1000.0
        if merged and a - merged[-1][1] < SPK_MIN_SILENCE_SECONDS:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b > a]


def _diarize(wav_path: str, segments, num_speakers: int = 0):
    import wave

    import numpy as np

    if not isinstance(wav_path, str) or not wav_path.endswith(".wav") or not os.path.isfile(wav_path):
        raise ValueError("wav_path 不存在或不是 wav 文件")
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments 必须是非空数组")

    parsed = []
    for item in segments[:SPK_MAX_SEGMENTS]:
        try:
            start_ms, end_ms = int(item[0]), int(item[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError("segments 每一项必须是 [start_ms, end_ms]") from exc
        if end_ms < start_ms:
            start_ms, end_ms = end_ms, start_ms
        if end_ms - start_ms < SPK_MIN_DURATION_MS:
            end_ms = start_ms + SPK_MIN_DURATION_MS
        parsed.append((max(start_ms, 0), end_ms))

    with wave.open(wav_path, "rb") as wf:
        fs = wf.getframerate()
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError("说话人分离需要单声道 16bit wav")
        total_frames = wf.getnframes()

    regions = _speech_regions(wav_path, fs, total_frames)
    if not regions:
        regions = _regions_from_segments(parsed)
    if not regions:
        raise ValueError("未找到可用于说话人分析的语音段")

    # 在语音区间上生成 2.5s 窗 / 1.25s 移的分析窗
    win_s = SPK_WINDOW_SECONDS
    shift_s = SPK_WINDOW_SHIFT_SECONDS
    windows = []
    total_sec = total_frames / fs
    for a, b in regions:
        a = max(0.0, min(a, total_sec))
        b = max(a, min(b, total_sec))
        if b - a <= win_s:
            windows.append((a, a + win_s))
        else:
            st = a
            while st < b:
                ed = min(st + win_s, b)
                if ed - st < SPK_MIN_TAIL_SECONDS and windows:
                    break
                windows.append((st, st + win_s))
                st += shift_s
    if not windows:
        raise ValueError("未生成有效的说话人分析窗口")

    # 分批读取音频并提取声纹，避免把整段长音频载入内存
    win_frames = int(win_s * fs)
    embs = []
    centers = []
    with wave.open(wav_path, "rb") as wf:
        batch = 16
        for i in range(0, len(windows), batch):
            part = windows[i : i + batch]
            audio_chunks = []
            for ws, we in part:
                a_frame = max(0, min(total_frames, int(ws * fs)))
                b_frame = max(a_frame, min(total_frames, int(we * fs)))
                if b_frame > a_frame:
                    wf.setpos(a_frame)
                    pcm = np.frombuffer(wf.readframes(b_frame - a_frame), dtype=np.int16)
                    audio = pcm.astype(np.float32) / 32768.0
                else:
                    audio = np.zeros(0, dtype=np.float32)
                if len(audio) < win_frames:
                    audio = np.pad(audio, (0, win_frames - len(audio)))
                audio_chunks.append(audio)
                centers.append(ws + win_s / 2.0)
            embs.append(_embed_chunks(audio_chunks))
    X = np.vstack(embs)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)

    win_labels = _cluster(X, num_speakers)

    # 把窗口标签分配给短语：按时间重叠长度投票，无重叠时取最近窗口
    clause_labels = []
    for start_ms, end_ms in parsed:
        a, b = start_ms / 1000.0, end_ms / 1000.0
        votes = {}
        for (ws, we), lab in zip(windows, win_labels):
            overlap = min(b, we) - max(a, ws)
            if overlap > 0:
                votes[lab] = votes.get(lab, 0.0) + overlap
        if votes:
            clause_labels.append(max(votes.items(), key=lambda kv: kv[1])[0])
        else:
            mid = (a + b) / 2.0
            nearest = min(range(len(centers)), key=lambda i: abs(centers[i] - mid))
            clause_labels.append(int(win_labels[nearest]))

    # 轻量平滑：夹在左右同一说话人之间、且不足 1 秒的孤立片段合并到两侧
    changed = True
    while changed:
        changed = False
        for i in range(1, len(clause_labels) - 1):
            if clause_labels[i] != clause_labels[i - 1] and clause_labels[i - 1] == clause_labels[i + 1]:
                if parsed[i][1] - parsed[i][0] <= 1000:
                    clause_labels[i] = clause_labels[i - 1]
                    changed = True

    # 按首次出现顺序重新编号为 0,1,2...，使“说话人1”总是先开口的那位
    mapping = {}
    out = []
    for label in clause_labels:
        label = int(label)
        if label not in mapping:
            mapping[label] = len(mapping)
        out.append(mapping[label])
    return out, len(mapping)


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

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] == "/health":
            self._send(200, {
                "ready": _state["ready"],
                "loading": _state["loading"],
                "error": _state["error"],
                "spk_ready": _spk_state["ready"],
                "spk_loading": _spk_state["loading"],
                "spk_error": _spk_state["error"],
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/punc":
            self._handle_punc()
        elif path == "/spk":
            self._handle_spk()
        else:
            self._send(404, {"error": "not found"})

    def _handle_punc(self):
        if not _state["ready"]:
            self._send(503, {"error": _state["error"] or "loading"})
            return
        try:
            payload = self._read_json()
            texts = payload.get("texts") or []
            if not isinstance(texts, list) or not texts:
                raise ValueError("texts 必须是非空数组")
            texts = [str(t)[:MAX_CHARS] for t in texts[:MAX_ITEMS]]
            self._send(200, {"texts": _punctuate(texts)})
        except Exception as exc:  # noqa: BLE001
            log_error("punc", "标点请求处理失败：%s: %s" % (type(exc).__name__, exc), exc)
            self._send(400, {"error": f"{type(exc).__name__}: {exc}"})

    def _handle_spk(self):
        if not _spk_state["ready"]:
            self._send(503, {"error": _spk_state["error"] or "loading"})
            return
        try:
            payload = self._read_json()
            wav_path = payload.get("wav_path")
            segments = payload.get("segments") or []
            num_speakers = int(payload.get("num_speakers") or 0)
            labels, count = _diarize(wav_path, segments, num_speakers)
            self._send(200, {"speakers": labels, "n_speakers": count})
        except Exception as exc:  # noqa: BLE001
            log_error("spk", "说话人分离请求处理失败：%s: %s" % (type(exc).__name__, exc), exc)
            self._send(400, {"error": f"{type(exc).__name__}: {exc}"})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=_load, daemon=True, name="model-loader").start()
    print(f"[punc] 监听 127.0.0.1:{PORT}，标点模型 {MODEL_DIR}，说话人模型 {SPK_MODEL_DIR}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
