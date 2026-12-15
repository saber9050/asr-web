"""最小 funasr 离线 WebSocket 客户端（明文 ws://，不依赖 funasr Python 库）。

协议（与 runtime/python/websocket/funasr_wss_client.py 一致）：
  1) 发送 JSON 配置（mode/audio_fs/wav_format/is_speaking...）
  2) 按固定 stride 发送裸 PCM 分片（16k / 单声道 / s16le）
  3) 发送 {"is_speaking": false}
  4) 服务端返回 {"mode": "offline", "text": ..., "timestamp": "...", "is_final": true}
"""

import asyncio
import json
import time
import wave
from urllib.parse import urlparse

import websockets
from websockets.exceptions import ConnectionClosed

from . import config


class AsrError(RuntimeError):
    pass


def _normalize_timestamps(raw):
    """funasr 的 timestamp 可能是数组，也可能是 '[[0,100],...]' 这样的字符串。"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    if not isinstance(raw, list):
        return []
    result = []
    for item in raw:
        try:
            result.append([int(item[0]), int(item[1])])
        except (TypeError, ValueError, IndexError):
            continue
    return result


def _chunk_stride(fs: int) -> int:
    # 与官方客户端一致：每秒音频的字节数
    return int(60 * config.STREAM_CHUNK_SIZE[1] / config.STREAM_CHUNK_INTERVAL / 1000 * fs * 2)


def is_ready(ws_url: str = None) -> bool:
    """识别服务是否可接活：直接从 /proc/net/tcp 判断端口是否 LISTEN，无额外连接开销。"""
    url = ws_url or config.FUNASR_WS_URL
    port = urlparse(url).port or config.ASR_PORT
    target = f":{port:04X}"
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path) as f:
                next(f, None)
                for line in f:
                    parts = line.split()
                    if len(parts) > 3 and parts[3] == "0A" and parts[1].endswith(target):
                        return True
        except OSError:
            continue
    return False


def wait_ready(timeout: float = None, ws_url: str = None) -> bool:
    """等待识别服务恢复（崩溃后由守护进程拉起，需要几十秒）。"""
    deadline = time.time() + (timeout if timeout is not None else config.FUNASR_RECOVER_TIMEOUT)
    while time.time() < deadline:
        if is_ready(ws_url):
            return True
        time.sleep(1)
    return False


async def _transcribe_pcm(audio: bytes, fs: int, wav_name: str, on_progress, ws_url: str):
    if not audio:
        raise AsrError("音频为空")

    stride = _chunk_stride(fs)
    total = max((len(audio) - 1) // stride + 1, 1)

    init_msg = json.dumps(
        {
            "mode": "offline",
            "chunk_size": config.STREAM_CHUNK_SIZE,
            "chunk_interval": config.STREAM_CHUNK_INTERVAL,
            "encoder_chunk_look_back": 4,
            "decoder_chunk_look_back": 0,
            "audio_fs": fs,
            "wav_name": wav_name,
            "wav_format": "pcm",
            "is_speaking": True,
            "hotwords": "",
            "itn": True,
        }
    )

    async with websockets.connect(
        ws_url,
        subprotocols=["binary"],
        ping_interval=None,
        max_size=None,
        open_timeout=30,
    ) as ws:
        await ws.send(init_msg)
        for i in range(total):
            await ws.send(audio[i * stride : (i + 1) * stride])
            if on_progress:
                on_progress((i + 1) / total)
            if i < total - 1:
                await asyncio.sleep(0.001)
        await ws.send(json.dumps({"is_speaking": False}))

        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            try:
                msg = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if msg.get("mode") != "offline":
                continue
            return msg.get("text", ""), _normalize_timestamps(msg.get("timestamp"))

    raise AsrError("识别服务在返回结果前断开了连接")


async def _guard(coro, ws_url: str):
    try:
        return await asyncio.wait_for(coro, timeout=config.FUNASR_TIMEOUT)
    except asyncio.TimeoutError as exc:
        raise AsrError(f"识别超时（超过 {config.FUNASR_TIMEOUT} 秒）") from exc
    except ConnectionClosed as exc:
        raise AsrError("识别服务连接中断（音频内容触发了识别进程异常退出）") from exc
    except OSError as exc:
        raise AsrError(f"无法连接识别服务 {ws_url}：{exc}") from exc


def _run(coro, ws_url: str):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_guard(coro, ws_url))
    finally:
        loop.close()


def transcribe_pcm(audio: bytes, fs: int, wav_name: str = "audio", on_progress=None,
                   ws_url: str = None):
    """对裸 PCM（单声道 s16le）做一次识别，返回 (text, timestamps)。"""
    url = ws_url or config.FUNASR_WS_URL
    return _run(_transcribe_pcm(audio, fs, wav_name, on_progress, url), url)


def transcribe_wav(wav_path: str, wav_name: str = "audio", on_progress=None, ws_url: str = None):
    """读取 wav 整段识别（长音频请走 transcriber 的分片逻辑）。"""
    try:
        with wave.open(wav_path, "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            fs = wf.getframerate()
            audio = wf.readframes(wf.getnframes())
    except wave.Error as exc:
        raise AsrError(f"音频文件无法解析：{exc}") from exc

    if channels != 1 or width != 2:
        raise AsrError(f"音频格式异常（{channels} 声道 / {width * 8} bit），应为单声道 16bit")

    return transcribe_pcm(audio, fs, wav_name, on_progress, ws_url)
