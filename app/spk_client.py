"""调用说话人分离接口的客户端。服务不可用时返回 None，由调用方降级为无标签。"""

import json
import urllib.error
import urllib.request

from . import config, errlog


def available() -> bool:
    try:
        with urllib.request.urlopen(f"{config.SPK_URL}/health", timeout=2) as resp:
            data = json.load(resp)
            return bool(data.get("spk_ready"))
    except Exception:  # noqa: BLE001
        return False


def diarize(wav_path: str, segments, num_speakers: int = 0):
    """按分句时间段聚类说话人。成功返回与 segments 等长的整数标签数组，失败返回 None。"""
    if not segments:
        return None
    payload = json.dumps(
        {
            "wav_path": wav_path,
            "segments": segments,
            "num_speakers": int(num_speakers or 0),
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{config.SPK_URL}/spk",
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    try:
        with urllib.request.urlopen(req, timeout=config.SPK_TIMEOUT) as resp:
            data = json.load(resp)
        labels = data.get("speakers")
        if isinstance(labels, list) and len(labels) == len(segments):
            return [int(x) for x in labels]
        errlog.log_error("spk", "说话人分离返回数据无效：标签数与短语数不一致")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:200]
        except Exception:  # noqa: BLE001
            pass
        errlog.log_error(
            "spk",
            "说话人分离请求被拒绝（HTTP %s）：%s" % (exc.code, detail or exc.reason),
            exc,
        )
    except Exception as exc:  # noqa: BLE001
        errlog.log_error(
            "spk",
            "说话人分离请求失败：%s: %s" % (type(exc).__name__, exc),
            exc,
        )
    return None
