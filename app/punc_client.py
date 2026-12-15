"""调用标点服务的客户端。服务不可用时返回 None，由调用方降级处理。"""

import json
import urllib.request

from . import config


def available() -> bool:
    try:
        with urllib.request.urlopen(f"{config.PUNC_URL}/health", timeout=2) as resp:
            return bool(json.load(resp).get("ready"))
    except Exception:  # noqa: BLE001
        return False


def punctuate(texts):
    """批量标点。成功返回与输入等长的文本数组，失败返回 None。"""
    if not texts:
        return None
    payload = json.dumps({"texts": texts}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{config.PUNC_URL}/punc",
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    try:
        with urllib.request.urlopen(req, timeout=config.PUNC_TIMEOUT) as resp:
            data = json.load(resp)
        out = data.get("texts")
        if isinstance(out, list) and len(out) == len(texts):
            return out
    except Exception:  # noqa: BLE001
        return None
    return None
