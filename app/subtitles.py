"""把 funasr 的「文本 + 逐字时间戳」整理成分句结果，并生成 SRT/TXT。"""

import re

from . import config

# 断句用的句末标点
SENT_END = set("。！？!?；;…")
# 次要断句标点（句太长时在此断开）
SOFT_BREAK = set("，,、：:")
PUNCT = SENT_END | SOFT_BREAK | set("「」『』（）()《》〈〉【】[]{}“”‘’\"'·—-～~、,.!?;:… \t\r\n")


def _is_punct(ch: str) -> bool:
    return ch in PUNCT


def _align(chars, timestamps, duration_ms):
    """给每个字符分配 (start_ms, end_ms)。

    funasr 的时间戳通常只覆盖非标点字符；长度对不上时按时间轴比例均摊，
    保证任何输入都能产出可用的时间信息。
    """
    n = len(chars)
    idx_all = [i for i, c in enumerate(chars) if not c.isspace()]
    idx_core = [i for i in idx_all if not _is_punct(chars[i])]
    result = [None] * n

    if timestamps and len(timestamps) == len(idx_all):
        for i, t in zip(idx_all, timestamps):
            result[i] = (int(t[0]), int(t[1]))
    elif timestamps and len(timestamps) == len(idx_core):
        for i, t in zip(idx_core, timestamps):
            result[i] = (int(t[0]), int(t[1]))
    elif timestamps:
        start = int(timestamps[0][0])
        end = int(timestamps[-1][1]) or duration_ms
        span = max(end - start, 1)
        step = span / max(len(idx_core), 1)
        for k, i in enumerate(idx_core):
            result[i] = (int(start + k * step), int(start + (k + 1) * step))
    else:
        step = duration_ms / max(n, 1)
        for i in range(n):
            result[i] = (int(i * step), int((i + 1) * step))

    # 标点、空白继承前一个字的结束时间，避免出现空洞
    last = 0
    for i in range(n):
        if result[i] is None:
            result[i] = (last, last)
        else:
            last = result[i][1]
            if result[i][0] < 0:
                result[i] = (0, result[i][1])
    return result


def build(text: str, timestamps, duration_ms: int, heuristic: bool = True) -> dict:
    """生成 {text, sentences, duration_ms, ...} 结构化结果。

    heuristic=False 时不在分句阶段补标点，交由标点服务处理。
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("未识别到有效语音内容")

    chars = list(text)
    times = _align(chars, timestamps or [], duration_ms or 0)

    # 没有任何标点时（未启用标点模型，或模型输出无标点），按停顿自动补标点
    heuristic = heuristic and not any(ch in SENT_END or ch in SOFT_BREAK for ch in text)

    sentences = []
    buf = []
    buf_times = []
    buf_start = None
    buf_end = None

    def flush(reason="end"):
        nonlocal buf, buf_times, buf_start, buf_end
        if not buf:
            return
        raw_text = "".join(buf)
        left = len(raw_text) - len(raw_text.lstrip())
        right = len(raw_text.rstrip())
        seg_text = raw_text.strip()
        seg_times = buf_times[left:right] if len(buf_times) == len(raw_text) else []
        if seg_text:
            if heuristic:
                seg_text += "，" if reason == "limit" else "。"
            sentences.append(
                {
                    "index": len(sentences) + 1,
                    "start_ms": int(buf_start or 0),
                    "end_ms": int(buf_end or buf_start or 0),
                    "text": seg_text,
                    # 内部字段：逐字时间，供说话人细切使用，落库前会移除
                    "_char_times": [list(t) for t in seg_times],
                }
            )
        buf = []
        buf_times = []
        buf_start = None
        buf_end = None

    for i, ch in enumerate(chars):
        if ch.isspace():
            # 保留英文单词间空格，中文标点后的空白直接丢弃
            prev = buf[-1] if buf else ""
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if prev.isascii() and prev.isalnum() and nxt.isascii() and nxt.isalnum():
                buf.append(" ")
                buf_times.append(times[i])
            continue
        start, end = times[i]
        if buf_start is None:
            buf_start = start
        buf_end = max(buf_end or 0, end)
        buf.append(ch)
        buf_times.append((start, end))

        nxt_start = None
        if i + 1 < len(chars):
            nxt_start = times[i + 1][0]

        reason = None
        if ch in SENT_END:
            reason = "end"
        elif ch == "." and (i + 1 >= len(chars) or chars[i + 1].isspace()):
            # 英文句号：仅在后接空白或结尾时视为句末，避免切开小数、缩写
            reason = "end"
        elif nxt_start is not None and buf_end and (nxt_start - buf_end) > config.SENTENCE_GAP_MS:
            reason = "gap"
        elif ch in SOFT_BREAK and len(buf) >= config.SENTENCE_MAX_CHARS:
            reason = "limit"
        elif len(buf) >= config.SENTENCE_MAX_CHARS * 2:
            reason = "limit"
        if reason:
            flush(reason if reason != "gap" else "end")

    flush("end")

    if not sentences:
        sentences = [
            {"index": 1, "start_ms": 0, "end_ms": int(duration_ms or 0), "text": text}
        ]

    for s in sentences:
        if s["end_ms"] <= s["start_ms"]:
            s["end_ms"] = s["start_ms"] + 500

    return {
        "text": "".join(s["text"] for s in sentences) if heuristic else text,
        "sentences": sentences,
        "duration_ms": int(duration_ms or 0),
        "char_count": len(text),
        "punctuation_source": "heuristic" if heuristic else "none",
    }


def add_terminal_punctuation(sentences) -> None:
    """标点服务不可用时的降级：只给每句末尾补句号。"""
    for item in sentences:
        text = (item.get("text") or "").strip()
        if text and text[-1] not in "。！？!?…，,；;":
            text += "。"
        item["text"] = text


_CLAUSE_BREAK = SENT_END | SOFT_BREAK


def _sentence_char_times(sentence):
    """取某句原始文本的逐字时间；缺失时按句起止时间均摊。"""
    raw = sentence.get("text") or ""
    times = sentence.get("_char_times") or []
    start = int(sentence.get("start_ms") or 0)
    end = int(sentence.get("end_ms") or 0)
    if len(times) >= len(raw):
        return raw, [(int(t[0]), int(t[1])) for t in times[: len(raw)]]
    n = max(len(raw), 1)
    span = max(end - start, 1)
    step = span / n
    return raw, [(int(start + i * step), int(start + (i + 1) * step)) for i in range(len(raw))]


def refine_clauses(sentences, punctuated_texts):
    """把（已补标点的）句子按标点细切成短语级片段，用于说话人归属。

    返回 [{start_ms, end_ms, text}]。标点模型插入的标点按前一个字的时间作为边界。
    """
    clauses = []
    for idx, sentence in enumerate(sentences):
        ptext = punctuated_texts[idx] if idx < len(punctuated_texts) else ""
        ptext = (ptext or sentence.get("text") or "").strip()
        if not ptext:
            continue
        raw, raw_times = _sentence_char_times(sentence)
        sentence_start = int(sentence.get("start_ms") or 0)
        raw_pos = 0
        last_end = sentence_start
        mapped = []
        for ch in ptext:
            if ch.isspace() or ch in PUNCT:
                mapped.append((ch, last_end, last_end))
                continue
            found = raw.find(ch, raw_pos)
            if found == -1 or found - raw_pos > 8:
                if raw_pos < len(raw_times):
                    st, en = raw_times[raw_pos]
                    raw_pos += 1
                else:
                    st, en = last_end, last_end
            else:
                raw_pos = found
                st, en = raw_times[raw_pos]
                raw_pos += 1
            en = max(int(en), int(st))
            last_end = max(last_end, en)
            mapped.append((ch, int(st), en))

        cur_chars = []
        cur_start = None
        cur_end = None
        core_count = 0

        def flush():
            nonlocal cur_chars, cur_start, cur_end, core_count
            text = "".join(cur_chars).strip()
            if text and any((not c.isspace()) and (c not in PUNCT) for c in text):
                start_ms = int(cur_start if cur_start is not None else sentence_start)
                end_ms = int(cur_end if cur_end is not None else start_ms)
                if end_ms <= start_ms:
                    end_ms = start_ms + 300
                clauses.append({"start_ms": start_ms, "end_ms": end_ms, "text": text})
            cur_chars = []
            cur_start = None
            cur_end = None
            core_count = 0

        for i, (ch, st, en) in enumerate(mapped):
            if ch.isspace():
                prev = cur_chars[-1] if cur_chars else ""
                nxt = mapped[i + 1][0] if i + 1 < len(mapped) else ""
                if prev.isascii() and prev.isalnum() and nxt.isascii() and nxt.isalnum():
                    cur_chars.append(" ")
                continue
            cur_chars.append(ch)
            if ch not in PUNCT:
                core_count += 1
                if cur_start is None:
                    cur_start = st
            if cur_start is None:
                cur_start = st
            if en > (cur_end or 0):
                cur_end = en
            is_break = ch in _CLAUSE_BREAK or (
                ch == "." and (i + 1 >= len(mapped) or mapped[i + 1][0].isspace())
            )
            if is_break or core_count >= 30:
                flush()
        flush()
    return clauses


def merge_speaker_sentences(clauses, labels):
    """按说话人标签合并细片段：不跨说话人断句，输出带 speaker 字段的句子列表。"""
    sentences = []
    parts = []
    cur_speaker = None

    def flush():
        nonlocal parts, cur_speaker
        if not parts:
            return
        text = "".join(p["text"] for p in parts).strip()
        if text:
            start_ms = int(parts[0]["start_ms"])
            end_ms = int(max(p["end_ms"] for p in parts))
            if end_ms <= start_ms:
                end_ms = start_ms + 300
            item = {
                "index": len(sentences) + 1,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": text,
            }
            if cur_speaker is not None:
                item["speaker"] = "说话人%d" % (int(cur_speaker) + 1)
            sentences.append(item)
        parts = []
        cur_speaker = None

    for clause, label in zip(clauses, labels):
        spk = int(label)
        if parts:
            gap = int(clause["start_ms"]) - int(max(p["end_ms"] for p in parts))
            if spk != cur_speaker or gap > config.SENTENCE_GAP_MS:
                flush()
        if not parts:
            cur_speaker = spk
        parts.append(clause)
        text_now = "".join(p["text"] for p in parts)
        tail = (clause["text"] or "")[-1:]
        ends_sentence = tail in SENT_END or tail == "."
        too_long = len(text_now) >= config.SENTENCE_MAX_CHARS * 2
        soft_limit = tail in SOFT_BREAK and len(text_now) >= config.SENTENCE_MAX_CHARS
        if ends_sentence or too_long or soft_limit:
            flush()
    flush()
    return sentences


def _fmt_srt_time(ms: int) -> str:
    ms = max(int(ms), 0)
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def to_srt(result: dict) -> str:
    lines = []
    for s in result.get("sentences", []):
        lines.append(str(s["index"]))
        lines.append(f"{_fmt_srt_time(s['start_ms'])} --> {_fmt_srt_time(s['end_ms'])}")
        lines.append(s["text"])
        lines.append("")
    return "\n".join(lines)


def to_txt(result: dict) -> str:
    sentences = result.get("sentences", [])
    if not sentences:
        return (result.get("text") or "") + "\n"
    if not any(s.get("speaker") for s in sentences):
        # 旧任务或未启用说话人分离：保持原有纯文本格式
        return "\n".join(s["text"] for s in sentences) + "\n"

    lines = []
    cur_speaker = None
    buf = []

    def flush():
        nonlocal cur_speaker, buf
        if not buf:
            return
        text = "".join(buf)
        if cur_speaker:
            lines.append(f"{cur_speaker}：{text}")
        else:
            lines.append(text)
        cur_speaker = None
        buf = []

    for s in sentences:
        speaker = s.get("speaker") or ""
        if buf and speaker != cur_speaker:
            flush()
        if not buf:
            cur_speaker = speaker
        buf.append(s.get("text") or "")
    flush()
    return "\n".join(lines) + "\n"


def safe_filename(name: str) -> str:
    """去掉扩展名并清理非法字符，用于下载文件名。"""
    stem = re.sub(r"\.[^.]+$", "", name or "subtitle")
    stem = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", stem).strip() or "subtitle"
    return stem
