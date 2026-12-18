"""视频 → 音频 → ASR → 标点 的编排层。

funasr C++ 运行时的标点模块在部分音频内容上会段错误，因此：
  - ASR 只做 VAD + 识别，输出文本与逐字时间戳；
  - 标点由独立的 Python 服务（FunASR ct-punc）做纯文本后处理；
  - 标点服务不可用时，退化为按停顿补句号。
另外每片音频前后补静音，规避"从语音中间开始/结束"触发的识别崩溃。
"""

import io
import os
import subprocess
import wave

from . import asr_client, config, errlog, punc_client, spk_client, subtitles


class TranscribeError(RuntimeError):
    pass


def _run(cmd, timeout: int):
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise TranscribeError(f"找不到可执行文件：{cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TranscribeError("音频处理超时") from exc
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "ignore").strip()
        tail = " | ".join(err.splitlines()[-2:]) if err else f"退出码 {proc.returncode}"
        raise TranscribeError(tail)
    return proc


def extract_audio(video_path: str, wav_path: str) -> None:
    """任意音视频 → 16k 单声道 s16le wav。"""
    cmd = [
        config.FFMPEG_BIN, "-hide_banner", "-loglevel", "error", "-y",
        "-i", video_path,
        "-vn", "-map", "0:a:0",
        "-ac", "1", "-ar", str(config.SAMPLE_RATE),
        "-acodec", "pcm_s16le",
        wav_path,
    ]
    try:
        _run(cmd, timeout=3600)
    except TranscribeError as exc:
        msg = str(exc).lower()
        if "matches no streams" in msg or "does not contain any stream" in msg:
            raise TranscribeError("该文件不包含音频轨道") from exc
        if "invalid data" in msg or "moov atom not found" in msg:
            raise TranscribeError("文件损坏或格式不支持") from exc
        raise

    if not os.path.exists(wav_path) or os.path.getsize(wav_path) == 0:
        raise TranscribeError("未提取到音频，请确认文件包含音轨")


def probe_duration_ms(wav_path: str) -> int:
    proc = subprocess.run(
        [
            config.FFPROBE_BIN, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0", wav_path,
        ],
        capture_output=True,
        timeout=60,
    )
    try:
        return int(float(proc.stdout.decode("utf-8", "ignore").strip()) * 1000)
    except (TypeError, ValueError):
        return 0


def _pad(fs: int) -> bytes:
    return b"\x00\x00" * int(fs * config.CHUNK_PAD_SECONDS)


def _shift(timestamps, offset_ms: int):
    shift_ms = int(config.CHUNK_PAD_SECONDS * 1000)
    return [
        [max(0, a - shift_ms) + offset_ms, max(0, b - shift_ms) + offset_ms]
        for a, b in timestamps
    ]


def _recognize(data: bytes, fs: int, name: str, offset_ms: int, depth: int):
    """识别一段裸 PCM。返回 (text, timestamps)。

    顺序：正常识别 → 低音量窗口降噪后重试 → 切半递归 → 占位符兜底。
    """
    padded = _pad(fs) + data + _pad(fs)

    if asr_client.wait_ready():
        try:
            text, timestamps = asr_client.transcribe_pcm(padded, fs, name)
            return text, _shift(timestamps, offset_ms)
        except asr_client.AsrError as exc:
            errlog.log_error("asr", "识别进程异常，改做降噪重试：%s %s" % (name, exc))

    cleaned = _preprocess_quiet(data, fs, "denoise")
    if cleaned is not data and asr_client.wait_ready():
        try:
            text, timestamps = asr_client.transcribe_pcm(
                _pad(fs) + cleaned + _pad(fs), fs, f"{name}-dn"
            )
            return text, _shift(timestamps, offset_ms)
        except asr_client.AsrError as exc:
            errlog.log_error("asr", "降噪后仍崩溃，改做静音化重试：%s %s" % (name, exc))

    silenced = _preprocess_quiet(data, fs, "silence")
    if silenced is not data and asr_client.wait_ready():
        try:
            text, timestamps = asr_client.transcribe_pcm(
                _pad(fs) + silenced + _pad(fs), fs, f"{name}-sil"
            )
            return text, _shift(timestamps, offset_ms)
        except asr_client.AsrError as exc:
            errlog.log_error("asr", "静音化后仍崩溃，改做切半重试：%s %s" % (name, exc))

    min_bytes = fs * 2 * 5
    if depth < config.CHUNK_SPLIT_DEPTH and len(data) >= min_bytes * 2:
        mid = (len(data) // 4) * 2
        text1, ts1 = _recognize(data[:mid], fs, f"{name}a", offset_ms, depth + 1)
        mid_ms = int(mid / (fs * 2) * 1000)
        text2, ts2 = _recognize(data[mid:], fs, f"{name}b", offset_ms + mid_ms, depth + 1)
        return text1 + text2, ts1 + ts2

    return _placeholder(data, fs, offset_ms, name)


def _filter(data: bytes, fs: int, chain: str):
    """用 ffmpeg 滤镜处理一段 PCM，失败返回 None。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(fs)
        out.writeframes(data)

    cmd = [
        config.FFMPEG_BIN, "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0", "-af", chain,
        "-ac", "1", "-ar", str(fs), "-acodec", "pcm_s16le", "-f", "wav", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, input=buf.getvalue(), capture_output=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or len(proc.stdout) < 100:
        return None
    try:
        with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
            return wf.readframes(wf.getnframes())
    except wave.Error:
        return None


def _preprocess_quiet(data: bytes, fs: int, mode: str = "denoise"):
    """只处理低音量的 1 秒窗口，其余保持原样。

    识别进程的崩溃与低电平片段强相关。逐窗口处理（而不是整段合并）才能稳定规避；
    mode="silence" 时把低电平窗口替换为数字静音，作为更保守的兜底。
    """
    try:
        import audioop
    except ImportError:
        return data

    window = fs * 2
    result = data
    changed = False
    for offset in range(0, len(data) - window + 1, window):
        piece = data[offset : offset + window]
        if audioop.rms(piece, 2) >= config.QUIET_RMS_THRESHOLD:
            continue
        if mode == "silence":
            replacement = b"\x00" * window
        else:
            replacement = _filter(piece, fs, "afftdn=nf=-25")
        if replacement and len(replacement) == window:
            result = result[:offset] + replacement + result[offset + window :]
            changed = True
    return result if changed else data


def _placeholder(data: bytes, fs: int, offset_ms: int, name: str = ""):
    """彻底无法识别的片段用占位符，保证时间轴连续、任务不失败。"""
    text = "〔该段音频无法识别〕"
    duration_ms = int(len(data) / (fs * 2) * 1000)
    errlog.log_error(
        "asr", "片段无法识别，已写入占位符：%s 起点 %dms 时长 %dms" % (name, offset_ms, duration_ms)
    )
    step = duration_ms / len(text)
    stamps = [
        [offset_ms + int(i * step), offset_ms + int((i + 1) * step)]
        for i in range(len(text))
    ]
    return text, stamps


def _punctuate(sentences):
    """批量送标点服务，返回与句子等长的文本数组；失败返回 None。"""
    texts = [s["text"] for s in sentences]
    results = []
    batch = 50
    for i in range(0, len(texts), batch):
        part = punc_client.punctuate(texts[i : i + batch])
        if not part:
            return None
        results.extend(part)
    return results


def transcribe_wav(wav_path: str, wav_name: str, duration_ms: int, on_progress=None, on_stage=None) -> dict:
    chunk_sec = max(config.ASR_CHUNK_SECONDS, 30)
    try:
        wf = wave.open(wav_path, "rb")
    except wave.Error as exc:
        raise TranscribeError(f"音频文件无法解析：{exc}") from exc

    with wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise TranscribeError(
                f"音频格式异常（{wf.getnchannels()} 声道 / {wf.getsampwidth() * 8} bit）"
            )
        fs = wf.getframerate()
        total_frames = wf.getnframes()
        frames_per_chunk = chunk_sec * fs
        chunk_count = max((total_frames + frames_per_chunk - 1) // frames_per_chunk, 1)

        texts = []
        stamps = []
        for idx in range(chunk_count):
            wf.setpos(idx * frames_per_chunk)
            want = min(frames_per_chunk, total_frames - idx * frames_per_chunk)
            data = wf.readframes(want)
            offset_ms = int(idx * frames_per_chunk / fs * 1000)

            if on_progress:
                on_progress(idx / chunk_count * 0.95)

            text, timestamps = _recognize(data, fs, f"{wav_name}-{idx + 1}", offset_ms, 0)
            texts.append(text)
            stamps.extend(timestamps)

            if on_progress:
                on_progress((idx + 1) / chunk_count * 0.95)

    result = subtitles.build("".join(texts), stamps, duration_ms, heuristic=False)
    coarse = result["sentences"]

    punctuated = _punctuate(coarse)
    if punctuated:
        result["punctuation_source"] = "model"
        punct_texts = []
        for item, text in zip(coarse, punctuated):
            text = (text or "").strip()
            punct_texts.append(text or item["text"])
    else:
        subtitles.add_terminal_punctuation(coarse)
        result["punctuation_source"] = "heuristic"
        punct_texts = [item["text"] for item in coarse]

    # 说话人分离：先把长句按标点细切成短语，再对整段 wav 做全局聚类
    clauses = subtitles.refine_clauses(coarse, punct_texts)
    labels = None
    if clauses:
        if on_stage:
            on_stage("diarizing", "区分说话人中", 95)
        try:
            labels = spk_client.diarize(
                wav_path,
                [[c["start_ms"], c["end_ms"]] for c in clauses],
                config.SPEAKER_COUNT,
            )
        except Exception:  # noqa: BLE001 - 说话人分离失败一律降级，不影响转写
            labels = None
        if labels is None:
            errlog.log_error("spk", "说话人分离未生效（具体原因见 [spk] 错误日志），本次结果不含说话人标签：%s" % wav_name)
        elif len(labels) == len(clauses):
            sentences = subtitles.merge_speaker_sentences(clauses, labels)
            if sentences:
                result["sentences"] = sentences
                result["speakers"] = [
                    "说话人%d" % (i + 1) for i in range(max(labels) + 1)
                ]
            else:
                labels = None
        else:
            errlog.log_error("spk", "说话人分离返回长度不匹配，本次结果不含说话人标签：%s" % wav_name)
            labels = None

    if labels is None:
        # 降级（说话人分离未生效）：保持与旧版本一致的粗分句结果
        for item, text in zip(coarse, punct_texts):
            if text:
                item["text"] = text
        for item in coarse:
            item.pop("_char_times", None)
        result["sentences"] = coarse

    result["text"] = "".join(s["text"] for s in result["sentences"])
    return result
