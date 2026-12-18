"""服务配置，全部可用环境变量覆盖。"""

import os


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 容器内 funasr 离线服务地址（明文 ws，不对外暴露）
FUNASR_WS_URL = os.getenv("FUNASR_WS_URL", "ws://127.0.0.1:10095")
ASR_PORT = _int("ASR_PORT", 10095)
# Python 模型服务（标点恢复 + 说话人分离），默认与标点共用 10097 端口
PUNC_URL = os.getenv("PUNC_URL", "http://127.0.0.1:10097")
PUNC_TIMEOUT = _int("PUNC_TIMEOUT", 60)
SPK_URL = os.getenv("SPK_URL", PUNC_URL)
SPK_TIMEOUT = _int("SPK_TIMEOUT", 1800)
# 说话人数：0 表示自动估计，>0 强制按该人数聚类（用于自动估计不准时兜底）
SPEAKER_COUNT = _int("SPEAKER_COUNT", 0)
# 单次识别最长等待时间（秒）
FUNASR_TIMEOUT = _int("FUNASR_TIMEOUT", 3600)
# 识别进程崩溃后等待其恢复的最长时间（秒）
FUNASR_RECOVER_TIMEOUT = _int("FUNASR_RECOVER_TIMEOUT", 180)

FFMPEG_BIN = os.getenv("FFMPEG_BIN", "ffmpeg")
FFPROBE_BIN = os.getenv("FFPROBE_BIN", "ffprobe")

# 数据目录：上传源文件、中间音频、任务数据库（部署时挂载到宿主机 ./data）
DATA_DIR = os.getenv("DATA_DIR", "/data")
WORK_DIR = os.getenv("WORK_DIR", os.path.join(DATA_DIR, "work"))
JOBS_DB = os.getenv("JOBS_DB", os.path.join(DATA_DIR, "jobs.db"))

# 登录：单账号，凭据只存 PBKDF2 哈希；会话存 Sqlite，默认 8 小时空闲过期
AUTH_FILE = os.getenv("AUTH_FILE", os.path.join(DATA_DIR, "auth.json"))
AUTH_DB = os.getenv("AUTH_DB", os.path.join(DATA_DIR, "auth.db"))
AUTH_COOKIE = os.getenv("AUTH_COOKIE", "asr_session")
AUTH_IDLE_HOURS = _int("AUTH_IDLE_HOURS", 8)

# 允许上传的文件类型：视频先抽音轨，音频直接转写
VIDEO_EXTS = {
    ".mp4", ".mov", ".mkv", ".avi", ".flv", ".wmv", ".webm",
    ".m4v", ".mpg", ".mpeg", ".ts", ".3gp", ".mts", ".rmvb",
}
AUDIO_EXTS = {
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus",
    ".wma", ".amr", ".aiff", ".aif", ".ac3",
}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS

# 上传大小上限（MB），0 表示不限制
MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 8192)
# 分片上传：会话与分片文件目录、前端分片大小（MB）、单片服务端上限、空闲会话保留时长
UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join(DATA_DIR, "tmp", "uploads"))
UPLOAD_CHUNK_MB = _int("UPLOAD_CHUNK_MB", 8)
UPLOAD_MAX_CHUNK_MB = _int("UPLOAD_MAX_CHUNK_MB", 64)
UPLOAD_IDLE_HOURS = _int("UPLOAD_IDLE_HOURS", 24)
# 上传前至少预留的磁盘空间（MB），避免把盘写满
UPLOAD_RESERVE_MB = _int("UPLOAD_RESERVE_MB", 2048)
# 同时处理的转写任务数，应与 funasr model-thread-num 匹配
MAX_CONCURRENCY = _int("MAX_CONCURRENCY", 1)
# 源文件保留天数：到期只删源文件与中间音频，任务记录与字幕长期保留
RETENTION_DAYS = _int("RETENTION_DAYS", 30)
# 磁盘水位（GB）：低于该值时按最旧优先提前清理源文件
DISK_WATERMARK_GB = _int("DISK_WATERMARK_GB", 20)
# 定点清理的执行时刻（24 小时制 HH:MM），每天一次；失败 5 分钟后重试
CLEANUP_AT = os.getenv("CLEANUP_AT", "03:30")

# 音频参数：funasr 侧固定按 16k/单声道/s16 接收
SAMPLE_RATE = 16000
STREAM_CHUNK_SIZE = [5, 10, 5]
STREAM_CHUNK_INTERVAL = 10

# 单次送入识别的音频时长上限（秒），超长音频会切片逐段识别
ASR_CHUNK_SECONDS = _int("ASR_CHUNK_SECONDS", 120)
# 每片音频前后补的静音（秒）。funasr 对"从语音中间开始/结束"的音频会段错误，补静音可规避
CHUNK_PAD_SECONDS = float(os.getenv("CHUNK_PAD_SECONDS", "0.5"))
# 单片识别失败（识别进程崩溃）后允许的最深切半重试层数
CHUNK_SPLIT_DEPTH = _int("CHUNK_SPLIT_DEPTH", 1)
# 低音量判定阈值（1 秒窗口 RMS），低于该值会做降噪预处理以规避识别崩溃
QUIET_RMS_THRESHOLD = _int("QUIET_RMS_THRESHOLD", 600)

# 句子切分：字符间静音超过该值则断句（毫秒）
SENTENCE_GAP_MS = _int("SENTENCE_GAP_MS", 1200)
# 单句最大字数，超过强制在标点处断开
SENTENCE_MAX_CHARS = _int("SENTENCE_MAX_CHARS", 40)
