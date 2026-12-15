"""单账号登录：PBKDF2 密码哈希、弱口令校验、服务端会话、命令行改密。

凭据文件：<DATA_DIR>/auth.json（只有盐和哈希，没有明文密码）
会话存储：<DATA_DIR>/auth.db（Sqlite，删会话即失效，退出登录立即可用）

命令行（容器内执行，页面上没有修改入口）：
  python -m app.auth init                # 生成随机强密码（首次部署用）
  python -m app.auth set-password        # 交互输入新密码
  python -m app.auth show                # 查看当前账号名（不显示密码）
"""

import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import string
import sys
import threading
import time
from pathlib import Path

from . import config

ITERATIONS = 200000
MIN_LENGTH = 12
MAX_LENGTH = 128
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
WEAK_USERNAMES = {"root", "test", "test1", "guest", "user", "admin123"}
# 常见弱口令/常见片段，命中即拒绝
WEAK_PASSWORDS = {
    "123456", "1234567", "12345678", "123456789", "1234567890", "111111", "000000",
    "password", "passw0rd", "password1", "p@ssw0rd", "admin", "admin123", "admin@123",
    "qwerty", "qwerty123", "abc123", "iloveyou", "letmein", "welcome", "monkey",
    "dragon", "sunshine", "princess", "football", "charlie", "1qaz2wsx", "zxcvbnm",
    "asdfgh", "asdfghjkl", "aa123456", "qazwsx", "123qwe", "654321",
}
WEAK_FRAGMENTS = ("123456", "qwerty", "password", "admin", "abc123", "1qaz", "zxcv", "asdf")
SEQUENCES = (
    "0123", "1234", "2345", "3456", "4567", "5678", "6789", "abcd", "bcde", "cdef",
    "qwer", "wert", "erty", "asdf", "zxcv", "ijkl", "mnop",
)

_lock = threading.RLock()


class AuthError(Exception):
    pass


# ---------- 密码校验 ----------
def validate_username(username: str) -> str:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError("账号需为 3-32 位字母、数字、下划线、点或短横线")
    if username.lower() in WEAK_USERNAMES:
        raise AuthError("账号名过于常见，请换一个（不能是 root/test/guest 等）")
    return username


def validate_password(username: str, password: str) -> None:
    if len(password) < MIN_LENGTH:
        raise AuthError("密码至少 %d 位" % MIN_LENGTH)
    if len(password) > MAX_LENGTH:
        raise AuthError("密码最多 %d 位" % MAX_LENGTH)
    if password.strip() != password:
        raise AuthError("密码首尾不能有空格")

    classes = sum(
        (
            any(c.islower() for c in password),
            any(c.isupper() for c in password),
            any(c.isdigit() for c in password),
            any(not c.isalnum() for c in password),
        )
    )
    if classes < 3:
        raise AuthError("密码需包含大写字母、小写字母、数字、符号中的至少三类")

    low = password.lower()
    if low in WEAK_PASSWORDS:
        raise AuthError("密码属于常见弱口令，请更换")
    for frag in WEAK_FRAGMENTS:
        if frag in low:
            raise AuthError("密码不能包含常见弱口令片段（如 %s）" % frag)
    if username and len(username) >= 3 and username.lower() in low:
        raise AuthError("密码不能包含账号名")
    if re.search(r"(.)\1{3,}", password):
        raise AuthError("密码不能出现 4 个以上连续重复字符")
    if any(seq in low for seq in SEQUENCES):
        raise AuthError("密码不能包含连续数字或键盘序列（如 1234、qwer）")


# ---------- 凭据文件 ----------
def _hash(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


def load_account():
    path = Path(config.AUTH_FILE)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not data.get("username") or not data.get("hash") or not data.get("salt"):
        return None
    return data


def save_account(username: str, password: str) -> dict:
    username = validate_username(username)
    validate_password(username, password)
    salt = secrets.token_bytes(16)
    digest = _hash(password, salt, ITERATIONS)
    data = {
        "username": username,
        "salt": salt.hex(),
        "hash": digest.hex(),
        "iterations": ITERATIONS,
        "updated_at": int(time.time() * 1000),
    }
    path = Path(config.AUTH_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    destroy_all_sessions()
    return data


def check_password(username: str, password: str) -> bool:
    account = load_account()
    if not account:
        return False
    if not hmac.compare_digest(username or "", account["username"]):
        # 账号不符也做一次哈希运算，避免通过耗时判断账号是否存在
        _hash(password or "", bytes.fromhex(account["salt"]), int(account.get("iterations") or ITERATIONS))
        return False
    iterations = int(account.get("iterations") or ITERATIONS)
    digest = _hash(password or "", bytes.fromhex(account["salt"]), iterations)
    return hmac.compare_digest(digest.hex(), account["hash"])


# ---------- 会话 ----------
def _conn():
    Path(config.AUTH_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.AUTH_DB, check_same_thread=False)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS sessions ("
        "token_hash TEXT PRIMARY KEY, username TEXT NOT NULL, "
        "created_at INTEGER NOT NULL, last_seen INTEGER NOT NULL)"
    )
    return conn


def _now_ms() -> int:
    return int(time.time() * 1000)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def idle_ms() -> int:
    return max(config.AUTH_IDLE_HOURS, 1) * 3600 * 1000


def create_session(username: str) -> str:
    token = secrets.token_urlsafe(32)
    now = _now_ms()
    with _lock:
        conn = _conn()
        try:
            conn.execute(
                "INSERT INTO sessions (token_hash, username, created_at, last_seen) VALUES (?,?,?,?)",
                (_digest(token), username, now, now),
            )
            conn.commit()
        finally:
            conn.close()
    return token


def touch_session(token):
    """有效则返回用户名，并顺延空闲过期时间；无效返回 None。"""
    if not token:
        return None
    digest = _digest(token)
    now = _now_ms()
    with _lock:
        conn = _conn()
        try:
            row = conn.execute(
                "SELECT username, last_seen FROM sessions WHERE token_hash=?", (digest,)
            ).fetchone()
            if not row:
                return None
            username, last_seen = row
            if now - last_seen > idle_ms():
                conn.execute("DELETE FROM sessions WHERE token_hash=?", (digest,))
                conn.commit()
                return None
            if now - last_seen > 60 * 1000:
                conn.execute("UPDATE sessions SET last_seen=? WHERE token_hash=?", (now, digest))
                conn.commit()
            return username
        finally:
            conn.close()


def destroy_session(token: str) -> None:
    if not token:
        return
    with _lock:
        conn = _conn()
        try:
            conn.execute("DELETE FROM sessions WHERE token_hash=?", (_digest(token),))
            conn.commit()
        finally:
            conn.close()


def destroy_all_sessions() -> None:
    with _lock:
        conn = _conn()
        try:
            conn.execute("DELETE FROM sessions")
            conn.commit()
        finally:
            conn.close()


def purge_expired_sessions() -> None:
    deadline = _now_ms() - idle_ms()
    with _lock:
        conn = _conn()
        try:
            conn.execute("DELETE FROM sessions WHERE last_seen < ?", (deadline,))
            conn.commit()
        finally:
            conn.close()


# ---------- 随机强密码 ----------
def generate_password(length: int = 16) -> str:
    symbols = "!@#$%^&*()-_=+?"
    pools = (string.ascii_lowercase, string.ascii_uppercase, string.digits, symbols)
    while True:
        chars = [secrets.choice(pool) for pool in pools]
        chars += [secrets.choice(string.ascii_letters + string.digits) for _ in range(length - len(chars))]
        secrets.SystemRandom().shuffle(chars)
        password = "".join(chars)
        try:
            validate_password("admin", password)
            return password
        except AuthError:
            continue


# ---------- 命令行 ----------
def _read_password(prompt: str) -> str:
    if sys.stdin.isatty():
        return getpass.getpass(prompt)
    line = sys.stdin.readline()
    return line.rstrip("\n")


def _cmd_init(username: str = "admin") -> int:
    if load_account():
        print("已存在账号凭据，未做修改。如需改密码请执行：python -m app.auth set-password")
        return 0
    password = generate_password()
    save_account(username, password)
    print("已创建登录账号")
    print("  账号：%s" % username)
    print("  初始密码：%s" % password)
    print("请立即登录并妥善保存；修改密码：docker exec -it asr-web /opt/venv/bin/python -m app.auth set-password")
    return 0


def _cmd_set_password(username=None) -> int:
    account = load_account()
    current = account["username"] if account else (username or "admin")
    print("正在为账号 %s 设置新密码（至少 %d 位，三种字符类型）" % (current, MIN_LENGTH))
    first = _read_password("新密码：")
    second = _read_password("再输一次：")
    if first != second:
        print("两次输入不一致", file=sys.stderr)
        return 1
    try:
        save_account(current, first)
    except AuthError as exc:
        print("密码不符合要求：%s" % exc, file=sys.stderr)
        return 1
    print("密码已更新，所有已登录会话已失效。")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    action = argv[0] if argv else "help"
    if action == "init":
        return _cmd_init()
    if action == "set-password":
        return _cmd_set_password()
    if action == "show":
        account = load_account()
        print("账号：%s" % (account["username"] if account else "（尚未设置）"))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
