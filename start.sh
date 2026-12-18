#!/bin/bash
# 单容器内启动三个进程：
#   1) funasr ASR 服务（VAD + 识别，不带标点模型，端口 10095）
#   2) Python 模型服务（FunASR ct-punc 标点 + CAM++ 说话人分离，端口 10097）
#   3) Web 服务（前台，端口 8000）
# 两个后台进程都有守护，意外退出会自动拉起。
set -euo pipefail

ASR_BIN=/workspace/FunASR/runtime/websocket/build/bin/funasr-wss-server
ASR_PORT=10095
PUNC_PORT="${PUNC_PORT:-10097}"
ASR_PID_FILE=/tmp/asr.pid
PUNC_PID_FILE=/tmp/punc.pid
MODEL_ROOT=/workspace/models
MODEL_DIR="${MODEL_DIR:-damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx}"
VAD_DIR="${VAD_DIR:-damo/speech_fsmn_vad_zh-cn-16k-common-onnx}"
PUNC_MODEL_DIR="${PUNC_MODEL_DIR:-/workspace/models/punc_pt}"
# 错误日志目录：与 Python 侧 errlog 保持一致，按 年/年-月/年-月-日.log 归档
LOG_DIR="${LOG_DIR:-/var/log/asr-web}"

log_event() {
  local ts day dir
  ts=$(date '+%Y-%m-%d %H:%M:%S')
  day=$(date '+%Y-%m-%d')
  dir="$LOG_DIR/${day:0:4}/${day:0:7}"
  mkdir -p "$dir" 2>/dev/null || return 0
  printf '%s [runtime] %s\n' "$ts" "$*" >>"$dir/$day.log" 2>/dev/null || true
}

mkdir -p "$LOG_DIR" "${DATA_DIR:-/data}/uploads" "${DATA_DIR:-/data}/work" "${DATA_DIR:-/data}/tmp/uploads"

ASR_EXIT_FILE=/tmp/asr.exit
PUNC_EXIT_FILE=/tmp/punc.exit

start_asr() {
  (
    set +e
    cd "$(dirname "$ASR_BIN")" || exit 1
    "$ASR_BIN" \
      --download-model-dir "$MODEL_ROOT" \
      --model-dir "$MODEL_DIR" \
      --vad-dir "$VAD_DIR" \
      --punc-dir "" \
      --itn-dir "" --lm-dir "" \
      --port "$ASR_PORT" --certfile "" --keyfile "" \
      --decoder-thread-num "${ASR_DECODER_THREADS:-4}" \
      --io-thread-num "${ASR_IO_THREADS:-1}" \
      --model-thread-num "${ASR_MODEL_THREADS:-1}"
    echo $? > "$ASR_EXIT_FILE"
  ) &
  echo $! > "$ASR_PID_FILE"
}

start_punc() {
  (
    set +e
    PUNC_MODEL_DIR="$PUNC_MODEL_DIR" PUNC_PORT="$PUNC_PORT" \
      /usr/local/bin/python3 /punc_server.py
    echo $? > "$PUNC_EXIT_FILE"
  ) &
  echo $! > "$PUNC_PID_FILE"
}

exit_code() {
  local file=$1
  if [ -f "$file" ]; then
    cat "$file"
  else
    echo "?"
  fi
}

alive() {
  local pid
  pid=$(cat "$1" 2>/dev/null || echo 0)
  [ -n "$pid" ] && [ "$pid" != "0" ] || return 1
  local state
  state=$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)
  [ -n "$state" ] && [ "$state" != "Z" ]
}

wait_port() {
  local pidfile=$1 port=$2
  for _ in $(seq 1 200); do
    if ! alive "$pidfile"; then
      return 1
    fi
    if (echo > "/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
      return 0
    fi
    sleep 2
  done
  return 1
}

wait_punc() {
  for _ in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:${PUNC_PORT}/health" 2>/dev/null | grep -q '"ready": true'; then
      return 0
    fi
    if ! alive "$PUNC_PID_FILE"; then
      return 1
    fi
    sleep 2
  done
  return 1
}

start_asr
start_punc

echo "[start] 等待 ASR 服务就绪 ..."
if ! wait_port "$ASR_PID_FILE" "$ASR_PORT"; then
  echo "[start] ASR 服务启动失败" >&2
  log_event "ASR 服务启动失败，容器退出"
  exit 1
fi
echo "[start] ASR 服务就绪（${ASR_PORT}）"

if wait_punc; then
  echo "[start] 标点服务就绪（${PUNC_PORT}）"
else
  echo "[start] 标点服务未就绪，将按停顿补标点" >&2
  log_event "标点服务未就绪，降级为按停顿补标点"
fi

# 守护：ASR 每次崩溃都重启；标点服务退出也重启
(
  while true; do
    sleep 5
    if ! alive "$ASR_PID_FILE"; then
      code=$(exit_code "$ASR_EXIT_FILE")
      rm -f "$ASR_EXIT_FILE"
      echo "[supervisor] ASR 进程退出（exit=$code），重启中" >&2
      log_event "ASR 进程意外退出（exit=$code），正在重启"
      start_asr
      if wait_port "$ASR_PID_FILE" "$ASR_PORT"; then
        echo "[supervisor] ASR 已恢复"
        log_event "ASR 进程已恢复"
      else
        log_event "ASR 进程重启失败（exit=$(exit_code "$ASR_EXIT_FILE")）"
      fi
    fi
    if ! alive "$PUNC_PID_FILE"; then
      code=$(exit_code "$PUNC_EXIT_FILE")
      rm -f "$PUNC_EXIT_FILE"
      echo "[supervisor] 标点服务退出（exit=$code），重启中" >&2
      log_event "标点服务意外退出（exit=$code），正在重启"
      start_punc
      if wait_punc; then
        echo "[supervisor] 标点服务已恢复"
        log_event "标点服务已恢复"
      else
        log_event "标点服务重启失败（exit=$(exit_code "$PUNC_EXIT_FILE")）"
      fi
    fi
  done
) &
SUPERVISOR_PID=$!

cleanup() {
  kill "$SUPERVISOR_PID" 2>/dev/null || true
  kill "$(cat "$ASR_PID_FILE" 2>/dev/null || echo 0)" 2>/dev/null || true
  kill "$(cat "$PUNC_PID_FILE" 2>/dev/null || echo 0)" 2>/dev/null || true
}
trap cleanup EXIT

cd /app
exec /opt/venv/bin/uvicorn app.main:app \
  --host 0.0.0.0 --port "${WEB_PORT:-8000}" \
  --timeout-keep-alive 75 --no-server-header
