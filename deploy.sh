#!/bin/bash
# 内网一键启动脚本（镜像已加载或同目录存在 asr-web-image.tar）
set -euo pipefail

cd "$(dirname "$0")"

IMAGE="asr-web:latest"
NAME="asr-web"
PORT="${PORT:-8000}"
TAR="asr-web-image.tar"
MODELS_DIR="${MODELS_DIR:-$(pwd)/models}"
LOGS_DIR="${LOGS_DIR:-$(pwd)/logs}"
DATA_HOST_DIR="${DATA_HOST_DIR:-$(pwd)/data}"

if ! command -v docker >/dev/null 2>&1; then
  echo "未找到 docker，请先按《部署说明》安装 docker" >&2
  exit 1
fi

if [ ! -f "$MODELS_DIR/damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx" ] \
   || [ ! -f "$MODELS_DIR/punc_pt/model.pt" ]; then
  echo "模型目录不完整：$MODELS_DIR" >&2
  echo "需要包含 damo/ 与 punc_pt/，请把交付包中的 models 目录与本脚本放在同一层，或用 MODELS_DIR=/path/to/models 指定" >&2
  exit 1
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  if [ -f "$TAR" ]; then
    echo "[deploy] 加载镜像 $TAR ..."
    docker load -i "$TAR"
  else
    echo "镜像 $IMAGE 不存在，且当前目录没有 $TAR" >&2
    exit 1
  fi
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true

# 宿主机设置了这些变量就透传给容器
ENV_ARGS=()
for var in MAX_UPLOAD_MB MAX_CONCURRENCY ASR_CHUNK_SECONDS ASR_MODEL_THREADS \
           ASR_DECODER_THREADS RETENTION_DAYS DISK_WATERMARK_GB CLEANUP_AT \
           AUTH_IDLE_HOURS FUNASR_RECOVER_TIMEOUT \
           SENTENCE_GAP_MS SENTENCE_MAX_CHARS \
           PUNC_THREADS QUIET_RMS_THRESHOLD CHUNK_SPLIT_DEPTH CHUNK_PAD_SECONDS \
           UPLOAD_CHUNK_MB UPLOAD_IDLE_HOURS UPLOAD_RESERVE_MB; do
  val="${!var:-}"
  if [ -n "$val" ]; then
    ENV_ARGS+=(-e "$var=$val")
  fi
done

mkdir -p "$LOGS_DIR" "$DATA_HOST_DIR"

echo "[deploy] 启动容器，端口 ${PORT} -> 8000"
docker run -d --name "$NAME" --restart=always \
  -p "${PORT}:8000" \
  -v "$MODELS_DIR:/workspace/models:ro" \
  -v "$LOGS_DIR:/var/log/asr-web" \
  -v "$DATA_HOST_DIR:/data" \
  --log-opt max-size=50m --log-opt max-file=3 \
  ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} \
  "$IMAGE" >/dev/null

echo "[deploy] 等待服务就绪（模型加载约需 30-60 秒）..."
for _ in $(seq 1 100); do
  STATUS=$(docker inspect -f '{{.State.Health.Status}}' "$NAME" 2>/dev/null || echo starting)
  if [ "$STATUS" = "healthy" ]; then
    echo "[deploy] 服务已就绪：http://<本机IP>:${PORT}"
    echo "[deploy] 错误日志：${LOGS_DIR}/<年>/<年>-<月>/<年>-<月>-<日>.log"
    echo "[deploy] 数据目录：${DATA_HOST_DIR}（上传源文件、任务数据库、历史字幕）"
    if [ ! -f "$DATA_HOST_DIR/auth.json" ]; then
      echo "[deploy] 首次部署，正在生成登录账号 ..."
      docker exec "$NAME" /opt/venv/bin/python -m app.auth init || true
    else
      echo "[deploy] 登录账号已存在；改密码：docker exec -it $NAME /opt/venv/bin/python -m app.auth set-password"
    fi
    exit 0
  fi
  if [ "$STATUS" = "unhealthy" ]; then
    echo "[deploy] 容器健康检查失败，请查看日志：docker logs -f ${NAME}" >&2
    exit 1
  fi
  sleep 3
done

echo "[deploy] 服务未在预期时间内就绪，请查看日志：docker logs -f ${NAME}" >&2
exit 1
