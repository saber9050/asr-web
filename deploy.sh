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

die() {
  echo "[deploy] $*" >&2
  exit 1
}

# ---------- 前置检查 ----------
command -v docker >/dev/null 2>&1 || die "未找到 docker，请先按《部署说明》第三节安装 docker"

if ! docker info >/dev/null 2>&1; then
  if [ "$(id -u)" -ne 0 ] && sudo -n docker info >/dev/null 2>&1; then
    die "当前用户没有 docker 权限，请用 sudo 运行：sudo ./deploy.sh"
  fi
  die "无法连接 docker（daemon 未启动或 socket 权限不足）。请用 sudo 运行，或把当前用户加入 docker 组后重新登录"
fi

SEC_OPTS="$(docker info --format '{{json .SecurityOptions}}' 2>/dev/null || true)"
USERNS=0
if printf '%s' "$SEC_OPTS" | grep -q 'name=userns'; then
  USERNS=1
fi

if [ ! -f "$MODELS_DIR/damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model_quant.onnx" ] \
   || [ ! -f "$MODELS_DIR/punc_pt/model.pt" ] \
   || [ ! -f "$MODELS_DIR/campplus/campplus_cn_common.bin" ] \
   || [ ! -f "$MODELS_DIR/fsmn_vad/model.pt" ]; then
  echo "[deploy] 模型目录不完整：$MODELS_DIR" >&2
  echo "         需要包含 damo/、punc_pt/、campplus/ 与 fsmn_vad/，请把交付包中的 models 目录与本脚本放在同一层，" >&2
  echo "         或用 MODELS_DIR=/path/to/models 指定" >&2
  exit 1
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  [ -f "$TAR" ] || die "镜像 $IMAGE 不存在，且当前目录没有 $TAR"
  echo "[deploy] 加载镜像 $TAR ..."
  docker load -i "$TAR" >/dev/null || die "镜像加载失败，请确认 $TAR 完整"
fi

mkdir -p "$LOGS_DIR" "$DATA_HOST_DIR" 2>/dev/null \
  || die "无法创建数据/日志目录：$DATA_HOST_DIR $LOGS_DIR（请检查父目录权限或是否只读）"

# 用镜像本身做一次挂载可写自检，能一并覆盖 userns / SELinux / NFS / 属主问题
if ! docker run --rm --network none --entrypoint sh \
      -v "$DATA_HOST_DIR:/data" -v "$LOGS_DIR:/var/log/asr-web" \
      "$IMAGE" -c 'touch /data/.deploy_test && rm -f /data/.deploy_test && touch /var/log/asr-web/.deploy_test && rm -f /var/log/asr-web/.deploy_test' >/dev/null 2>&1; then
  echo "[deploy] 挂载目录不可写，容器将无法启动：" >&2
  echo "         data: $DATA_HOST_DIR" >&2
  echo "         logs: $LOGS_DIR" >&2
  if [ "$USERNS" = "1" ]; then
    echo "         检测到 docker 启用了 userns-remap：容器 root 被映射为普通 UID，导致挂载目录不可写。" >&2
    echo "         处理：在 /etc/docker/daemon.json 去掉 userns-remap 后 systemctl restart docker" >&2
  else
    echo "         请确认目录不是只读文件系统、不是带 root_squash 的 NFS，并可用 sudo chown -R 0:0 校正属主" >&2
  fi
  exit 1
fi
if [ "$USERNS" = "1" ]; then
  echo "[deploy] 注意：docker 启用了 userns-remap，本次挂载自检已通过，如以后重建目录需保持对映射 UID 可写" >&2
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true

# 宿主机设置了这些变量就透传给容器
ENV_ARGS=()
for var in MAX_UPLOAD_MB MAX_CONCURRENCY ASR_CHUNK_SECONDS ASR_MODEL_THREADS \
           ASR_DECODER_THREADS RETENTION_DAYS DISK_WATERMARK_GB CLEANUP_AT \
           AUTH_IDLE_HOURS FUNASR_RECOVER_TIMEOUT \
           SENTENCE_GAP_MS SENTENCE_MAX_CHARS SPEAKER_COUNT SPK_TIMEOUT \
           SPK_WINDOW_SECONDS SPK_WINDOW_SHIFT_SECONDS SPK_MIN_TURN_MS SPK_ISOLATED_MS \
           SPK_MERGE_COS SPK_AUTO_MARGIN SPK_MAX_SPEAKERS SPK_MIN_SILENCE_SECONDS SPK_MIN_SPEECH_SECONDS \
           SPK_SPEECH_THRESHOLD \
           PUNC_THREADS QUIET_RMS_THRESHOLD CHUNK_SPLIT_DEPTH CHUNK_PAD_SECONDS \
           UPLOAD_CHUNK_MB UPLOAD_IDLE_HOURS UPLOAD_RESERVE_MB; do
  val="${!var:-}"
  if [ -n "$val" ]; then
    ENV_ARGS+=(-e "$var=$val")
  fi
done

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
