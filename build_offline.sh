#!/bin/bash
# 联网机执行：构建镜像并导出为离线 tar 包
set -euo pipefail

cd "$(dirname "$0")"

IMAGE="asr-web:latest"
TAR="asr-web-image.tar"

echo "[build] 构建镜像（模型已放在 models/damo 下随镜像打包，构建期无需下载模型）..."
docker build -t "$IMAGE" .

echo "[build] 导出镜像到 $TAR ..."
docker save -o "$TAR" "$IMAGE"

ls -lh "$TAR"
echo "[build] 完成。把 $TAR、models 目录、deploy.sh、部署说明.txt 一起拷到内网机器。"
