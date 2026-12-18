# 视频转文字单容器镜像
# 基础镜像已自带：funasr C++ 运行时（离线/流式二进制）、python3.8、ffmpeg
FROM registry.cn-hangzhou.aliyuncs.com/funasr_repo/funasr:funasr-runtime-sdk-cpu-0.4.7

ENV FFMPEG_HOME=/workspace/ffmpeg-master-latest-linux64-gpl-shared \
    PATH=/workspace/ffmpeg-master-latest-linux64-gpl-shared/bin:/usr/local/bin:/usr/bin:/bin \
    FUNASR_WS_URL=ws://127.0.0.1:10095 \
    DATA_DIR=/data \
    LOG_DIR=/var/log/asr-web \
    PYTHONUNBUFFERED=1

# 修复 funasr C++ 运行时的时间戳解析崩溃（上游 main 已修复的同一处缺陷）：
#   for(int i=0; i<msg_stamp.size()-1; i+=2)
# 当时间戳列表为空时 size_t 下溢，循环访问空 vector 的 data()（nullptr）触发 SIGSEGV。
# 改为 i+1 < size() 后，空列表不会进入循环；只重编 funasrruntime.cpp，约十几秒。
RUN sed -i 's/for(int i=0; i<msg_stamp.size()-1; i+=2){/for(int i=0; i+1<(int)msg_stamp.size(); i+=2){/g' \
        /workspace/FunASR/runtime/onnxruntime/src/funasrruntime.cpp \
 && echo "已打补丁处数: $(grep -c 'i+1<(int)msg_stamp.size()' /workspace/FunASR/runtime/onnxruntime/src/funasrruntime.cpp)" \
 && cd /workspace/FunASR/runtime/websocket/build \
 && (make -j"$(nproc)" >/tmp/build.log 2>&1 && tail -3 /tmp/build.log || (tail -40 /tmp/build.log; exit 1)) \
 && ls -l src/libfunasr.so

# Web 依赖装进独立 venv，避免污染镜像自带的 funasr / modelscope 环境
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -i ${PIP_INDEX_URL} --upgrade pip \
 && /opt/venv/bin/pip install --no-cache-dir -i ${PIP_INDEX_URL} \
      fastapi uvicorn python-multipart websockets==12.0

# 模型不打进镜像：部署时把 models（damo / punc_pt / campplus / fsmn_vad）挂载到 /workspace/models
# 好处：镜像更小、换模型不用重建、构建无需联网
VOLUME ["/workspace/models"]

WORKDIR /app
COPY app /app/app
COPY punc_server.py /punc_server.py
COPY start.sh /start.sh
RUN chmod +x /start.sh && mkdir -p /var/log/asr-web /data/uploads /data/work /data/tmp/uploads

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/health | grep -q '"status":"ok"' || exit 1

ENTRYPOINT ["/start.sh"]
