# 视频转文字（ASR Web）

基于 FunASR 离线运行时的「视频 / 音频 → 文字」服务：上传文件后自动抽取音轨、语音识别、标点恢复，在线查看分句与时间轴，并导出 SRT / TXT。

单镜像、单容器、内网离线部署，适合无外网的内部环境。

## 功能

- **大文件上传**：8MB 分片、边收边写（整文件只落盘一份）、断点续传、上传进度
- **类型校验**：只接受视频 / 音频，页面上传前拦截，后端返回 415；音频（mp3/wav/m4a 等）可直接转写
- **离线识别**：FunASR Paraformer（带逐字时间戳）+ FSMN-VAD；标点由 Python FunASR `ct-punc` 做纯文本后处理
- **说话人区分**：FSMN-VAD（模型不可用时退回能量 VAD）+ CAM++ 声纹向量 + 全局谱聚类 + 短话轮时域平滑，自动按话轮标注「说话人1 / 说话人2 …」；导出的 TXT 与页面按话轮带说话人标签（SRT 保持纯字幕）
- **崩溃自愈**：识别进程守护重启 + 低音量降噪 / 静音化 / 切半重试 + 占位符兜底，任务不会因个别片段失败
- **持久化**：任务与字幕存 SQLite，源文件按 `data/uploads/<任务ID>/` 存放，换容器 / 重启不丢
- **保留策略**：源文件默认保留 30 天，到期只删文件、保留任务记录与字幕；磁盘水位不足时最旧优先清理
- **登录鉴权**：PBKDF2 密码哈希、服务端会话（8 小时空闲过期）、连续失败限流；页面上没有改密入口，只能命令行修改
- **按天错误日志**：`logs/<年>/<年>-<月>/<年>-<月>-<日>.log`
- **任务操作**：重试、删除（含上传中任务）、下载 SRT / TXT、复制全文、时间轴定位

## 架构

```
浏览器
  │ HTTP (8000)
  ▼
FastAPI / uvicorn ── SQLite(data/jobs.db、auth.db) + 文件(data/uploads)
  │
  ├── funasr-wss-server   ws://127.0.0.1:10095   VAD + Paraformer（C++ 运行时）
  └── punc_server         http://127.0.0.1:10097 Python ct-punc 标点 + CAM++ 说话人分离
```

三个进程由 `start.sh` 在同一容器内守护：ASR 或标点进程异常退出会被自动拉起，Web 服务为前台进程。

## 目录结构

```
asr-web/
├── app/
│   ├── main.py           FastAPI 入口：鉴权中间件、上传、任务、字幕导出
│   ├── auth.py           PBKDF2 哈希、弱口令校验、会话、改密 CLI
│   ├── uploads.py        分片上传会话（断点续传、空闲清理）
│   ├── jobs.py           SQLite 任务存储、转写编排、保留策略与清理
│   ├── transcriber.py    抽音频、切片、降噪/静音化/切半重试、占位符
│   ├── subtitles.py      断句、SRT/TXT 生成
│   ├── asr_client.py     funasr WebSocket 客户端
│   ├── punc_client.py    标点服务客户端
│   ├── spk_client.py     说话人分离接口客户端
│   ├── errlog.py         按天错误日志
│   ├── config.py         全部配置（环境变量）
│   └── static/           index.html、login.html
├── Dockerfile            含 funasr 运行时崩溃补丁（构建时自动打）
├── start.sh              容器内三进程启动与守护
├── punc_server.py        Python 模型服务（标点 + 说话人分离，127.0.0.1:10097）
├── deploy.sh             一键部署：挂载 models/data/logs、初始化账号、等待健康
├── build_offline.sh      构建并导出离线镜像 tar
├── requirements.txt      Web 侧 Python 依赖
└── 部署说明.txt           面向现场的详细部署与运维手册
```

`models/`、`data/`、`logs/`、`asr-web-image.tar` 不入库（见 `.gitignore`）。

## 快速开始

### 1. 准备模型（不入库，需自行下载）

需要以下模型，放到 `models/` 下：

| 路径 | 用途 | ModelScope |
|---|---|---|
| `models/damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx` | 识别 + 时间戳（ONNX 量化） | 同名模型 |
| `models/damo/speech_fsmn_vad_zh-cn-16k-common-onnx` | 语音端点检测 | 同名模型 |
| `models/punc_pt` | 标点恢复（Python FunASR ct-punc） | `ct-punc` 系列 |
| `models/campplus` | 说话人声纹嵌入（CAM++，约 27MB） | `iic/speech_campplus_sv_zh-cn_16k-common` |
| `models/fsmn_vad` | 说话人分离用的语音端点检测（PyTorch 版 FSMN-VAD，约 1.7MB） | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` |

```bash
pip install modelscope
python - <<'PY'
from modelscope import snapshot_download
snapshot_download('damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx',
                  cache_dir='models')
snapshot_download('damo/speech_fsmn_vad_zh-cn-16k-common-onnx', cache_dir='models')
snapshot_download('iic/speech_campplus_sv_zh-cn_16k-common', cache_dir='models')
snapshot_download('iic/speech_fsmn_vad_zh-cn-16k-common-pytorch', cache_dir='models')
PY
mv models/iic/speech_campplus_sv_zh-cn_16k-common models/campplus
mv models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch models/fsmn_vad
```

`deploy.sh` 会校验 `models/damo/.../model_quant.onnx`、`models/punc_pt/model.pt`、`models/campplus/campplus_cn_common.bin` 与 `models/fsmn_vad/model.pt` 是否存在。

### 2. 构建镜像

```bash
./build_offline.sh        # docker build + docker save，产出 asr-web-image.tar
```

基础镜像为 `registry.cn-hangzhou.aliyuncs.com/funasr_repo/funasr:funasr-runtime-sdk-cpu-0.4.7`。
构建时会自动给运行时源码 `runtime/onnxruntime/src/funasrruntime.cpp` 打时间戳空指针补丁并重编 `libfunasr.so`（见「已知限制」）。

### 3. 部署

```bash
chmod +x deploy.sh
sudo ./deploy.sh
```

脚本会加载镜像、启动容器（挂载 `models`、`data`、`logs`）、等待健康检查通过，并在首次部署时生成登录账号与随机强密码打印到终端。

浏览器访问 `http://<内网IP>:8000`，未登录会跳转到 `/login`。

## 配置

全部通过环境变量覆盖，`deploy.sh` 会透传下表变量（其余可用 `docker run -e` 传入）。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MAX_UPLOAD_MB` | `8192` | 单文件上传上限，0 表示不限 |
| `UPLOAD_CHUNK_MB` | `8` | 前端分片大小（MB） |
| `UPLOAD_IDLE_HOURS` | `24` | 未完成上传会话保留时长 |
| `UPLOAD_RESERVE_MB` | `2048` | 上传时至少保留的空闲磁盘（MB），不足返回 507 |
| `RETENTION_DAYS` | `30` | 源文件保留天数（从上传时间算） |
| `DISK_WATERMARK_GB` | `20` | 每日清理时的磁盘水位 |
| `CLEANUP_AT` | `03:30` | 每日清理时刻（HH:MM） |
| `AUTH_IDLE_HOURS` | `8` | 登录会话空闲过期小时数 |
| `MAX_CONCURRENCY` | `1` | 同时转写任务数 |
| `ASR_MODEL_THREADS` / `ASR_DECODER_THREADS` | `1` / `4` | 识别实例 / 解码线程 |
| `PUNC_THREADS` | `2` | 标点模型线程数 |
| `ASR_CHUNK_SECONDS` | `120` | 单次送入识别的音频时长（最小 30） |
| `CHUNK_PAD_SECONDS` | `0.5` | 每片前后补静音秒数 |
| `CHUNK_SPLIT_DEPTH` | `1` | 崩溃后切半重试层数 |
| `QUIET_RMS_THRESHOLD` | `600` | 低音量窗口 RMS 阈值 |
| `FUNASR_RECOVER_TIMEOUT` | `180` | 识别进程崩溃后等待恢复秒数 |
| `SENTENCE_GAP_MS` / `SENTENCE_MAX_CHARS` | `1200` / `40` | 断句静音阈值 / 单句最大字数 |
| `SPEAKER_COUNT` | `0` | 说话人数：0 自动估计；>0 强制按指定人数聚类 |
| `SPK_TIMEOUT` | `1800` | 说话人分离请求超时秒数（固定上限） |
| `SPK_WINDOW_SECONDS` / `SPK_WINDOW_SHIFT_SECONDS` | `2.25` / `1.125` | 声纹分析窗长度 / 滑动步长（秒） |
| `SPK_MIN_TURN_MS` / `SPK_ISOLATED_MS` | `400` / `600` | 短话轮并入相邻话轮 / 孤立短片段合并阈值（毫秒，0 关闭该步） |
| `SPK_MERGE_COS` / `SPK_AUTO_MARGIN` | `0.65` / `0.03` | 自动聚类质心合并阈值 / 人数选择简约惩罚 |
| `SPK_MAX_SPEAKERS` | `6` | 自动人数估计的校正搜索上界（非硬上限：校正未生效且簇间差异大时，最终人数可能超过该值） |
| `SPK_MIN_SILENCE_SECONDS` / `SPK_MIN_SPEECH_SECONDS` | `0.35` / `0.4` | VAD 语音段合并停顿阈值 / 最短语音段（秒） |
| `SPK_SPEECH_THRESHOLD` | `0.012` | 能量 VAD 回退的语音判定 RMS 阈值（仅 FSMN-VAD 不可用时生效） |

## 接口摘要

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/login` / `/api/logout` | 登录 / 退出（Cookie 会话） |
| GET | `/api/session` | 当前账号 |
| POST | `/api/uploads` | 创建上传会话 `{filename,size}` |
| PUT | `/api/uploads/{id}?offset=N` | 追加分片（原始字节流） |
| GET / DELETE | `/api/uploads/{id}` | 查询已接收字节 / 丢弃会话 |
| POST | `/api/uploads/{id}/complete` | 校验长度并创建转写任务 |
| GET | `/api/jobs`、`/api/jobs/{id}` | 任务列表 / 详情（含字幕结果） |
| POST | `/api/jobs/{id}/retry` | 重试失败任务 |
| DELETE | `/api/jobs/{id}` | 删除任务（文件 + 记录） |
| GET | `/api/jobs/{id}/srt`、`/txt` | 导出字幕（SRT 纯字幕；TXT 按话轮带说话人前缀） |
| GET | `/api/health` | 公开，仅返回 `{"status":"ok"}` |
| GET | `/api/health/detail` | 需登录，返回识别/标点/说话人状态、磁盘等 |

除 `/login`、`/api/login`、`/api/health` 外，所有页面与接口都需要登录。

## 运维

```bash
# 日志
sudo docker logs -f asr-web
tail -f logs/2026/2026-12/2026-12-15.log

# 修改登录密码（页面上没有入口）
sudo docker exec -it asr-web /opt/venv/bin/python -m app.auth set-password

# 备份业务数据（任务、字幕、源文件、凭据）；容器以 root 写入，需 sudo
sudo tar czf asr-web-data-$(date +%F).tar.gz data

# 查看清理记录
sudo docker logs asr-web | grep cleanup
```

密码策略：≥12 位、≤128 位，含大小写字母 / 数字 / 符号中至少三类，不含账号名、常见弱口令片段、4 个及以上连续重复字符或 `1234`/`qwer` 类序列。

## 已知限制

1. **基础镜像与运行时补丁**：`funasr-runtime-sdk-cpu-0.4.7` 的 C++ 运行时在「识别结果时间戳为空」时会 `size_t` 下溢并触发 SIGSEGV。上游 main 分支已修复。本项目在镜像构建阶段用 `sed` 给 `funasrruntime.cpp` 打同样的边界补丁并重编 `libfunasr.so`，因此镜像构建会多花十几秒。
2. **仅 CPU 推理**，需要 AVX2；实测长视频 RTF 约 0.1～0.2，常驻内存约 2.3～2.6GB。
3. **单账号**，无邮箱找回；忘记密码只能登录服务器执行 `set-password`。
4. **内网 HTTP 直连**：会话 Cookie 未设置 `Secure`，如需公网/跨网段暴露，请在前面加 HTTPS 反向代理并自行加固。
5. 模型文件不入库，需按「快速开始」自行准备。
6. **说话人区分为匿名分组**：只能给出录音内的 `说话人1/2/...`，不能识别真实姓名；重叠说话、音色相近、背景噪声或人数较多（约 6～8 人以上）时准确率会下降。自动人数估计不准时可用 `SPEAKER_COUNT` 强制指定；旧任务或说话人服务不可用时结果不带说话人标签，TXT 退回纯文本。

## License

暂未指定 License。如需开源使用，请先补充许可证文件。
