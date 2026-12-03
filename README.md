# 跌倒监测系统 v2.2（摄像头主判 + WS63 雷达辅助）

基于 v2 方案构建的可直接运行的 PC 端多模态跌倒监测系统：
- **摄像头主判与多目标跟踪**（`pc/camera_source.py`）：支持本机外接 USB 摄像头（默认索引 `1`，支持拔插自动重连）、WiFi RTSP/MJPEG 摄像头、本地视频文件；使用 `YOLOv8n-pose`（CUDA FP16 + ByteTrack 多目标追踪，避免多人串帧假速度）+ 多判据状态机（宽高比 `w/h`、单侧遮挡鲁棒躯干角、髋部垂直速度、正/背向轴向缩高补盲、关键点丢失兜底 + 慢躺区分 + 1.2s 抗反光抖动容忍 + 坐起恢复），支持**安全区 ROI 框选屏蔽**与**隐私骨骼模式**。
- **雷达接收与规则复用**（`fall_recog/` + `pc/udp_source.py` + `pc/serial_udp_bridge.py`）：UDP `9001` 端口接收 WS63 原始帧（支持单条/多行批量 `[RADAR_SAMPLE]` 文本与 JSON），新增低 SNR 干扰过滤、冲击过期窗口、多帧防抖起身恢复及包频/SNR 实时诊断。
- **双模融合仲裁**（`pc/fusion.py`）：滑动 2s 时间窗口双确认、`radar_veto` 否决记录、5s 雷达超时自动 `DEGRADED` 降级单摄像头模式（自动写入时间线、日志、SSE 推送与快照留证）。
- **Web 监控面板与告警联动**（`pc/server.py` + `pc/web/index.html` + `pc/alerts.py`）：支持**标准模式（3s/8s）↔ 快速演示模式（1s/3s）**双模同步热切换、**隐私骨骼开关**、画面拖拽框选安全区、**实时特征波形图**、**同步录制视频 + 精确帧时间戳 + 雷达日志**（支持 `M` 键一键打点 `fall_start_s` 与放弃录制）、**alarm / veto 自动抓拍留证**、可选 **Webhook（钉钉/飞书/企业微信）+ 本机语音播报**，以及外部 `config.json` 持久化热配置。

## 快速启动

直接双击 `start.bat` 即可一键启动（自动探测已装依赖的 Python，4 秒后自动打开监控页面），或在终端传参：

```powershell
# 1. 默认启动（读取 config.json，默认外接 USB 摄像头 index 1 + UDP 9001 + Web 8000）
.\start.bat
# 或 PowerShell:
.\start.ps1

# 2. 快速演示模式启动（摄像头 + 雷达同步 1s 疑似 / 3s 报警）
.\start.bat --profile demo

# 3. 查看本机摄像头索引列表
.\start.bat --list-cameras

# 4. 切换为笔记本自带摄像头 (index 0)、WiFi RTSP/MJPEG 摄像头或本地视频
.\start.bat --source 0
.\start.bat --source "rtsp://admin:密码@192.168.1.60:554/stream2"
.\start.bat --source "http://192.168.43.1:8080/video"
.\start.bat --source "test_fall.mp4"

# 5. 开启隐私骨骼模式 / 本地语音播报 / 本地 OpenCV 预览
.\start.bat --privacy --voice --show-cv
```

启动后在浏览器打开 `http://127.0.0.1:8000`（手机连同一热点时，打开终端或页面顶栏显示的局域网 IP 地址）。

## WS63 板端接入（WiFi UDP 或串口兜底）

向 PC IP 的 UDP `9001` 端口发送任意一种格式即可：

```text
[RADAR_SAMPLE] gear=2 rng=1.85 vel=-1.20 snr=18.5 hm=1
```

或 JSON：

```json
{"gear": 2, "rng": 1.85, "vel": -1.20, "snr": 18.5, "human": 1}
```

如果 WS63 WiFi UDP 固件尚未烧录，可先用串口转 UDP 桥接脚本把板子串口日志转发到本地 `9001` 端口：

```powershell
python -m pc.serial_udp_bridge --list-ports
python -m pc.serial_udp_bridge --port COM3 --baud 115200
```

也可以不接板子直接模拟雷达跌倒包测试融合效果：

```powershell
python -m pc.udp_source --simulate-fall
python -m pc.udp_source --simulate-alarm
```

## 同步采数与消融实验表（方案第 10 节）

1. 在监控网页右侧「同步采数录制」区选择场景（`真跌倒 / 躺沙发 / 坐下弯腰 / 正常走动 / 空场景`），点击**开始同步录制**。
2. 若录制真跌倒，可在人倒地瞬间点击**标记跌倒瞬间 (M)**（或直接按键盘 `M` 键）自动记录精确 `fall_start_s`；若录废可点击**放弃本段**；完成后点**停止保存**。
3. 系统自动把原视频 `.mp4`、逐帧精确时间戳 `*_frames.jsonl`、同时间轴雷达日志 `*_radar.jsonl` 存入 `datasets/recorded/` 并追加到 `datasets/recorded/manifest.csv`。
4. 采完 10–15 段后一键生成消融对比表：

```powershell
python -m pc.eval_ablation --manifest datasets/recorded/manifest.csv --profile standard
```

## 测试

双击或运行自动探测 Python 环境的测试脚本：

```powershell
.\test.bat
```
