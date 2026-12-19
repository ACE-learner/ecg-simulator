# 超声心动图视频从哪里来，以及如何与 ECG 配对

> **版本说明（v1.5.0）**：工程现已新增“运动相位驱动的规则约束合成”：从真值轨迹提取机械进度、用 R0/R1 边界锁定显式 RR 约束的合成 ECG，并对全部 105 组真实序列运行运动/量化自动验证。请先看 [README](../README.md) 和 [运动约束验证报告](motion_pairing_validation_report.json)。下面的第 1、2 节仍准确说明超声来源和原始帧读取；第 3 节及其后的 `echo_sync`/`paired` 流程是 **v1.4 的独立时钟 + 单 R 锚点历史实现**，仍保留兼容及回归，但已不是桌面默认入口。即使新规则约束了下述合成的逐搏时基，它仍是工程合成夹具，不是临床电—机械耦合的证明。

## 1. 两路数据必须分别取得

`ecg_simulator` 的 ECGSYN 输出是一维电压随时间变化及 R 参考事件；心超视频是二维灰度图像随时间变化。心电采样不会产生心脏腔室或散斑画面，超声也不能自行给出真实同步 ECG。当前实验平台的两路来源为：

```text
路线 A：KU Leuven 公开模拟超声目录 ──► B 模式原始帧 + 心肌运动/形变真值
                                              │
路线 B：ECGSYN 独立生成 ──► 数字 ECG + R 参考时刻
                                              │
                     统一虚拟时间基准、R 锚定到帧、等窗重采样
                                              ▼
                            人工配对数据包 + PC 同步回放
```

“人工配对”指两条独立模拟路径通过明确规则放到一条时间线上；它不是同一患者同步采集，也不证明电信号与机械运动存在因果耦合。

## 2. 超声来源与磁盘实际结构

下载页：<https://doi.org/10.48804/XRJQK2>（KU Leuven RDR, V1）。研究数据标题为 *Synthetic ground-truth data for speckle tracking algorithms*，数据对应 105 组模拟 B 模式电影及运动/形变跟踪真值。当前已经下载并解压到 `D:\学习资料\data\database_2d_simulations_uffc`，原始大数组约 2 GB，和代码工程分开放。

实际读取的是以下结构，不是猜字段：

```text
database_2d_simulations_uffc/
└── data/<vendor>/<view>/<motion>/
    ├── im_sim.mat          # im_sim: original uint8 (height,width,frame)
    ├── ground_truth.mat    # X_gt: sparse trajectories; aha: segment labels
    └── info.mat             # info[0,0].x, info[0,0].y: image coordinate grids
```

- 7 个 vendor：ESAOTE、GE Vingmed Ultrasound、Hitachi Aloka Medical,Ltd、Philips Medical Systems、SAMSUNG MEDISON CO、Siemens、TOSHIBA_MEC_US。
- 3 个切面：A2C、A3C、A4C；5 个运动/冠脉标签：`laddist/ladprox/lcx/normal/rca`；组合共 105 组。
- `echo_sync.load_echo_clip()` 将 `im_sim` 转为连续 `(frame,height,width)`，像素仍是原始 uint8，不重采样、不拉伸、不改对比。`X_gt` 转为 `(frame,point,xyz)`，`aha` 得到与 180 个点对应的 1–6 标签，坐标从 `info` 读取。
- **全部105组**已经通过真实加载与默认配对测试：帧数50–72，共19种形状，每组180个真值槽位；11组后续帧含共2295个 NaN 真值标量，105组首帧完整。加载器保留 NaN，界面仅画有限点，ECG 配对照常。
- 数据集提供的是模拟帧序列；默认 `20 Hz` 是本软件的**播放/采样时间基准假设**，不是声称测得临床设备帧率。其它 fps 可通过参数选择并写入清单。

### 2.1 “视频”目前是什么形态

对项目最有用的是原始连续帧，已经实现为 GUI 中的 B 模式逐帧回放：`echo_frames.npy` 保存 `(N,H,W)` 原始帧，`echo_ground_truth.npz` 给各帧轨迹。播放器不靠重新生成图像，而是直接切换原始帧；同一时刻的 ECG 由共享时间轴插值/最近样本显示。参考静态总览在 [paired_overview.png](paired_overview.png)。

若后续需要常见 MP4 预览，可将 `echo_frames.npy` 按选定 fps 和固定灰度映射送入 OpenCV/FFmpeg；这只是容器编码，不是新数据源，并会引入编解码延迟。面向 HDMI → FPGA 时优先输出未压缩灰度帧/测试图案，不把压缩 MP4 当成高端口采集真值。当前没有实现 HDMI 输出或器端采集。

## 3. v1.4 历史方法：独立时钟 + 单 R 波锚点

> 本节入口只用于复现旧的 `paired_echo_ecg/v1` 数据包；新的默认入口、参数、输出与验收见 [README](../README.md) 第 2–5 节。

纯入口：

```powershell
cd D:\学习资料\ecg_simulator
py -3 -m ecg_simulator.echo_sync --dataset 'D:\学习资料\data\database_2d_simulations_uffc' --vendor ESAOTE --view A2C --motion normal --fps 20 --fs 500 --hr 60 --hr-std 1 --noise 0 --seed 1 --anchor-frame 0 --out .\outputs\paired_demo
```

也可直接双击 `launch_paired_gui.bat`，或打开平台后进入第二页签。API：`load_echo_clip → PairingParams → pair_echo_ecg → export_paired_recording`。

对选定序列，窗长 `T=n_frames/echo_fps`，锚点帧 `k` 的目标 `t_k=k/echo_fps`。生成器先在内部产生足够心搏，将某个模型 R 参考时刻整体平移到 `t_k`，对连续 ECG 做分数间隔线性插值，最后只导出 `[0,T)` 的 ECG 与窗内 R。不是逐帧随机生成 ECG，因此各 R 之间仍保留 ECGSYN 的节律轨迹。默认 ESAOTE/A2C/normal 的54帧、20 Hz得到2.7 s，500 Hz导出1350点，R参考约0、0.996、1.962 s，锚点误差0（验收≤1e-6 s）。

配对数据包：`echo_frames.npy`、`echo_ground_truth.npz`、`ecg.npy/.csv`、`r_events.csv`、`sync_pairs.csv`、`sync_overview.png`、`metadata.json`。每帧配对表给帧时刻、最近 ECG 样本、量化误差、前/最近 R、RR 相位；R 表给事件时刻/样本索引/所在显示帧及锚定标记。详细列语义见 README。

### 3.1 什么是严格的时序对应，当前到哪一步

1. **统一时钟已做**：ECG 第i样本 `i/fs`，超声第j帧 `j/fps`，共同零时刻；所有帧/R/锚点误差可导出复核。这是离线虚拟时间轴，不是硬件测量时钟。
2. **只做了一个基准点对齐**：默认 R 落在锚定帧；非零锚点、fps/fs/心率/HRV/噪声变化均通过数据契约自检。然而当前只选一个 R 锚点，其余搏间期来自 ECGSYN，并不逐个等于该超声序列的机械周期，也没有证明局部波形与心肌运动相位匹配。不能从“都画在同一个 t 上”推导出电—机械对应。
3. **下一阶段才做机械相位约束**：若要做更严格逐周期数据库，需从鲁汶运动/形变真值提取周期边界或相位，建立显式 RR/相位约束模型或适配器，评估每个R与目标机械相位的误差。现在不能把“时间轴上画在一起”宣称成临床同步、电—机械模型或已验证跟踪性能。
4. **评价真值边界**：超声运动/形变真值来自公开模拟数据；ECG及其R时刻是本项目合成参考，不是患者实测；未做临床验证，也未做自动ECG检测器在这条插值曲线上的检出率评价。

## 4. 从软件回放到 HDMI/FPGA：后续工作

1. 在 PC 模拟诊断仪中按固定时钟读取 `echo_frames.npy`；先输出测试彩条/帧计数图案验证 HDMI，再输出心脏序列。记录帧号、显示时刻、实际刷新率与丢帧。
2. 利用现有 R 表/时间戳设计数字 ECG 以太网包；硬件端需要接收、环形缓冲、时间戳与同步脉冲。协议需固定字节序、采样率、计数、校验与丢包策略。
3. 赛题 FPGA 平台后续做 HDMI 高质量采集、灰度提取、有效成像区、AXI/DMA/VDMA、缓存、ECG接收和软硬件时间闭环；这些尚未在本软件中完成。现有项目是独立 ECG 模拟器加公开心超序列，不应把已经能生成/播放图像误报为采集链路已通。
4. 软件层下一步可做逐周期电—机械配对、质量指标、GPU/多进程批处理、智能体工具注册与任务编排；当前平台是 Tk 桌面外壳+纯 Python API，未内嵌大模型代理。

## 5. 参考

- 数据集 DOI：<https://doi.org/10.48804/XRJQK2>；发布机构 KU Leuven RDR。数据源与再分发按其官方说明。
- ECGSYN：McSharry P.E. et al., *A dynamical model for generating synthetic electrocardiogram signals*, IEEE Trans. Biomed. Eng., 2003；本项目为非官方 Python 移植，GPL 来源与许可见工程 [LICENSE](../LICENSE)。
- 实现与验证：[README](../README.md)、[paired_validation_report.json](paired_validation_report.json)、[validation_report.md](validation_report.md)。
