# 多模态心血管数据实验平台 · v1.6

这是一个可独立运行、也可嵌入其他 Python/Tk 程序的桌面实验原型。它把 **KU Leuven 模拟超声心肌运动** 变成一个可检查的机械相位坐标，再用这个相位约束合成心电的逐搏间期，最后把两路合成数据放到同一虚拟时钟上回放、导出和校验。

> **定位：运动驱动的合成配对夹具，不是临床真值。** 当前没有训练神经网络，也不是从 ECG 预测超声运动。信息主链是 **超声运动真值轨迹 → 机械相位 → 逐搏 RR 约束 ECGSYN → 自动校验与回放**。超声影像来自鲁汶公开数据库，ECG 是规则约束下的合成信号；电生理形态与机械相位的关系尚未经过临床电—机械映射验证。`T_loop` 是人为指定的机械循环时基，不是从病人身上测到的心率。

![多模态心血管数据实验平台：运动约束合成、真值叠加与共享时间游标](docs/platform_screenshot.png)

## 1. 直接打开软件

工程根目录为 `D:\学习资料\ecg_simulator`。入口都通过自身位置定位包，不依赖固定盘符。

| 入口 | 用途 |
|---|---|
| **[launch_platform.bat](launch_platform.bat)** | 推荐。打开多模态桌面平台：Tab 1 是独立的 ECGSYN 波形生成器；Tab 2 是运动相位约束的超声–ECG 合成配对台。启动先生成默认 12 搏 ECG；首次切到 Tab 2 时自动加载默认超声序列、生成约束 ECG/配对数据包并回放。 |
| [launch_paired_gui.bat](launch_paired_gui.bat) | 只打开新的运动约束配对台，可继续被嵌入其他容器。 |
| [launch_gui.bat](launch_gui.bat) | 只打开独立自由 ECG 生成器；原有交互、预设、参数校验和绘图保留。 |
| [custom_ecg.bat](custom_ecg.bat) / [run_demo.bat](run_demo.bat) | 命令行逐项输入 / 默认 ECG 演示。 |

首次在另一台 Windows 电脑运行：Python 3.10+（含 Tkinter），然后：

```powershell
cd D:\学习资料\ecg_simulator
py -3 -m pip install -r .\requirements.txt
py -3 -m ecg_simulator.platform_gui
```

依赖见 [requirements.txt](requirements.txt)：NumPy、Matplotlib、Pillow、SciPy ≥1.12（机械相位使用 `scipy.optimize.isotonic_regression`）。开发机验证环境为 Python 3.13.5、NumPy 2.5.2、SciPy 1.18.1、Matplotlib 3.11.2、Pillow 12.3.0。当前是源码运行版，未封装成单独 `.exe`。

### 1.1 原始超声数据在哪里

代码与约 2 GB 的公开数组分开存放。本机原始数据在：

```text
D:\学习资料\data\database_2d_simulations_uffc
```

界面默认加载该相邻路径；迁到别的目录时，在「心超数据目录」输入新解压目录或点「选择…」，也可设置环境变量 `ECHO_DATASET_ROOT`。纯 API 显式传 `dataset_root` / `root`。数据可从 **[KU Leuven RDR，DOI: 10.48804/XRJQK2](https://doi.org/10.48804/XRJQK2)** 下载 `data_2d_simulations_uffc.zip` 后解压；其中 105 组模拟序列及其运动真值来自该公开集。

## 2. 运动约束合成到底怎样做

```text
im_sim.mat / ground_truth.mat / info.mat
  │  原始 uint8 二维 B 模式帧 + X_gt 心肌点轨迹 + aha 节段标签 + 坐标
  ▼
echo_sync.load_echo_clip()
  │  EchoClip: frames(N,H,W), 原始灰度；points_xyz(N,180,3)
  ▼
extract_motion_phase()                          ← 超声运动是驱动源
  │  全时程有效的 (x,z) 心肌点 → 联合 SVD 前两维 → 定向展开角 → PAVA → p∈[0,1]
  ▼
generate_ecg_with_rr()                          ← ECGSYN v1.3 新增显式 RR 入口
  │  给定循环 T_loop → 2 个边界 R 事件的逐搏 RR 调度 → 自洽动力学积分
  ▼
pair_motion_to_ecg() → 逐帧时间、相位与 ECG 样本关联，校验失败即抛错
  ▼
export_motion_recording() → 原始帧/真值/相位/ECG/CSV/概览/清单
  ▼
EchoSyncFrame（已改为约束台）与 MultimodalPlatform 同步回放
```

### 2.1 机械相位：从轨迹到可检查的一维进度

`extract_motion_phase()` 定义在 [motion_pairing.py](motion_pairing.py)：

1. 仅保留整个序列中 `(x,z)` 都有限的轨迹槽位；少于 30 个完整点直接拒绝。数据集的 `y` 在此为常数，不用它制造额外维度。
2. 对每个有效点去时间均值，把所有点、两个坐标联合成一个 `N_frames × 特征` 的矩阵，再做 SVD，取前两主成分得分并按各自主成分的标准差标准化。
3. 在标准化二维平面计算 `atan2` 角并解卷绕；依据净角方向选坐标手性，再计算卷绕圈数。它描述的是轨迹绕行进度，不直接等同临床收缩末期/舒张末期标定。
4. 用保序回归（PAVA）拟合非降角，把累计相位归一化到 `[0,1]`。PAVA 会在原始角有小幅回退的位置合并出少数相等值，所以相位是**非降**而非要求每帧严格增加；导出清单记录平台步数。
5. 只有以下规则质量门控全部通过才进入 ECG 配对：完整轨迹点 ≥30，前两主成分解释 ≥90% 方差，展开角净卷绕在 `0.75–1.05` 圈，正向原始角步占比 ≥80%，保序拟合残差/总角 ≤5%，标准化半径变异系数 ≤0.50。失败时明确报质量门控原因，不把异常序列静默变成“成功”。

这是 CPU 上的数值特征管线，不是已完成训练的超声相位分类器。

### 2.2 机械相位怎样约束 ECG

- 在 GUI 中，用户给一个机械循环时基 `T_loop`（默认 `1.000 s`，相当于 60 bpm 的时基）。轨迹经过上述规则提取后，**第一个超声帧的相位为 0，最后一个帧的相位为 1**；首末帧位置被定义为这一循环的 R0、R1 边界。R0/R1 是合成分子的约束标记，不是发现了真实 ECG 的 P/QRS/T。
- 核心新增函数 `generate_ecg_with_rr(ECGParams, rr_intervals_s)` 可接受任意合法的逐搏 RR 向量。它把累计间期换算到采样边界，分段改变 ECGSYN 的 omega 动力学，完整积分，并把模型 R 参考事件对齐到这些边界。一般接口支持多搏；当前 GUI 每循环只规定一个间期 `[T_loop]`，导出从 R0 到 R1（含两端）的一个完整窗口，所以默认是 501 点含两个边界 R。
- 量化后实际 `R–R = (r1-r0)/fs`，理论误差最多一个 ECG 样本周期。随后把超声显示时钟校准为实际实现的周期，`frame_times = linspace(0, realised_cycle, N_frames)`，避免把不必要的整数样本误差继续带到播放器。默认 `fs=500` 时 `R0=0、R1=1.000 s`，量化 RR 误差实测 0 ms。
- **当前约束作用于节律/时间，不直接重塑每个 P/QRS/T 形态。** 每个 ECG 样本携带 `mechanical_phase_at_ecg`（对帧相位在共享时间单调插值），每个超声帧也关联同一时基，图表同时展示轨迹相位的行进和 R 边界闭合。若未来要让波形振幅、间期随相位或应变回归变化，那是在此显式时间基准上新增的参数化/学习层，不能把当前合成信号当作真实电生理标注。
- 加性噪声只改变导出幅值，R 标签是加噪前的模型约束参考，不是含噪峰值检测；同参数、同种子可复现，噪声不会改变 R 时间或相位参考。

默认 `ESAOTE/A2C/normal` 的真实数据实测：54 帧、原始 `717×585 uint8`，完整真值点 180，前两主成分解释 98.2%，展开角净卷绕 0.958 圈，通过规则质量门控；`T_loop=1.0 s、fs=500 Hz、noise=0.02 mV、seed=7` 时得到 501 个 ECG 样本（含首尾）、R 时刻 `[0.0, 1.0] s`、RR 量化误差 0 ms、边界相位 `[0,1]` 对应误差 0。**完整 105 组真实档案也全部通过**，详见第 5 节。

### 2.3 回放与时间定义

![独立运动约束配对台](docs/sync_screenshot.png)

对默认 `N_frames=54`、实际周期 `T_cycle=1 s`：`frame_times_s = linspace(0,1,54)`，播放帧率为 `(54-1)/1 = 53.00 fps`。这是为保持首末帧各落在 R0/R1 而选择的有效播放时钟，**不是宣称原始超声设备帧率为 53 Hz**。第 `k` 帧的零基时刻是 `t_k = k·T_cycle/(N_frames-1)`，与约束 ECG 共用秒单位；例如 `t=0.7 s` 对应第 38/54 帧和 ECG 在同一时刻的采样游标。实际逐帧 Tk 播放已测试：启动后游标前进、暂停显示「▶」、拖到 0.70 s、恢复播放继续到 0.736 s；暂停后切回 ECG 页签保留配对对象且无残留计时器。

## 3. 面板参数、文件和兼容边界

| 参数 | 默认 | 含义 |
|---|---:|---|
| 厂商 / 切面 / 运动-冠脉 | ESAOTE / A2C / normal | 从数据真实目录树选择；支持全部 7 厂商、3 切面等已存在标签 |
| 机械循环时基 `T_loop` | 1.0 s | 0.25–3 s；人为给定一个机械循环的时长，同时决定 `HR=60/T_loop` 的目标时基；不是从 R 波拟合出的心率 |
| ECG 采样率 | 500 Hz | 100–4000 Hz 整数；决定样本数、R 量化误差界和逐帧最近样本 |
| 噪声幅度 ± | 0.0 mV | 0–1 mV 零均值均匀噪声半宽；仅加性扰动幅值，保留模型 R 边界 |
| 随机种子 | 1 | 非负整数，相同代码/数据/参数/种子可复现实验 |

独立配对台默认写到 `outputs/motion_gui/`；平台 ECG Tab 写 `outputs/platform_ecg/`，互不覆盖。每次重新生成会覆盖该输出目录同名文件，保留不同实验请用 API 给独立 `output_dir` 或复制整包并记清单。界面输出目录文字短，状态栏显示完整导出路径。

### 3.1 `schema = motion_driven_ecg_echo/v1` 数据包

| 文件 | 内容 |
|---|---|
| `echo_frames.npy` | `uint8 (N,H,W)` 原始帧顺序，不重采样、不改灰度 |
| `echo_ground_truth.npz` | `frame_times_s(N,)`、`points_xyz(N,180,3)`、`segment_labels`、`x_coords`、`y_coords`；原始缺失保留 NaN |
| `motion_phase.npz` | 每帧机械相位 `mechanical_phase`、`unwrapped_angle_rad`、标准化主成分得分、完整点掩码及规则诊断/质量门 |
| `ecg.npy` / `ecg.csv` | 受约束的 ECG：`float32 (N_samples,2)` 列 `[time_s, amplitude_mv]`；CSV 9 位小数并含每样本插值机械相位 |
| `motion_ecg_pairs.npz` | 同一时刻的 `pairs=(time_s, mechanical_phase_at_ecg)`，便于后续算法直接读取这个时间基准 |
| `r_events.csv` | 两个边界 R 的标记：时刻、样本索引、参考幅值、机械相位；`r_events` 为模型约束标记 |
| `frame_signal_pairs.csv` | 每个超声帧一行：帧时间、机械相位、最近 ECG 样本索引/时间/幅值、时间误差 |
| `motion_overview.png` | 四联图：B 模式+运动真值叠加、受约束 ECG 与 R0/R1、每帧机械相位、ECG 幅值随机械相位/时间的工程映射；图上明确标注非临床真值 |
| `metadata.json` | 版本、来源、参数、哈希/计数、相位定义与质量诊断、验证 checks、文件列说明；禁止非有限数被写成非法 JSON |

旧 `pair_echo_ecg` / `export_paired_recording`（schema `paired_echo_ecg/v1`）仍保留为 v1.4 的**独立时钟+R 锚点**历史实现，只用于旧文件回归/兼容；桌面平台和独立配对入口已经默认使用运动约束新路径。旧 `docs/paired_validation_report.json`、`docs/paired_overview.png` 对应历史模式，不应当拿来证明新约束。

## 4. 程序接口与嵌入方法

### 4.1 运动约束纯 API（不依赖 Tk，可直接由未来智能体工具层调用）

```python
from ecg_simulator import load_echo_clip, MotionPairParams, pair_motion_to_ecg, export_motion_recording

root = r"D:\学习资料\data\database_2d_simulations_uffc"
clip = load_echo_clip(root, "ESAOTE", "A2C", "normal")
params = MotionPairParams(vendor="ESAOTE", view="A2C", motion="normal",
                          loop_duration_s=1.0, ecg_fs=500,
                          noise_mv=0.02, seed=7)
recording = pair_motion_to_ecg(clip, params)   # 质量/闭锁/量化失败会明确抛异常
meta = export_motion_recording("outputs/my_motion", recording)

recording.time_s, recording.amplitude_mv      # 合成 ECG 的共享时间与 mV
recording.mechanical_phase_at_ecg             # 每个 ECG 样本插值机械相位
recording.mechanical_phase_at_frames           # 每帧推导的机械进度 p∈[0,1]
recording.r_peak_times_s                       # 两个闭合边界 R 参考标记
recording.validation["overall_pass"]           # 输出后自动校验结果
recording.motion.diagnostics                   # SVD/卷绕/拟合质量诊断
```

也可用 `load_and_pair_motion(root, vendor, view, motion, **参数)` 一步完成。命令行复现默认示例：

```powershell
py -3 -X utf8 -m ecg_simulator.motion_pairing --dataset 'D:\学习资料\data\database_2d_simulations_uffc' --period 1.0 --fs 500 --noise 0.02 --seed 7 --out .\outputs\motion_demo
```

`--vendor/--view/--motion` 默认即 ESAOTE/A2C/normal，可用其他真实组合覆盖；`--noise` 大于 0 时 `seed` 才改变幅值噪声而保持约束参考不变。

### 4.2 显式逐搏 RR 的 ECG API

```python
from ecg_simulator import ECGParams, generate_ecg_with_rr

# 一维秒单位的相邻 R–R，长度 = beats - 1；每项 0.25–3 s，平均心率 20–240 bpm
rr = [0.84, 0.76, 0.92, 1.04, 0.88]
time_s, amplitude_mv, markers, r_indices = generate_ecg_with_rr(
    ECGParams(fs=500, beats=6, hr=75, hr_std=0.0, noise_mv=0.0, seed=1), rr)
```

R 参考标记落在累计 RR 的样本边界（四舍五入到最近样本），相邻 R–R 与输入的误差受一个采样点限制；改变 fs 和 RR 的回归、非法长度/NaN/负值/越界/布尔等输入均有测试。独立 `generate_ecg` 自由心率/HRV 接口未改，仍是 ECG GUI 的算法。`GENERATOR_VERSION=1.3.0`，原 v1.2 黄金回归保留。

### 4.3 复用面板或整个桌面外壳

```python
from ecg_simulator.ecg_gui import ECGGeneratorFrame
from ecg_simulator.echo_gui import EchoSyncFrame

def on_ecg(result): ...     # result = params / ...
def on_paired(result): ...  # result = params / recording / metadata / output_dir

ecg_panel = ECGGeneratorFrame(parent, output_dir="outputs/run_ecg",
                              auto_generate=False, on_generated=on_ecg)
motion_panel = EchoSyncFrame(parent, dataset_root=None, output_dir="outputs/run_motion",
                             auto_generate=False, on_generated=on_paired)
```

`EchoSyncFrame` 名称保留以兼容导入，但已重构成新约束台。也可直接用 [platform_gui.py](platform_gui.py) 的 `MultimodalPlatform(root, auto_start=..., dataset_root=..., output_root=...)`：`module_results["ecg"]` 和 `module_results["paired"]`（后者返回新 `MotionDrivenRecording`）保留最近结果，`show_tab("ecg"|"paired")` 供上层程序切换。生成、绘图、回调和回放都在 Tk 主线程；未来智能体并发请求可把纯数据函数放 worker，再将结果交回 GUI。包版本 `__version__ = "1.6.0"`，可通过顶层包访问新 API。

## 5. 自动验证与真实档案结果

```powershell
cd D:\学习资料\ecg_simulator
py -3 -X utf8 -m ecg_simulator.validate_motion_pairing
py -3 -X utf8 -m ecg_simulator.validate_motion_pairing --all-dataset
py -3 -X utf8 -m ecg_simulator.validate_ecg
```

新验证器 [validate_motion_pairing.py](validate_motion_pairing.py) 先做规则契约回归，再可选加载真实数据；完整机器可读记录见 [docs/motion_pairing_validation_report.json](docs/motion_pairing_validation_report.json)。本机有数据时默认用真实 ESAOTE/A2C/normal 序列做契约回归；没有数据或在发布包中用 `--synthetic-contract` 时自动使用内置确定性合成夹具，报告里的 `dataset_source` 会明确区分来源，`--all-dataset` 始终要求真实档案。本版最终结果：

- **契约：78/78 通过**。涵盖显式 RR 在 fs=100/500/1000/2000 的边界/形态/复现、输入护栏、默认运动规则和 B 模式原始帧形状、SVD 能量/卷绕/非降平台、默认 R 边界 `[0,500]` 与相位0/1、自定义 `T_loop=0.83 s, fs=750` 的样本量化与共享时钟校准、加性噪声不改变约束、退化轨迹拒绝、相同参数逐数组复现。
- **所有导出物回读**：临时目录写包后逐文件加载，原始帧、真值/坐标/共享声学时钟、相位/主成分得分、ECG `float32 N×2`、CSV逐行及 R 表精确往返；每超声帧最近 ECG 样本不超过半采样周期；manifest 无非法 NaN，并标注 synthetic constrained fixture。
- **真实档案全量：105/105 成功生成并同时通过运动规则和显式 RR 输出门禁，0 failure**。实际加载+配对+绘图+校验一次约 **42.9 s**。覆盖 7 厂商、3 切面、5 类运动/冠脉和不同分辨率/帧数。
- 全105实际分布（默认每序列各自 `T_loop=1.0 s、fs=500、noise=0`）：前两主成分能量 **0.962763–0.988369**；净展开角 **0.891397–0.984932 圈**；原始正向角步占比 **0.915254–1.000**；保序角和残差比 **0–0.00289767**；每序列完整轨迹槽位 **178–180**；R 时间误差范围 **0–0 ms**。质量阈值未因失败而放宽；针对 PAVA 合法平台只把“严格递增”检查修正为“非降”。
- **旧 ECG 回归仍通过**（`validate_ecg` 7/7，包含独立自由 HRV、采样率/噪声语义、护栏、导出及黄金/复现）。历史 `validate_paired.py` 与报告保留作 v1.4 独立锚点方法回归，不与新105结果混算。
- **实际 GUI 集成**曾用 Tk mainloop 测试：平台启动默认 ECG 5981 点、12 个 R；首次切 Tab 2 自动得到 54 帧、501 ECG 样本、约束循环1s、两个边界R，显示质量通过和0ms量化误差。逐帧播放、暂停、拖动到0.70s、恢复播放至0.736s，再暂停并切回 ECG Tab，配对对象保留且 `_playing=False, _tick_job=None`，无后台计时器；截图是实际窗口抓取。

便携机若暂无超声数据：独立 ECG GUI/API、`validate_ecg` 和新验证器不带 `--all-dataset` 的契约测试仍可跑；运动配对和全105需要本地原始数据。仓库只保留小截图、脚本和报告，不携带公开档案大数组。

### 5.1 全 105 条独立记录：批量数据库 v1.6

v1.5 能把一条轨迹配成一条合成记录并分别审计全105条轨迹；v1.6 则**实际为每条原始序列生成并保存了自己的配对记录**，不再只有默认展示的那一条。新增 `motion_database.py`，产物位于同级目录 `D:\学习资料\paired_echo_ecg_database_v1.0.0`，轻量数据包为 `Paired_Echo_ECG_Database_v1.0.0.zip`。详细模式、文件字段和复现方式见 [docs/paired_database_105.md](docs/paired_database_105.md)。

```powershell
cd D:\学习资料\ecg_simulator
py -3 -X utf8 -m ecg_simulator.motion_database build `
  --dataset D:\学习资料\data\database_2d_simulations_uffc `
  --out D:\学习资料\paired_echo_ecg_database_v1.0.0
py -3 -X utf8 -m ecg_simulator.motion_database verify `
  --database D:\学习资料\paired_echo_ecg_database_v1.0.0 `
  --dataset D:\学习资料\data\database_2d_simulations_uffc
```

- **105/105 成功生成，0 失败**，覆盖7厂商、3切面、5类运动，每条各自一个 `cases/case_###`。默认每条 `T_loop=1.0 s`、`fs=500 Hz`、`noise_mv=0.02 mV`、独立种子 `1..105`。每Case含501个ECG样本、两个R边界样本 `[0,500]`、对应帧数50–72（实际回放等效为 `(帧数-1)/1.0 s`）。
- **独立校验105 × 19 = 1995/1995 通过**：重新加载原始档案并按 manifest 参数重新计算，ECG幅值、两套机械相位与重算结果的最大数值差为 **0.0**；另外核对每个文件校验和、波形内容哈希、数组形状/有限性、时间轴、R边界、相位闭锁、CSV存在性和manifest一致性。105个ECG波形内容哈希互不相同，105条机械相位向量也互不相同。
- **独立波形的准确含义**：显式RR的ECGSYN基模型在固定参数下是确定性的；本批量默认给每条不同种子并施加自身 `±0.02 mV` 零均值均匀合成噪声，得到105个不同波形。运动轨迹决定的是该条的相位/时序，**没有**驱动P/QRS/T形态或真实心率和电—机械延迟。把 `--noise 0 --seed-mode per_sequence` 时基波形会相同，不应宣传为105套不同形态。
- **发布内容**：派生数据包含ECG、相位、逐帧关联和来源引用，原始大帧仍在公开档案中通过 `source_relpath` 定位，不复制2 GB数组；这是可复现的**规则约束合成基线**，不是患者真值库。

## 6. 工程目录

```text
ecg_simulator/
├── __init__.py                  # 包 v1.6.0：公开 ECG/运动约束/批量数据库 API（历史配对懒导出）
├── ecgsyn.py                    # ECGSYN v1.3.0：自由 HRV + 新显式逐搏 RR
├── motion_pairing.py            # 新核心：运动相位、约束配对、自动校验、导出、CLI
├── motion_database.py            # v1.6：全序列独立生成、轻量数据库清单、重新计算校验
├── echo_sync.py                 # 数据适配 + 历史独立时钟配对 v1.4（兼容）
├── ecg_gui.py                   # 可嵌入的独立 ECG 生成面板
├── echo_gui.py                  # 已重构为可嵌入的运动约束配对台（保留类名 EchoSyncFrame）
├── platform_gui.py              # 双页签多模态桌面外壳 v1.6.0
├── validate_ecg.py              # 原 ECG 回归
├── validate_motion_pairing.py   # 新契约回归 + 可选全105真实数据
├── validate_paired.py           # 历史方法回归
├── launch_platform.bat / launch_paired_gui.bat / launch_gui.bat
├── run_demo.bat / custom_ecg.bat
├── requirements.txt / .gitignore / LICENSE / README.md
├── docs/
│   ├── platform_screenshot.png / platform_ecg_tab.png / sync_screenshot.png
│   ├── motion_pairing_validation_report.json        # 新，含105逐序列行
│   ├── paired_database_105.md / database_overview.png / database_verification_report.json
│   ├── gui_screenshot.png / paired_validation_report.json / validation_report.*
│   ├── motion_overview.png / paired_overview.png
│   ├── research_motion_features.png / research_pc_loops.png
│   └── 超声视频来源与ECG配对.md                      # 来源/早期调研，历史说明见文末
└── outputs/                     # 轻量历史示例；大帧和本地生成物不纳入仓库
    ├── [本地] motion_demo/      # CLI：noise .02 seed7，完整输出已忽略，总览见 docs
    ├── [本地] motion_gui/       # GUI 默认，完整输出已忽略；platform 写 platform_ecg/
    └── demo / custom / gui / platform_ecg / test75 等轻量示例
```

公开超声数据引用：Alessandrini, Martino (2023), *Synthetic ground-truth data for speckle tracking algorithms*, Version 1.0, KU Leuven RDR, DOI [10.48804/XRJQK2](https://doi.org/10.48804/XRJQK2)。上游许可与再分发按发布页。ECGSYN 模型来自 McSharry 等 (2003)，独立 Python 移植保留在 [LICENSE](LICENSE)。

## 7. 已实现、未实现与下一步

**本版已实现**：从实际超声运动真值轨迹用固定数值规则推导机械相位；质量门控；显式逐搏 RR ECG 引擎；默认闭合 R0/R1 约束及实际周期校准；ECG/相位/帧/真值多模态导出与规则自动校验；可嵌入 GUI、平台双模块、实际逐帧回放；全105条真实档案每条独立生成并落盘为可重算的配对数据库；旧ECG、规则契约和全量重算回归通过。

**明确未实现/未验证**：

1. 当前机械相位使用公开真值运动点，不是从原始 B 模式灰度直接预测运动；尚未训练神经网络或统计学习模型，也没有完成留一序列泛化/不确定性估计。后续若要预测，可保留已确定的相位/时钟/导出契约为标签层，再训练视频/轨迹窗口→机械进度的基线，并严格按序列划分训练/验证，避免同序列帧泄漏。
2. ECG 是由规定的 `T_loop` 和逐搏 RR 生成的规则约束合成信号，不是实测/临床电生理；没有验证真实电—机械延迟，没有证明可由该 ECG 推断患者超声或用作真实散斑跟踪性能金标准。当前一个循环仅强制单一 RR，多间期能力在核心函数中已支持但 GUI 未画多周期拼接。**v1.6批量库的105个ECG独立差异来自不同随机噪声抽样，基ECG形态相同；运动相位/时序各自不同。** 更强的逐序列形态差异需要经过验证的机械到电生理耦合模型，当前不冒充生理真实。
3. 当前回放是 Tk 桌面软件，不是 HDMI 实时输出或 Zynq 采集；把原始灰度帧按固定时钟通过 HDMI 发到采集端、ECG 数字流经 Ethernet、帧缓存/DMA/有效成像区识别/FPGA 散斑结果回传和硬件时间戳都属于后续工程阶段。
4. 当前是模块化工具和桌面原型，尚未接入大模型任务规划、自适应实验控制或真实设备安全联锁。旧 [docs/超声视频来源与ECG配对.md](docs/超声视频来源与ECG配对.md) 描述的是早期来源与两种合成边界的研究记录；具体版本行为以本 README、源码和新验证报告为准。
