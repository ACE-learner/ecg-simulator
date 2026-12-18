# ECG 模拟信号生成器

基于 **ECGSYN 动力学模型** 的独立 Python 模块，是「基于模拟超声心动图与心电信号的散斑跟踪实验平台」的软件组件之一。它负责生成具有可控心率、心率变异性、噪声和可复现随机种子的合成 ECG，同时给出精确的 R 波事件时刻，供后续多模态时间对齐、网络传输和 FPGA 验证使用。

> 本工具生成的是**人工合成电生理信号**，用于算法与系统实验，不是临床测量数据。它本身不生成超声图像；超声 B 模式序列来自下方说明的独立模拟数据集。

![ECG 模拟信号生成器 GUI](docs/gui_screenshot.png)

## 1. 直接使用图形界面

推荐入口：双击 **[launch_gui.bat](launch_gui.bat)**。

界面启动后会自动按默认参数生成一张带 R 波标记的 ECG，保存到 `outputs/gui/`，并显示波形、样本点数量、时长、R 事件数量和平均 RR 间期。

- **修改参数 → 生成并保存波形**：重新生成并刷新全部数据与图。
- **快捷预设**：静息 60 bpm、运动 120 bpm、高变异（75 bpm，σ = 1.0 bpm，噪声 8.0 mV × 10⁻²）。预设只填入参数，点击生成后生效。
- **恢复默认参数**：恢复默认数值，不自动覆盖上次文件。
- **打开输出文件夹**：在文件管理器中打开最近一次生成目录。
- 也可以不点按钮，直接按界面提示在输入框中改好数值再生成；非法输入会提示具体字段和允许范围。

手动启动（以下命令从本工程根目录运行；有终端方便查看错误）：

```powershell
py -3 .\ecg_gui.py
```

首次部署到另一台电脑：安装 Python 3.10+，然后 `py -3 -m pip install -r requirements.txt`。界面使用标准 Tkinter（Windows 官方 Python 通常自带，无需额外安装 Qt）。当前交付为源码运行版，不需要编译，也没有调用任何在线服务。

从 GitHub 获取本工程并保留可导入的包名：

```powershell
git clone https://github.com/ACE-learner/ecg-simulator.git ecg_simulator
cd ecg_simulator
```

## 2. 参数含义

| 参数 | 默认值 | 允许范围 | 含义 |
|---|---:|---:|---|
| 采样率 `fs` | 500 Hz | 100–4000 Hz 的整数 | 每秒采样点数；后续与超声时间基准相同时最好取整数倍关系。低采样率需重新核验峰值检出，当前自检下限为 100 Hz |
| 心搏数量 `beats` | 12 | 2–500 的整数 | 输出包含的完整心搏数；时长约等于 `beats × 平均RR` |
| 平均心率 `hr` | 60 bpm | 20–240 bpm | 控制 RR 间期均值；实际整段心搏的样本均值会有少量随机波动 |
| 心率变异性 `hr_std` | 1.0 bpm | 0–15 bpm，且 ≤ 0.25 × `hr` | 目标 RR 间期标准差；设 0 得到规律节律，增大可模拟更明显变异。相对均值过大时部分随机种子会产生病态负 RR，因此先做参数预检 |
| 噪声幅度 `noise_mv` | 0 mV | 0–1 mV | **零均值加性均匀噪声的绝对值上界（半宽）**：扰动位于 ±`noise_mv` mV，峰峰宽度为 2 × `noise_mv`。它不是高斯标准差；非零时标注仍来自加噪前的干净轨迹 |
| 随机种子 `seed` | 1 | 0–2147483647 的整数 | 同参数同种子同机器可复现；改种子得到不同心搏间期与噪声 |

默认生成约 11.96 s、5981 个样本、12 个 R 事件，平均心率约 60.2 bpm。输出幅度由模型自动缩放到约 −0.4 至 1.2 mV，不是任意指定幅值的电压源；用于验证 ADC 位宽/电压范围时需另做量纲映射，不要假设它就是实际硬件采集范围。下表与界面限定的都是合成数据工程范围，不是生理极限或临床参考范围。

`metadata.json` 中的 `r_peak_semantics` 明确说明：R 索引/标记是模型在加噪、缩放前生成的参考事件；加噪后这些位置不保证仍是含噪波形的局部极大值。`noise_model` 记录均匀分布、零均值、半宽及峰峰宽度。用于检测率评测时，请将标记当作参考真值；用于时间对齐时，统一使用 `time_s` 与参考 R 时刻。

## 3. 输出文件（可直接喂给后续模块）

每次生成保存到 `outputs/gui/`（命令行示例如下）：

| 文件 | 内容 / 用途 |
|---|---|
| `ecg.csv` | 原始波形：`time_s, amplitude_mv, marker`；标记 1=P、2=Q、3=R、4=S、5=T，0=普通采样点 |
| `r_peaks.csv` | R 波事件表：`sample_index,time_s,amplitude_mv,rr_s`；用于同步脉冲、事件检测与时间戳对齐 |
| `ecg.npy` | `float32`、形状 `(N, 2)` 的 `[time_s, amplitude_mv]`，便于 AI/算法模块直接 `np.load` |
| `metadata.json` | 参数、样本数、时长、统计、峰值计数与 R 时刻，便于实验记录与智能体读取摘要 |
| `ecg_preview.png` | 本次波形与 R 标记预览 |

注意：默认目录会覆盖同名文件，需要保留不同实验时应在平台上分配独立 `output_dir`，或修改参数后用界面重存到独立目录。

## 4. 作为模块加入最终智能体平台

本工程就是一个可导入的 Python 包。供平台导入时，将克隆目录命名为合法的 Python 包名 `ecg_simulator`（上面已采用该名称），把它的**父目录**加入 `PYTHONPATH`，或将工程复制到平台项目根目录并保持文件夹名为 `ecg_simulator`：

### 4.1 纯计算 / 工具调用接口（推荐供智能体后端调用）

```python
from pathlib import Path
from ecg_simulator import ECGParams, generate_ecg, export_data, validate_parameters

params = ECGParams(fs=500, beats=12, hr=60, hr_std=1.0,
                   noise_mv=0.0, lf_hf=0.5, seed=1)
time_s, amplitude_mv, markers, r_peak_indices = generate_ecg(params)
# generate_ecg 内部先调用 validate_parameters(params)，越界/非有限输入抛 ValueError。

# time_s、amplitude_mv: 一维 ndarray，单位 s / mV
# markers: 每个采样点的事件标签；r_peak_indices: R 波样本下标
meta = export_data(Path("outputs/run_001"),
                   params, time_s, amplitude_mv, markers, r_peak_indices)
```

无界面依赖后端可直接用这一层。`hr`、`beats`、`seed` 等参数可由智能体根据用户目标填写，工具返回值可为 `metadata` 与生成文件路径。若推理任务在同一采样时刻需要 ECG，可用 `time_s` 最近邻索引，或直接使用 `markers`/`r_peak_indices`。

每次 `metadata.json` 都带 `generator_version`（当前 `1.2.0`）、`noise_model`、`r_peak_semantics` 与 `validation_scope`，便于平台留存实验溯源记录。

### 4.2 嵌入现有 Tkinter 主窗口的界面组件

```python
from ecg_simulator.ecg_gui import ECGGeneratorFrame

def on_ecg_ready(result):
    # 在 GUI 主线程回调：result 含 params、time_s、amplitude_mv、
    # markers、r_indices、metadata、output_dir
    print(result["metadata"]["heartbeat_count"], "beats generated")

panel = ECGGeneratorFrame(parent, output_dir=Path("outputs/ecg_run"),
                          auto_generate=False, on_generated=on_ecg_ready)
panel.pack(fill="both", expand=True)
```

平台也可直接独立启动当前 GUI；若以后迁移到 Qt/Web 前端，只需复用 `ecgsyn.py` 纯计算层，界面与算法已分离。`auto_generate=True` 默认会在启动后生成；由主平台管理生命周期时设 `False`，再由按钮或 `panel.generate()` 触发。绘图和回调应在主线程，耗时的大批数据生成可放到后端 worker 中调用纯 API，不要把 Tk 控件跨线程操作。

## 5. 命令行入口

仍然保留无 GUI 的调用方式：

```powershell
# 保存默认演示并打开预览
.\run_demo.bat

# 逐项输入参数（也是双击即可运行）
.\custom_ecg.bat

# 一次指定全部主要参数：1000 Hz、10 个心搏、平均 75 bpm、变异性 0、噪声 0.02 mV、种子 7
py -3 .\ecgsyn.py --fs 1000 --beats 10 --hr 75 --hr-std 0 --noise 0.02 --seed 7 --out .\outputs\test75
```

命令行 `--out` 指向独立目录；高级动力学参数仍可通过 `py -3 .\ecgsyn.py --help` 查看（如 `--lf-hf`、内部超采样等，默认无需改）。

## 6. 项目结构与算法说明

```text
ecg_simulator\                   # 本工程根目录（克隆时建议保留该名称）
├── __init__.py               # Python 包导出：ECGParams、generate_ecg、export_data
├── ecgsyn.py                 # 核心算法、命令行、交互输入、数据/图导出（不启动 GUI）
├── validate_ecg.py           # 实现级自动自检，生成下面的 JSON/Markdown 报告
├── ecg_gui.py                # Tkinter + Matplotlib 界面；可独立运行或嵌入 ECGGeneratorFrame
├── launch_gui.bat            # 双击启动图形界面（pythonw，无控制台）
├── run_demo.bat              # 命令行生成默认示例并打开图
├── custom_ecg.bat            # 双击逐项输入参数
├── requirements.txt          # numpy、matplotlib、pillow
├── docs\                     # 界面截图、超声数据/配对说明、validation_report.md/.json
├── outputs\                  # 默认示例、测试与 GUI 输出（可再生）
└── README.md
```

算法来自比利时鲁汶大学 ECGSYN 动力学模型（McSharry 等，2003），本文件夹中的 Python 实现为非官方移植，基于原发布包 GPLv2+ 再分发；ECGSYN 原 Matlab/C 代码版权与许可见原包。移植版将 RR 间期随机序列、角速度积分与 P/Q/R/S/T 高斯形态分开：先预热若干心搏，再截取所需完整心搏窗口，峰值标记由模型轨迹及 R 波事件共同给到离散采样点。它支持比原 C 示窗更灵活的采样率/完整心搏数量与确定性输出，但**不承诺与原始 C/MATLAB 逐点一致**。同一机器相同参数/种子可复现；换 NumPy 实现版本可能需要重新确认数值细节。科研报告请注明合成模型来源，不要拿合成数据冒充真实临床采集。

## 7. ECG 有了以后，超声视频从哪里来？

**ECG 是一维电信号，不会由其本身产生二维超声图像。** 本软件只负责心电模块；超声 B 模式序列来自另一路输入。对当前实验平台，正确做法是把 **KU Leuven 公开的 105 组模拟超声心动图序列**作为“PC 虚拟超声诊断仪”的影像源，再由本模块生成与之同时间轴的 ECG。具体数据集、转换步骤与配对方式见 [docs/超声视频来源与ECG配对.md](docs/超声视频来源与ECG配对.md)。在拿到真实数据集前，不应把其他项目中的静态心超图片拼成视频当作带运动真值的模拟数据。

## 8. 如何保证信号可信：自检、溯源与证据边界

可信度分三层：**实现一致、模型来源、外部实验验证**。本项目已做第一层与透明记录第二层，第三层仍需后续实验。

### 8.1 已落实的可复核检查

在项目目录运行：

```powershell
py -3 .\validate_ecg.py
```

脚本只调用纯计算与导出接口，不启动界面。每次更新 `docs/validation_report.json`（完整证据与运行环境）及 `docs/validation_report.md`（中文摘要），任一项失败时以非零退出码结束。`1.2.0` 本次实测结果见 [实现级自检报告](docs/validation_report.md)：

- **默认数值/结构**：5981 个有限样本、均匀时间网格、12 个 PQRST 周期、各标记计数均为 12；红点在干净波形上为局部极大；默认输出数组 SHA-256 与绑定黄金指纹一致。
- **可复现性**：同参数 `seed=1` 两次独立生成，时间、幅值、标记和 R 索引逐数组相等；`seed=2` 波形与 R 索引不同。测试脚本自身不改变 NumPy 全局随机状态。
- **多采样率/心率**：`fs = 100/250/500/1000 Hz` × `hr = 30/60/120/180 bpm`、固定 RR、6 搏，共 16/16 组通过；最大 R–R 与目标偏差 6.667 ms，来自输出采样间隔量化，积分步长固定约 1024 Hz 或以上。
- **噪声语义**：`noise_mv=0.02` 实测逐点扰动约 −0.019999 至 +0.019996 mV，全部在 ±0.02 mV 内；同种子加噪前后标记/R 索引一致，干净轨迹上的 R 为局部极大。
- **有限窗口 HRV 示例**：120 搏、`seed=42`、目标均值 60 bpm / σ=1.0 bpm，实测 60.039 bpm / σ=1.120 bpm（偏差 0.07% / 11.96%）。它是目标随机过程的有限抽样，绝非逐搏硬约束；其他组合会因随机种子和长度而变化。
- **参数护栏**：低于已验证采样范围、非整心搏数、非有限心率、负噪声、`hr_std > 0.25×hr` 等输入在重计算前抛清晰 `ValueError`，GUI 会转为中文提示。该规则避免已发现的负 RR/漏检病态组合，不代表对全部范围内的每个种子做了穷举。
- **导出契约**：CSV 表头、metadata 新字段、NPY float32 往返误差均自动检查。`metadata.json` 的实测 HR/RR/范围优先于界面上输入的目标值。

### 8.2 证据边界与提升路线

- **移植来源**：模型来自 McSharry 等 2003 年 ECGSYN 论文，原 Matlab/C 代码为 GPLv2+；本实现是独立 Python 移植，保留模型方程与标记约定，但 FFT 实现、积分/重采样和截窗带来数值差异。当前结论是“同环境同参数可复现、已列不变量通过”，不是与官方代码逐点或每位一致。
- **尚未完成的外部黄金验证**：下一步应在固定官方 C/MATLAB 参考配置下保存两者输出，比较逐点偏差、形态、RR 分布和标注一致性；若接入真实心电数据，做基线/肌电/运动伪迹、QT/QRS 形态、频谱及检测性能对比，并报告样本量、偏差和置信区间。合成数据永远不作为患者实测或诊断模型临床有效性证据。
- **范围声明**：自检是抽样的实现级证据，不是所有种子、极端心率、极端 HRV、采样率和长时运行的统计保证。当前未模拟 ADC 量化、时钟漂移、导联失接触、基线漂移或传感器滤波。
- **性能边界**：默认计算约 0.8 s；120 搏、500 Hz 约 6 s。软件当前同步生成，较长数据会让窗口等待；平台化时应把纯 API 放入 worker，并记录实际返回的采样点数、时长与实测心率。
- **冻结与升级**：每次实验保存 `generator_version`、输入参数、seed、输出摘要；修改算法、噪声定义或指纹时更新版本与黄金值并重跑自检，保留旧版报告用于对比。

## 9. 当前边界与后续验证重点

- 本模块只输出合成 ECG、R 波事件和统计文件，不包含真实心电采集前端、导联电极、抗混叠滤波或模拟电路硬件；真机接入时需确认电压/ADC 量程与采样时钟。
- 心率变异性是目标统计量而非逐次精确赋值；有限时长、随机抽样噪声与预热窗边界会让样本均值略偏目标。实验记录请以 `metadata.json` 实测值为准。
- GUI 导出的是 PNG 与向量/表格数据，用于实验记录；若要给 FPGA 发送“数字 ECG”或通过 PC 硬件接口输出，应再把 `ecg.npy` / `ecg.csv` 按通信协议打包，并明确采样时钟、帧格式、通道数、字节序与 R 标志位。Ethernet 能传输该打包流，不等同于任何厂商专有的模拟心电输出接口。
- 当前尚未接入实际 HDMI 输出与 Zynq 视频采集，也没有实现完整的散斑跟踪评价平台；这些属于后续集成阶段，不应被界面功能完成误认为系统链路已打通。
