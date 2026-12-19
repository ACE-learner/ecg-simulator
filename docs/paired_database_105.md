# 105 条独立序列的超声–ECG 约束配对数据库 v1.0.0

本交付把 v1.5 的**单条运动约束生成器**用于全库：对 KU Leuven 公开档案的每条模拟超声序列分别读取运动真值、提取该条自己的机械相位、生成一条由显式 R–R 约束的 ECGSYN 信号，并把结果、时序关联和校验记录独立落盘。

> **证据边界**：影像来自公开的模拟数据；ECG 为独立合成的规则约束信号。可以证明的是生成、文件、数值和时序规则的一致性。这里没有患者实测电生理真值，也没有验证电—机械延迟或临床生理真实性。

## 1. 交付位置与结果

| 项目 | 内容 |
|---|---|
| 派生数据库目录 | `D:\学习资料\paired_echo_ecg_database_v1.0.0` |
| 便携包 | `D:\学习资料\Paired_Echo_ECG_Database_v1.0.0.zip` |
| 数据包 schema | `paired_echo_ecg_database/v1` |
| 数据库/生成器版本 | `1.0.0`；应用 `1.6.0`；ECGSYN `1.3.0`；运动配对 `1.0.0` |
| 覆盖 | 105/105 Case，7 厂商 × 3 切面 × 5 类运动；每个厂商15条 |
| 生成失败 | 0 |
| 独立重算校验 | 105 Case × 19 项 = **1995/1995**；`max_numeric_difference_on_recompute = 0.0` |
| ECG 波形唯一性 | 105个 `ecg_waveform_sha256` 各不相同 |
| 机械相位向量唯一性 | 105条 `mechanical_phase_at_frames` 各不相同 |

机器可读文件：

- [database_overview.png](database_overview.png)：7厂商计数、主成分解释能量、轨迹卷绕与质量分布。
- [database_verification_report.json](database_verification_report.json)：本项目仓库保留的完整最终校验报告副本；同一报告也位于派生库根目录。

## 2. 每条序列怎样生成

默认批量参数：

| 参数 | 值 | 含义 |
|---|---|---|
| `loop_duration_s` | `1.0 s` | 人为指定的单循环时基，**不是从档案测得的心率** |
| `ecg_fs` | `500 Hz` | 合成 ECG 采样率；每条501个样本 |
| `noise_mv` | `0.02 mV` | 在确定性基信号上叠加零均值均匀合成扰动，范围 `±0.02 mV`，不是高斯标准差 |
| `base_seed` / `seed_mode` | `1` / `per_sequence` | 按稳定序列排序用种子 `base_seed + ordinal - 1`，本库为 `1..105` |

处理链：

1. 读取该条 `im_sim.mat` 的原始帧尺寸、`ground_truth.mat` 的180点逐帧三维轨迹和 `info.mat`。
2. 仅用全时程有限的轨迹槽位，去时间均值后联合 SVD；用前两主成分标准化得分形成近圆轨迹，解卷绕并定向使净角正，以保序回归得到非降机械相位，最后归一到 `[0,1]`。这是**几何轨迹遍历相位代理**，不是直接由 B 模式灰度预测、也不是临床电激活相位。
3. 该条自身产生 `R0=0`、`R1=1 s` 的显式 RR 约束，在 ECGSYN 动力学中按 RR 边界生成完整 P/QRS/T 轨迹；裁剪为两个 R 边界及其间合成信号，保留加性扰动。
4. 将该条帧时刻定义为从 `0` 到实际 R–R 的等间隔序列 `linspace(0, realised_RR, N)`；把机械相位分段线性插值到 ECG 时刻。R0/R1 分别锁定机械相位0/1。实测 R–R 用采样后的实际边界，`T_loop` 量化误差必须不超过一采样周期。
5. 保存派生数组/关联表并运行规则校验。当前默认 `1.0 s × 500 Hz`，每条实际 R–R 为 `1.0 s`、误差 `0 ms`，边界样本 `[0,500]`。

### 2.1 105 个波形不同，但差异来自哪里

显式逐搏 RR 的 ECGSYN 基模型在相同RR、相同时基下是确定性的。本库使每条种子不同，并加 `±0.02 mV` 均匀合成扰动，因而得到105个内容不同的波形；逐点差异单纯来自这次合成扰动。实际所有Case的幅值总体范围约 `-0.32145 ~ 1.21980 mV`。

**所有序列各自不同的是机械轨迹、相位采样、噪声抽样和文件身份。ECG 的 P/QRS/T 基形态并未由每个患者的机械形变分别塑造。** 如果要训练“个体化电生理形态”或声称生理电—机械耦合，需要新的有依据映射并在真实数据上验证；当前不这样宣称。固定 `--noise 0 --seed-mode per_sequence` 用于控制变量基线，此时波形基信号相同是预期行为。

## 3. 派生库目录与字段

```text
paired_echo_ecg_database_v1.0.0/
├── README.md
├── manifest.json                 # 完整清单、聚合指标、参数、来源和解释
├── manifest.csv                  # 105 行 × 29 列的表格入口
├── summary_by_vendor.csv         # 7 厂商汇总（各15条成功）
├── failures.json                 # 本库为 []
├── verification_report.json      # 105×19 检查的逐Case记录
├── database_overview.png
└── cases/
    ├── case_001/ ... case_105/
    │   ├── paired_signals.npz
    │   ├── frame_pairs.csv
    │   ├── r_events.csv
    │   └── case.json
```

`paired_signals.npz`（`allow_pickle=False` 可直接加载）：

| 数组 | 形状/类型 | 含义 |
|---|---|---|
| `ecg_time_s` | `(N,) float64` | 共享时间，从0到该Case实际R–R秒 |
| `ecg_amplitude_mv` | `(N,) float64` | 含合成扰动的ECG幅值 |
| `mechanical_phase_at_ecg` | `(N,) float64` | 把帧相位插值到ECG时刻的单调相位，边界锁0/1 |
| `frame_times_s` | `(T,) float64` | 该Case的N帧等间隔时间轴，锁定到实测R–R |
| `mechanical_phase_at_frames` | `(T,) float64` | PAVA非降并归一到 `[0,1]` 的该条机械相位 |
| `r_sample_indices` | `(2,) int64` | 本库每条 `[0, N-1]` |
| `r_peak_times_s` | `(2,) float64` | 边界R时刻 |
| `r_peak_amplitudes_mv` | `(2,) float64` | 合成ECG在边界样本的幅值；R为模型时序标志，不是检测器测得的患者R峰 |
| `pairs` | `(N,2) float64` | `[ecg_time_s, mechanical_phase_at_ecg]` |

`frame_pairs.csv`每帧一行：原始相对帧号、帧时间、机械相位、最近ECG样本索引/时间/幅值、采样时刻差。最近样本只是共用时间轴上的关联索引，不把ECG高频QRS的峰值时刻强行等同于超声每帧。

`r_events.csv`：两个边界R的事件序号、时间、样本索引、幅值、机械相位和从上一R起算的RR秒数。`case.json`记录该条源三件套相对路径和字节数、帧高/宽/帧数、参数、运动诊断、输出验证checks及文件哈希。

`manifest.csv`关键列（另见 `manifest.json -> cases`）：

- 身份/来源：`case_id, vendor, view, motion, source_relpath`。
- 超声：`n_frames, height, width, n_complete_points`。
- 机械规则：`top2_variance_explained, loop_winding_turns, positive_step_fraction, isotonic_residual_ratio, radius_cv, motion_quality_pass`。
- 约束和输出：`loop_duration_s_requested, loop_duration_s_realised, ecg_fs, noise_mv, seed, ecg_samples, r_event_count, r0_sample, r1_sample, rr_quantization_error_ms, playback_fps, validation_pass`。
- 完整性：`signal_sha256`为NPZ文件字节哈希；`ecg_waveform_sha256`为ECG幅值float64连续小端字节的内容哈希，用于判断105个波形是否真的不同。

### 3.1 原始帧在哪里

派生库不复制 `im_sim.mat` 原始帧数组。`case.json -> source_files` 及manifest的 `source_relpath`（例如 `data/ESAOTE/A2C/normal`）指向公开原始树。把数据库和原档案迁到另一台机器后，使用原始解压根目录与相对路径重新关联即可。原始档案被覆盖或移动时，派生ECG/相位仍可读，但重新计算和超声回放需要重新指定原档案。

## 4. 自动验证与数字

构建完成后，验证器**重新调用原始数据加载器和配对生成器**（不是只读上次结果），对每个Case复算并比较，另有独立的输出自洽检查：

- 数组集合、形状、dtype、全部有限；
- ECG时间轴严格按 `1/fs` 等间隔并从0开始；帧时间轴等间隔锁到实际RR；
- 两个R样本、R时刻、幅值、与机械相位0/1的闭锁、RR量化误差上界；
- 帧相位在 `[0,1]`、非降、ECG相位非降；`pairs`与两路数组一致；
- 运动质量与约束检查全部通过；
- NPZ字节哈希、ECG内容哈希、CSV/元数据存在且manifest行与Case元数据相同；
- 有原始数据时：从磁盘重新读取源文件，复算该条的完整信号/相位，要求形状和R样本索引一致，数值最大差不超过 `1e-12`（本次实际为0）；
- 数据库级：105条声明成功，0失败，无重复ID；每条不同种子且有噪声时105个内容哈希各不相同。

最终真实运行结果：

| 项 | 数值 |
|---|---|
| 批量生成 | 105/105，失败0，约50秒（本机本次） |
| 独立验证 | 1995/1995，`all_cases_passed=true`，约46秒（含全量重算） |
| 每Case检查 | 19项 |
| 重算最大数值差 | `0.0` |
| 每条 ECG | 501样本、2个边界R、RR量化误差0 ms |
| 帧数 | 50–72；具体厂商组见 `summary_by_vendor.csv` |
| 两主成分解释能量 | 0.962763–0.988369，中位0.977375 |
| 轨迹净卷绕 | 0.891397–0.984932圈，中位0.939595 |
| 原始正向角步比例 | 0.915254–1.000 |
| 保序角残差比 | 0–0.00289767 |
| 半径CV | 0.194754–0.285191 |
| 完整轨迹槽位 | 178–180 |
| 运动质量检查 | 105/105通过 |
| 不同ECG波形 | 105/105 |

这些是**工程规则、数值一致性和数据完整性指标**，不是临床敏感度、诊断准确率或电生理真实性指标。阈值未因运行结果而放宽；PAVA允许非降等值平台。

## 5. Python 读取与重建

直接读取一条（无需启动 Tk）：

```python
from pathlib import Path
import numpy as np

db = Path(r"D:\学习资料\paired_echo_ecg_database_v1.0.0")
with np.load(db / "cases" / "case_004" / "paired_signals.npz", allow_pickle=False) as z:
    t_ecg = z["ecg_time_s"]
    ecg_mv = z["ecg_amplitude_mv"]
    t_frame = z["frame_times_s"]
    phase_frame = z["mechanical_phase_at_frames"]
    r_idx = z["r_sample_indices"]
    print(t_ecg.shape, r_idx, phase_frame[[0, -1]])
```

上例 `case_004` 是按目录名排序的第4条：`ESAOTE/A2C/normal`，本库其种子为4；GUI单独默认用种子1，因此两者基形态相同但噪声抽样不同。找出任意厂商/切面/运动的稳定映射请查 `manifest.csv`，不要从Case编号猜。

在项目根 `D:\学习资料\ecg_simulator` 重建并验证：

```powershell
py -3 -X utf8 -m ecg_simulator.motion_database build `
  --dataset D:\学习资料\data\database_2d_simulations_uffc `
  --out D:\学习资料\paired_echo_ecg_database_v1.0.0
py -3 -X utf8 -m ecg_simulator.motion_database verify `
  --database D:\学习资料\paired_echo_ecg_database_v1.0.0 `
  --dataset D:\学习资料\data\database_2d_simulations_uffc `
  --expected-count 105
```

`build`要求目标目录不存在以防覆盖已有数据；失败Case会写入 `failures.json`，进程返回非零。`verify`省略 `--dataset` 时只做派生文件自洽检查，报告会标明 `source_recompute_performed=false`；有真实档案并传入时做完整重算。便携库在另一台机器可解压后先做纯自洽验证，原始数据到位后再做重算验证。

## 6. 当前不是一个怎样的库

- 不是实测ECG与模拟超声的混合患者库；没有真实ECG采集、没有个体化P/QRS/T、没有电—机械延迟参数辨识。
- 不是从原始B模式视频预测机械相位或训练模型的数据标签交付；当前相位来自公开运动真值轨迹。
- 不是多搏长时程节律库；每条只约束一个闭合循环与一个RR。虽然显式逐搏RR接口支持多间期，本批量单独呈现该条观测的一个循环。
- 不是HDMI/Zynq硬件采集结果，没有真实硬件时间戳；时间为同机软件约定与数值信号约束。硬件经HDMI/Ethernet传输及FPGA采集需另行完成。
