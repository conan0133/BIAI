# EEGMI Dataset v1.0 — AI / GPT Context

请把本文件提供给参与本项目的 GPT，作为数据协议的权威上下文。回答项目问题时优先遵循本文件和 `dataset_config.py`，不要自行假设其他预处理步骤已经执行。

## 1. 任务与数据来源

- 数据来源：PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)。
- 任务：左手与右手运动想象二分类。
- 被试：S001–S109，最终有效被试由 QC 决定。
- Runs：R04、R08、R12。
- T0 休息事件不作为分类样本。
- T1 编码为 0（left_hand）；T2 编码为 1（right_hand）。

## 2. Epoch 定义

- 从 T1/T2 annotation onset 开始截取。
- `EPOCH_TMIN = 0` 秒，时长 `4` 秒。
- 采样率 `160 Hz`，每个 Epoch 为 `640` 个时间点。
- 64 个 EEG 通道。
- X 的维度顺序为 `(样本数, 通道数, 时间点数)`。

## 3. 四份频段数据

每个连续 Run 独立进行 FIR 零相位带通滤波，然后提取相同的 T1/T2 Epoch：

- `epochs_wide.npz`：8–30 Hz。
- `epochs_mu.npz`：8–13 Hz。
- `epochs_beta_low.npz`：13–20 Hz。
- `epochs_beta_high.npz`：20–30 Hz。

这些频段是本项目的探索性划分，不代表唯一或普适的神经生理边界。不能从 wide 数据还原其他频段，也不能用对已截取的4秒 Epoch 单独滤波来替代连续 Run 滤波。

## 4. 每个 NPZ 的字段

- `X`：float32，`(N, 64, 640)`，单位微伏（uV）。
- `y`：int64，`(N,)`，0=left_hand，1=right_hand。
- `groups`：int64，`(N,)`，被试编号。
- `channels`：通道名称，顺序固定。
- `sample_id`：样本编号，0 到 N-1。
- `sfreq`：160 Hz。
- `band`、`band_name`：频段上下限和名称。
- `epoch_tmin`：0 秒。
- `epoch_duration`：4 秒。
- `units`：uV。
- `label_names`：`[left_hand, right_hand]`。

四份 NPZ 的 `sample_id`、`y`、`groups`、`channels` 必须完全一致，样本一一对应，可用于多频段融合。

## 5. QC 与未执行的处理

以下 Run 被排除：采样率不是160 Hz、通道数不是64、通道集合与标准通道集合不一致。以下事件被排除：标注时长不足4秒（允许半个采样点误差）或 Epoch 越过记录边界。

本版本不执行：重采样、ICA、自动伪迹剔除、坏道插值、重参考、baseline correction、逐样本 z-score。MNE 读取的电压单位为 V，保存前乘以 `1e6`，因此 X 单位为 uV。

## 6. 固定跨被试划分

`splits.npz` 保存 `GroupKFold(n_splits=5)` 的训练/测试索引：`fold_1_train`、`fold_1_test`，直到 fold 5。索引对应每份 NPZ 的样本轴。所有模型和频段实验使用同一份划分；同一被试不能同时出现在同一折训练集和测试集。深度学习模型应在每个外层训练折内部再划分训练/验证被试，外层测试折不能用于调参或早停。

## 7. 使用方式

```python
from dataset import load_band, load_split

X, y, groups, channels = load_band("./EEGMI_Dataset_v1", band="mu")
train_idx, test_idx = load_split("./EEGMI_Dataset_v1", fold=1)
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]
```

频段参数：`wide`、`mu`、`beta_low`、`beta_high`。PyTorch EEGNet 常用输入形状 `(N, 1, 64, 640)`，可通过 `X_tensor.unsqueeze(1)` 增加维度；传统 MNE CSP 通常直接使用 `(N, 64, 640)`。

## 8. 预期规模核对

根据团队此前 baseline 数据审计，完整处理时预期约为106名有效被试、4767个 Epoch，标签数量约为 `[2405, 2362]`。这是核对参考值，不是硬编码保证。若不同，应检查 `manifest.json`、`qc.csv`、`metadata.csv` 和软件版本，不要擅自补齐或丢弃样本。

## 9. 解释边界

- 8–30 Hz 是当前宽频 Baseline，不代表所有 MI 研究都必须使用此频段。
- 单频段性能不能直接解释为某个脑区或神经机制的因果贡献。
- Attention 权重不等于神经生理重要性证明。
- 如果使用测试被试无标签数据进行自适应，必须标注为 Test-Time Adaptation，而不是零样本跨被试泛化。
