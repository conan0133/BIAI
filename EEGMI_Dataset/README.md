# EEGMI Dataset v1.0

用于从 PhysioNet EEGMMIDB 生成团队统一的运动想象 EEG 数据集，支持宽频 Baseline 和多频段探索。

## 环境

```bash
pip install numpy pandas mne scikit-learn
```

首次生成数据时需要能够访问 PhysioNet；EDF 由 MNE EEGBCI 接口下载并缓存。

## 生成数据

```bash
python prepare_dataset.py --subjects 109 --out ./EEGMI_Dataset_v1
```

输出目录：

```text
EEGMI_Dataset_v1/
├── epochs_wide.npz
├── epochs_mu.npz
├── epochs_beta_low.npz
├── epochs_beta_high.npz
├── metadata.csv
├── qc.csv
├── splits.npz
└── manifest.json
```

四种频段在同一次遍历中生成，样本顺序完全对齐。

## 读取某个频段

将 `dataset.py` 和 `dataset_config.py` 放在 Python 可导入的位置：

```python
from dataset import load_band, load_split

X, y, groups, channels = load_band(
    "./EEGMI_Dataset_v1", band="wide"
)
train_idx, test_idx = load_split("./EEGMI_Dataset_v1", fold=1)

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]
```

可选频段：`wide`、`mu`、`beta_low`、`beta_high`。

## PyTorch 输入

```python
import torch
X_tensor = torch.from_numpy(X).unsqueeze(1)  # (N, 1, 64, 640)
y_tensor = torch.from_numpy(y).long()
```

## 检查数据

```bash
python dataset.py --data_dir ./EEGMI_Dataset_v1 --band mu --fold 1
```

或者：

```python
from dataset import validate_dataset
print(validate_dataset("./EEGMI_Dataset_v1"))
```

## 重要约定

- 四个 NPZ 的样本顺序、`y`、`groups`、`channels` 必须一致。
- 不要分别打乱某个频段的样本。
- 外层测试被试划分使用 `splits.npz`，不要重新随机拆分 Epoch。
- 所有频段均从连续 Run 独立滤波后提取 Epoch。
- X 单位为微伏（uV），数据类型 float32。
- 详细协议见 `dataset_config.py` 和 `AI_CONTEXT.md`。
- 数据处理规则变化时更新版本号，不要无记录覆盖旧版本。
