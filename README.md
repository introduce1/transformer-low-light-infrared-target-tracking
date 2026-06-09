# RGB-T Transformer Tracker

这是一个基于 rgbt234 数据集的 RGB-T 行人检测 / 跟踪项目。当前版本已经在原始模型基础上加入了两个新的创新点，并补齐了训练日志、指标统计和自动绘图能力。

## 当前创新点

1. 模态自适应门控融合

模型不再直接把 RGB 和红外特征简单拼接，而是为每个网格位置学习一张门控权重图，动态决定当前区域更应该依赖可见光还是热红外信息。在夜间、逆光、遮挡等情况下，这种融合比固定拼接更鲁棒。

2. Quality-Aware Center-ness 分支

模型除了预测目标置信度，还会额外预测一个 center-ness 质量分支，用来衡量该框是否位于网格的高质量中心区域。训练时会监督这个质量分数，推理时使用 `objectness * centerness` 作为最终质量分数，能更有效压制边缘伪框和低质量框。

更多创新解释见 `INNOVATION.md`。

## 项目文件

- `model.py`: 共享模型定义，训练、图片推理、视频推理统一使用。
- `train.py`: 训练脚本，支持日志保存、CSV/JSON 指标记录和自动绘图。
- `UI.py`: 视频推理界面。
- `picture.py`: 单张图片推理。
- `requirtments`: 依赖列表。

## 数据集结构

LLVIP 目录结构如下：

```text
LLVIP
├── Annotations
├── infrared
│   ├── test
│   └── train
└── visible
    ├── test
    └── train
```

数据集地址：
[LLVIP Google Drive](https://drive.google.com/file/d/1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv/view?usp=sharing)

## 安装依赖

```bash
pip install -r requirtments
```

## 训练

先把 `train.py` 里的 `DATASET_ROOT` 改成你自己的 LLVIP 路径，然后运行：

```bash
python train.py
```

训练时会自动创建 `runs/exp_时间戳/`，其中包含：

- `train.log`: 每个 epoch 的日志
- `metrics.csv`: 全部训练指标
- `history.json`: 历史曲线原始数据
- `training_curves.png`: loss / IoU / accuracy / precision / recall / F1 / quality 等曲线
- `best_transformer_tracker.pth`: 当前实验最优权重
- `latest_transformer_tracker.pth`: 当前实验最新权重
- `config.json`: 本次训练配置

同时，最佳权重也会同步保存到项目根目录下的 `best_transformer_tracker.pth`，方便 `UI.py` 和 `picture.py` 直接加载。

## 推理

### 视频推理

在 `UI.py` 中把 `MODEL_WEIGHTS_PATH` 改成你训练得到的权重路径，然后运行：

```bash
python UI.py
```

### 图片推理

在 `picture.py` 中把 `MODEL_WEIGHTS_PATH` 改成你训练得到的权重路径，然后运行：

```bash
python picture.py
```

## 训练输出指标

当前脚本会记录以下指标：

- `Train / Val Loss`
- `Train / Val Box Loss`
- `Train / Val Confidence Loss`
- `Train / Val Center Loss`
- `Train / Val IoU`
- `Train / Val Accuracy`
- `Train / Val Precision`
- `Train / Val Recall`
- `Train / Val F1`
- `Train / Val Quality Score`
- `Train / Val Gate Strength`

这些指标可以帮助你同时观察定位能力、分类能力和模态融合状态，而不是只看单一 IoU。
