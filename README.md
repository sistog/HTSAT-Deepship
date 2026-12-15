# HTS-AT 水声分类

本项目使用 HTS-AT 对 WAV 片段进行分类，支持 DeepShip 四分类、Trial 二分类，以及通过 JSON 指定类别的其他数据集。`train.py` 负责训练和评估，`dataset.py` 负责读取清单与预处理音频，`model/` 保存 HTS-AT 模型定义。输入音频统一为 16 kHz、3 秒单声道，短片段补零，长片段截断。模型内部计算 Log-Mel 特征。

## 安装环境

以下命令从工程根目录（`train.py` 所在目录）运行。按目标机器选择一种安装方式。

### 使用 Conda 还原实验环境

[`environment.yml`](environment.yml) 是从 Linux x86-64 训练环境导出的完整依赖快照，包含 Python 3.9、PyTorch 1.13.1 和 CUDA 11.6 构建。适合已有 Conda、NVIDIA 显卡和兼容驱动的 Linux 机器。

```bash
conda env create -f environment.yml
conda activate htsat
```

环境名称由 YAML 中的 `name: htsat` 指定。CPU 环境请使用下面的最小依赖安装方式。

### 使用 pip 安装最小依赖

[`requirements.txt`](requirements.txt) 列出运行训练代码所需的 Python 包。以下命令以 Linux x86-64 和 Python 3.9 为例，先创建并激活虚拟环境。

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

按设备选择一条 PyTorch 安装命令。CUDA 示例使用 11.6 构建，需要兼容的 NVIDIA 显卡和驱动。其他平台的安装包以 [PyTorch 1.13.1 官方安装说明](https://pytorch.org/get-started/previous-versions/#v1131) 为准。

```bash
# CPU
python -m pip install 'torch==1.13.1+cpu' 'torchaudio==0.13.1' \
  --extra-index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU，CUDA 11.6
python -m pip install 'torch==1.13.1+cu116' 'torchaudio==0.13.1' \
  --extra-index-url https://download.pytorch.org/whl/cu116
```

安装其余依赖。

```bash
python -m pip install -r requirements.txt
```

### 检查环境

激活所选环境后检查依赖和设备。

```bash
python -c "import torch, torchaudio, torchlibrosa; print(torch.__version__, torchaudio.__version__); print('CUDA:', torch.cuda.is_available())"
python train.py --help
```

CPU 环境显示 `CUDA: False` 属于正常情况。GPU 训练时应显示 `CUDA: True`。

## 准备数据和 JSON 清单

准备本地 WAV 文件，并为每个数据划分各建一个 JSON。将已有的 Trial 数据复制到工程的 `data/trial/` 时，把音频目录和两份 JSON 一起复制，保留以下结构。`data/` 由 Git 忽略，在其他机器上克隆仓库后需单独准备数据。

```text
HTS-AT-DeepShip/
├── train.py
└── data/
    └── trial/
        ├── black_splited/
        │   └── 2/uuv_1_1.wav
        ├── yellow_splited/
        │   └── 13/uuv_12_5.wav
        ├── trial_train.json
        └── trial_test.json
```

### DeepShip 清单示例

DeepShip 的默认标签映射为 `Cargo=0`、`Passengership=1`、`Tanker=2`、`Tug=3`。以下条目可作为 `data/deepship/manifests/train.json` 的格式参考。

```json
{
  "data": [
    {"wav": "../audio/Cargo/001.wav", "labels": "Cargo"},
    {"wav": "../audio/Tug/002.wav", "labels": "Tug"}
  ]
}
```

### Trial 或自定义类别清单示例

对 Trial，在训练、验证和测试清单中写入相同的 `class_to_idx`。模型输出维度由训练清单中的类别数决定。

```json
{
  "class_to_idx": {"black": 0, "yellow": 1},
  "data": [
    {
      "wav": "black_splited/2/uuv_1_1.wav",
      "labels": "black",
      "audio_id": "black:uuv_1"
    },
    {
      "wav": "yellow_splited/13/uuv_12_5.wav",
      "labels": "yellow",
      "audio_id": "yellow:uuv_12"
    }
  ]
}
```

- `data` 是非空样本列表。每条记录需要 `wav` 和 `labels`，标签须与映射中的拼写和大小写一致。
- `wav` 可以是绝对路径。为了便于迁移，使用**相对于该 JSON 文件所在目录**的路径。例如，清单放在 `manifests/` 时，`../audio/` 指向同级的音频目录。
- `class_to_idx` 的整数索引从 0 开始连续编号。自定义类别必须在训练清单定义映射，验证和测试清单可以继承该映射。
- `audio_id` 是可选的原始录音分组标识。训练脚本按清单读取样本，所以应在生成清单时按原始录音 ID 分组，确保同一录音的切片不会跨集合。

现有 Trial 划分以「类别 + 原始录音 ID」为分组键，在每类内用随机种子 `42` 做约 7:3 的划分。训练集含 39 个 ID、1,001 段音频，测试集含 17 个 ID、374 段音频。如果需要每轮验证，可以从 39 个训练 ID 中再划出一组验证录音。

## 训练与每轮验证

从工程根目录运行命令，并将两个 JSON 路径替换为本机文件位置。下面以 DeepShip 为例，`--device auto` 会在 CUDA 可用时选择 GPU，否则使用 CPU。

```bash
python train.py \
  --train-json data/deepship/manifests/train.json \
  --val-json data/deepship/manifests/val.json \
  --epochs 5 \
  --batch-size 16 \
  --num-workers 4 \
  --device auto \
  --output-dir runs/deepship_val
```

脚本每轮计算验证损失和准确率，并将**验证损失最低**的模型保存为 `best_model.pth`。`metrics.csv` 中每行对应一轮，含 `train_loss`、`train_acc`、`val_loss` 和 `val_acc`。若只想检查路径和运行环境，可先设 `--epochs 1 --batch-size 2 --num-workers 0 --device cpu`，并用小样本清单运行。

## 训练后仅测试一次

如果手头只有训练集和测试集，使用 `--test-json`。下面以 Trial 为例。

```bash
python train.py \
  --train-json data/trial/trial_train.json \
  --test-json data/trial/trial_test.json \
  --epochs 5 \
  --device auto \
  --output-dir runs/trial_test
```

训练结束后保存 `final_model.pth`，再用最后一轮模型评估一次测试集。每轮的训练行中，`test_loss` 和 `test_acc` 留空，最终结果写在 `metrics.csv` 的最后一行。准确率按音频片段计算，终端显示百分比，CSV 保存 0 到 1 的小数。

`--val-json` 与 `--test-json` 是两种互斥的运行模式。每次运行都需要一个新的 `--output-dir`，其中的 `config.json` 记录运行参数和类别映射。

## 可选的预训练权重

默认从随机权重开始训练。已有可信来源的 HTS-AT AudioSet 权重时，可在上述训练命令中追加 `--pretrained /path/to/htsat_audioset_pretrain.ckpt`。脚本仅加载兼容的权重，保留当前任务的分类头和音频前端。本项目的训练命令可通过 `python train.py --help` 查看。

## 使用训练权重推理

从工程根目录调用 `predict.py`。以下示例使用 Trial 训练保存的权重，预测阶段沿用训练时的 16 kHz、3 秒单声道预处理。

```bash
python predict.py --checkpoint runs/trial_test/final_model.pth --audio data/trial/black_splited/1/uuv_0_1.wav
python predict.py --checkpoint runs/trial_test/final_model.pth --json data/trial/trial_test.json --output runs/trial_predictions.csv
```

批量清单沿用 `{"data": [{"wav": "路径", "labels": "类别"}]}` 格式，`wav` 相对于清单所在目录解析。没有标签的条目可省略 `labels`，仍会生成预测。准确率只对带标签的条目计算，并显示正确数和有标签总数。

脚本优先读取权重同目录的 `config.json`。如果单独移动了权重，可以用 `--config` 指定训练配置。缺少配置时，批量模式可以用清单中的 `class_to_idx`，两处都缺失时使用 DeepShip 默认类别映射。自定义类别的单音频推理应使用训练配置。

预测结果包含音频路径、预测类别、最高 softmax 概率、真实类别和是否正确。默认将 CSV 写到终端，使用 `--output` 可保存到新文件。用 `--device cpu` 或 `--device cuda` 指定设备，批量大小由 `--batch-size` 控制。
