# 复旦计算机视觉课程项目 · AI 生成图像检测

对 512 × 512 的图片进行二分类，真实为 0，AI 生成为 1。比赛按准确率排名。数据来源、规则和提交格式见[比赛要求](比赛要求.md)。

接续开发时先读 [Agent 协作约定](AGENTS.md)和[项目工作记忆](docs/WORKING_MEMORY.md)，了解已完成的实验和下一步建议。

## 快速开始

在项目根目录运行以下命令。本机已有 Conda 环境 `ml`，激活后可跳过安装。已验证 Python 3.12、PyTorch 2.13.0+cu126、torchvision 0.28.0+cu126。新环境请先装与硬件匹配的 PyTorch 和 torchvision。

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试使用合成数据。运行基线前，按[数据清单](data/manifest.json)将 `train.zip` 和 `train_labels.csv` 放入 `data/ai_detection/`，无需解压。

## CNN 训练

在 PowerShell 运行。首次会扫描训练图并缓存划分。每次新实验使用不同的输出目录。

```powershell
conda activate ml
python -c "import torch; print(torch.cuda.is_available())"
python train.py --model rgb --run outputs/rgb224 --device cuda
```

终端每 50 个训练批次输出一次进度，每轮打印训练和验证指标。可用 `--stop-after 1` 先完成一轮再暂停。若中途中断，从最后一个完整轮次继续，同一目录的模型和训练超参数自动读取，设备和进程数可重选。

```powershell
python train.py --run outputs/rgb224 --resume
```

若只想检查流程，另用 `python train.py --run outputs/smoke --smoke --epochs 1 --workers 0`。该模式只用 64 张训练图和 32 张验证图，不能续作正式实验。显存不足时换新目录并加 `--batch-size 16`，Windows 多进程异常时用 `--workers 0`。没有 GPU 时可用 `--device cpu`。

### 实验顺序与设计

1. 固定评估集。可单独运行 `python -m ai_detection.split`。以水平和垂直梯度构造 128 位 dHash，汉明距离不超过 4 的图像按连通分组合并。以种子 42 按组分层划分，每类 3,200 张训练、800 张验证。缓存为 `data/ai_detection/split-dhash-v1-42.json`，标签或图像 CRC 变化时重新生成。该方法可能漏掉裁剪等变换。训练参数 `--seed` 不改变固定划分。
2. 先跑上面的 RGB 基线，再按下表做消融，其他参数保持一致。所有模型从头训练。图片缩放到 224 × 224，只有训练集随机水平翻转。残差在缩放后计算，使用 5 × 5 高斯核（σ 为 1），差值放大 10 倍。各模型用 dropout 0.2 和线性层输出一个 logit。

| 模式 | 特征 | 目的 |
| --- | --- | --- |
| rgb | EfficientNet-B0 全局池化得到 1,280 维 | 建立基准 |
| residual | 四层卷积提取 192 维残差特征 | 测试局部高频信息 |
| dual | 拼接两个分支得到 1,472 维 | 判断融合是否有增益 |

```powershell
python train.py --model residual --run outputs/residual224 --device cuda
python train.py --model dual --run outputs/dual224 --device cuda
```

3. 默认批量 32，AdamW 初始学习率 0.001，权重衰减 0.0001，余弦调度，BCEWithLogitsLoss，CUDA 自动混合精度。最多 30 轮，验证准确率连续 6 轮未提升则早停。logit ≥ 0 判为 AI。完整参数见 `python train.py --help`。
4. 在各自运行目录对比 `metrics.json` 中的验证准确率、损失和混淆矩阵。FP 为真实误判成 AI，FN 为 AI 漏判。若准确率接近 50%，先检查是否只预测一类。保留 `config.json`、验证准确率最高的 `best.pt` 和供续训的 `last.pt`。恢复包含优化器、学习率和混合精度状态，多进程增强不保证逐步完全一致。
5. 选有潜力的方案更换训练种子复测，再改变 `--size` 比较分辨率。避免用测试集调参。当前实现截至验证和权重保存。

## 传统纹理基线

```powershell
# 每类抽取 10 张，快速检查数据读取和分类流程
python texture_probe.py --per-class 10

# 默认每类 800 张，随机种子 42
python texture_probe.py
```

每类抽样数须为 5 的正整数倍，且不超过该类样本总数。脚本对灰度统计、原图纹理和缩放至 224 × 224 的纹理分别执行五折交叉验证。每行输出特征名、各折答对的图片数量和总体准确率。小样本运行仅用于检查流程。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `ai_detection/data.py` | 训练标签读取和分层抽样 |
| `ai_detection/features.py` | 梯度、平滑残差和灰度统计 |
| `ai_detection/models/detector.py` | RGB、残差、双分支模型 |
| `ai_detection/split.py`、`ai_detection/images.py` | 分组划分和图像加载 |
| `train.py` | 训练、验证、早停与续训 |
| `texture_probe.py` | 纹理基线入口 |
| `tests/` | 单元测试 |
| `data/manifest.json` | 数据版本、大小和校验值 |
| `data/ai_detection/` | 本地比赛数据 |
| `outputs/`、`checkpoints/`、`submissions/` | 本地实验结果、模型权重、提交文件 |

原始数据和实验产物由 Git 忽略。新克隆的仓库需自行准备本地数据，输出目录可在写入时创建。团队协作请遵守比赛的数据与代码共享规则。
