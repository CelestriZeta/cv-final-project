# 复旦计算机视觉课程项目 · AI 生成图像检测

对 512 × 512 的图片进行二分类，真实为 0，AI 生成为 1。比赛按准确率排名。数据来源、规则和提交格式见[比赛要求](比赛要求.md)。

接续开发时先读 [Agent 协作约定](AGENTS.md)和[项目工作记忆](docs/WORKING_MEMORY.md)，了解已完成的实验和下一步建议。

## 线上基线与本地候选

[Compact LoRA 自适应融合版](docs/ADAPTIVE.md)。复用同一主干的局部残差和浅层特征，四套分组综合相对原 LoRA 提高 0.07 至 0.28 个百分点，原图、加噪 JPEG 和 WebP 均有改善。Kaggle 公开准确率 **80.50%**，比原 LoRA 低 0.80 个百分点。

[Compact LoRA WebP 专项版](docs/CODEC.md) 保留原模型，复用同一组特征对疑似经过 WebP 处理的图像调整分数。随机 WebP 验证从 93.56% 提高至 96.31%，常规四折结果未显示稳定提升。尚未线上验证。

[Compact 420 共享编码 LoRA](docs/FINETUNE.md) 保留原单头，增加第 6 块微调分支。Kaggle 公开准确率 **81.30%**，较原 Compact 提高 0.50 个百分点，低于 Hybrid 0.40 个百分点。

[Compact 平滑图专项实验](docs/COMPACT_TUNE.md)在三个训练种子下均改善了最平滑留出组，但 WebP 和中值滤波测试有回退。专项候选尚未提交，通用版保持不变。

[Compact 420 单头版](docs/COMPACT.md)只需一次 DINOv2-Base 编码，拼接局部残差后直接分类。固定验证准确率 99.50%，Kaggle 公开准确率 **80.80%**，低于 Hybrid 0.90 个百分点。训练与独立推理见实验记录。

当前最佳 [Hybrid 五路融合](docs/HYBRID.md) 的 Kaggle 公开准确率为 **81.70%**，较 [DINOv2 336 与纹理融合](docs/FUSION.md) 提升 2.60 个百分点。训练和导出命令见实验记录。

Hybrid 本地固定原图准确率为 99.25%，相对[加权双尺度](docs/MULTISCALE.md)在平滑度、视觉、纹理三套四折复测中均有改善。历史[自适应融合实验](docs/ROUTED.md)在平滑度分组综合持平。课程对外部预训练权重的许可仍需单独确认。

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
| compact | EfficientNet-B0 前六个特征模块，逐通道均值与标准差拼接为 224 维 | 减少参数并保留纹理变化 |

```powershell
python train.py --model residual --run outputs/residual224 --device cuda
python train.py --model dual --run outputs/dual224 --device cuda
```

3. 默认批量 32，AdamW 初始学习率 0.001，权重衰减 0.0001，余弦调度，BCEWithLogitsLoss，CUDA 自动混合精度。最多 30 轮，验证准确率连续 6 轮未提升则早停。logit ≥ 0 判为 AI。完整参数见 `python train.py --help`。
4. 在各自运行目录对比 `metrics.json` 中的验证准确率、损失和混淆矩阵。FP 为真实误判成 AI，FN 为 AI 漏判。若准确率接近 50%，先检查是否只预测一类。保留 `config.json`、验证准确率最高的 `best.pt` 和供续训的 `last.pt`。恢复包含优化器、学习率和混合精度状态，多进程增强不保证逐步完全一致。
5. 选有潜力的方案更换训练种子复测，再改变 `--size` 比较分辨率。避免用测试集调参。

### 复评基线与验证轻量模型

RGB 在第 13 轮的验证准确率为 79.25%，第 19 轮早停时训练准确率升至 88.42%，验证准确率回落到 78.69%。因此新增 compact 作为控制过拟合的候选模型。它在 14 × 14 特征图上统计 112 个通道的均值和标准差，参数由 4,008,829 降至 852,033。压缩主干也可能损失全局信息，需全量实验确认。

```powershell
python evaluate.py outputs/rgb224/best.pt
python train.py --model compact --device cuda --run outputs/compact224
python evaluate.py outputs/compact224/best.pt
```

复评脚本校验全量划分，按原阈值 0.5 生成同目录的 `best.eval.json`。混淆矩阵行是真值、列是预测，两轴均按真实、AI 排列。置信度取预测类别概率，分为 [0.5, 0.7)、[0.7, 0.9)、[0.9, 1]。在相同划分和训练设置下对比最佳验证准确率、两类召回率和训练验证差距，若有提升再换训练种子复核。

## 生成比赛文件

在 ml 环境中执行 `python predict.py outputs/rgb224/best.pt`。脚本从 `test.zip` 按模板顺序读取图片，使用验证时的缩放方式和 0.5 阈值，在本地生成 `submissions/submission.csv`。已有文件不会被覆盖，其他实验请用 `--output submissions/新文件名.csv`。生成预测与向 Kaggle 上传是两个独立步骤。

## 分布复核与相对纹理模型

使用 ml 环境，在项目根目录执行以下命令。需要原始 ZIP、模板、训练标签和 RGB 最佳权重。第一步生成逐图验证分数，第二步扫描 9,000 张图片。数据不变时可复用缓存，直接运行第三步。

```powershell
python evaluate.py outputs/rgb224/best.pt
python distribution.py
python texture_model.py
```

生成 [实验报告](outputs/texture_report.json)、[相对纹理模型](outputs/robust.joblib) 和 [候选预测](outputs/robust_candidate.csv)。输出仅保存在本地。方法、诊断与局限见[分布分析](docs/DISTRIBUTION.md)。

## 图像处理增强与集成分类

完成上一节后，在 ml 环境运行以下命令。前三步从训练集 ZIP 提取特征缓存，划分、数据和增强不变时可跳过。最后一步训练、对比模型并保存本地候选文件。

```powershell
python stress.py
python stress.py --augment
python stress.py --mixed
python train_augmented.py
```

每张训练图保留原图、一次单项处理和一次组合处理，共 6,400 张独立原图、19,200 行特征。验证图仅用于评估。Extra Trees 与直方图梯度提升分类器等权平均概率。运行后查看 `outputs/augmented_report.json`、`outputs/augmented.joblib` 和 `outputs/augmented_candidate.csv`。上述命令不会提交比赛。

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
