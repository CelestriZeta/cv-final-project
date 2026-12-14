# DINOv2 与增强纹理模型融合

## 线上基线 · 336 像素

后续未提交的改进见[双尺度实验](MULTISCALE.md)。

2026-12-14，代码版本 `d84b06b` 的 336 版提交（编号 `59868530`）获得 Kaggle 公开分数 **0.79100**，比 Augmented Ensemble 的 0.64500 提高 14.60 个百分点。224 版未单独提交，无法从线上成绩分离分辨率调整的贡献。

保留 50% 纹理模型和 50% DINOv2-Small 概率融合，只把 DINOv2 输入从 224 改为 336 并重新拟合三个分类头。每张图片的图像块由 256 增至 576，增加了提取特征的计算量。无需在推理时同时跑两个分辨率。

| 方案 | 固定验证集原图 | 综合 | 四组留出原图 | 四组留出缩放压缩 |
| --- | ---: | ---: | ---: | ---: |
| 原 224 | 97.125% | 95.64% | 96.27% | 92.73% |
| 224 水平翻转平均 | 97.000% | 95.39% | 未复测 | 未复测 |
| 224、336、纹理三路等权 | 97.063% | 95.92% | 96.69% | 93.45% |
| 336 与纹理等权 | 97.875% | 96.33% | 97.22% | 93.31% |

固定验证集错 34 张，含 23 张真实照片和 11 张 AI 图片。相对 224 版纠正 20 张、新增 8 张错误。三次单头与纹理融合的准确率为 97.81%、97.69%、98.00%。

将原训练集 6,400 张按水平相邻灰度相同比例升序排列，均分四组，每次完整排除一组及其增强版本，用其余 4,800 张重拟合纹理分类器和两种分辨率的分类头。四组原图分别净多答对 13、19、10、19 张，共 61 张。按图配对重采样 5,000 次，原图提升 0.95 个百分点（95% 区间 0.64–1.27），缩放压缩提升 0.58 个百分点（0.11–1.03）。区间仅反映固定预测下的样本波动，未计入各折训练集重叠、模型选择和未知来源变化。双尺度在部分压缩测试表现略好，整体优先单尺度 336。

完成下方 224 基线后运行以下命令。翻转特征只用于消融比较。复测会重新拟合临时模型，不覆盖正式权重。

```powershell
python deep_features.py --dino --flip --batch-size 32 --views full jpeg resize blur chain double test
python deep_features.py --dino --size 336 --batch-size 32
python refine.py
python refine.py --reload
python crosscheck.py
```

在 `outputs/fusion/` 下，当前候选为 `dino336_candidate.csv`，三份分类头为 `dino_336_{42,17,91}.pt`。指标见 `refined_report.json` 和 `crosscheck.json`。旧版候选文件保留用于对照。

## 224 像素基线

224 版仅在本地评估。两个分辨率的模型均使用外部预训练权重，课程材料尚未明确其参赛许可。

## 模型与选择依据

参考 [Ojha 等人的跨生成器检测研究](https://openaccess.thecvf.com/content/CVPR2023/papers/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.pdf) 和[冻结特征的层与池化研究（预印本）](https://www.preprints.org/manuscript/202611.2670)，比较三种冻结编码器与既有纹理分类器的互补性。表中数值均为本项目实测。

输入取完整 RGB 图像，以面积插值缩到 224，使用 ImageNet 通道归一化。CNN 汇总四个阶段的空间均值和标准差。DINOv2-Small 在第 3、6、9、12 层取 CLS 向量及图像块向量的均值、标准差，共 4,608 维。每个网络的分类头只用训练折计算标准化参数，含 256 维隐藏层、LayerNorm、GELU、Dropout 0.35。训练使用 6,400 张原图及其缩放压缩版本，共 12,800 条样本，AdamW、学习率 0.001、余弦退火、10 轮、批量 256。种子 42、17、91 独立拟合分类头并平均概率。

| 方案 | 原图 | 缩放压缩 | 二次压缩 | 综合 |
| --- | ---: | ---: | ---: | ---: |
| 上版增强纹理模型 | 92.75% | 75.58% | 72.58% | 84.60% |
| 两个 CNN 与纹理融合 | 96.25% | 90.58% | 89.17% | 93.43% |
| 三个深度网络与纹理融合 | 96.94% | 92.83% | 91.33% | 94.76% |
| DINOv2 单独使用 | 95.63% | 93.83% | 94.33% | 94.84% |
| DINOv2 与纹理融合 | **97.125%** | **94.25%** | 93.83% | **95.64%** |

融合时深度分支的平均 AI 概率与纹理分支概率各占一半，超过 0.5 判 AI。最终选 DINOv2 和纹理两路。单用 DINOv2 在二次压缩下略好，加入 CNN 未提高综合表现。综合指标按原图分组，每张图原图占一半、对应的[处理版本](DISTRIBUTION.md)平均占一半。该指标用于鲁棒性对照，比赛按原图准确率计分。

原验证集 1,600 张中，真实照片误判 29 张，AI 漏判 17 张。与上版相比净多答对 70 张，提升 4.375 个百分点，配对 bootstrap 95% 区间为 3.06–5.69 个百分点。该验证集反复用于开发，区间未校正模型选择偏差。

## 改变划分后的复测

选定方案后，从原训练集按水平相邻灰度相同比例留出最平滑的 25%（563 张真实、1,037 张 AI），排除这些图片的全部视图。重新用其余 4,800 张拟合纹理分类器、标准化及三个神经网络分类头。冻结编码器只复用与标签无关的特征。复测不覆盖正式权重。

| 复测条件 | 旧版 | 融合 | 提升的配对 95% 区间 |
| --- | ---: | ---: | ---: |
| 平滑原图 | 86.31% | 95.44% | +7.38 至 +10.94 个百分点 |
| 同一批图再缩放压缩 | 72.56% | 91.50% | +16.75 至 +21.19 个百分点 |

平滑原图平衡准确率从 82.38% 升至 94.21%。三次单独分类头与纹理融合的准确率为 95.31%、95.19%、95.44%。每个区间以同一张图上新旧模型答对与否的差为单位，重采样 5,000 次，种子 2026。两行共享原图，不合并计算样本数。复测来自同一比赛数据源，不能证明跨生成器或线上表现。

## 复现与文件

使用 README 的 ml 环境和纹理集成产物。将 [Meta 官方配置](https://huggingface.co/facebook/dinov2-small/resolve/main/config.json) 和 [模型权重](https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors) 放入 `checkpoints/dinov2-small/`。当前本机已备好，脚本校验权重 SHA-256。实测 transformers 5.21.1。

```powershell
python deep_features.py --dino
python fusion.py --dino-only
python verify_fusion.py
python confirm_fusion.py
```

可选对照实验先运行 `python deep_features.py` 提取 torchvision ConvNeXt-Tiny、ResNet-50 的 ImageNet V1 特征，再运行 `python fusion.py --cnn-only` 和 `python fusion.py`。缓存按视图和路径顺序匹配，改变图像、预处理或编码器时请另存旧缓存并重新提取。

结果在 `outputs/fusion/`。224 基线文件为 `dino_texture_candidate.csv`，预测真实 509、AI 491。三个分类头为 `dino_42.pt`、`dino_17.pt`、`dino_91.pt`，纹理分支为 `outputs/augmented.joblib`。逐项指标见 `dino_texture_report.json`，权重复核和变更划分复测见 `verified.json`、`confirmation.json`。各命令均不提交 Kaggle。
