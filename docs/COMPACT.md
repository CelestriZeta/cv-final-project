# 精简版图像检测器

2026-12-15。Compact 420 增强单头版提交 59905808（3ff4e60），状态 COMPLETE，Kaggle 公开准确率 **80.80%**。相较 [Hybrid](HYBRID.md)（81.70%）净少答对 9 张。保留 Hybrid 为准确率基准，Compact 为轻量备选。公开分数无法定位具体误判图片。

## 结构

从三次视觉编码减少到一次。保留冻结的 DINOv2-Base 和 648 维局部残差统计，移除 Small 的两个尺度、158 维手工纹理特征以及两种树模型。420 × 420 输入产生 30 × 30 个图像块，取第 3、6、9、12 层的 CLS、图像块均值和标准差。对 9,216 维视觉特征与从 512 和 256 两个尺度提取的 648 维残差先拼接，用单个 MLP 输出 AI 分数，严格大于 0.5 判 AI。标准化只用训练折拟合。

首选 aug420 单头，种子 42，9,864 → 256 → 1，沿用 Hybrid 的 LayerNorm、GELU、Dropout 0.35、标签平滑和 10 轮 AdamW。共 2,526,209 个可训练参数，旧版为 14,665,740 个，均不计冻结骨干与树模型。训练时每张图片使用原图、随机缩放压缩图和 [extra 增强](ROUTED.md)，共 19,200 个训练样本。推理只用原图。训练和实际推理无需加载旧版，只有复测对照时才读取旧模型或其折外预测。

## 实验设置

| 方案 | 固定原图 | 固定综合 | WebP | 最平滑组原图、压缩图净多答对 |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 99.25% | 98.38% | 94.56% | 0、0 |
| 336 增强三头 | 99.44% | 98.98% | 95.63% | −8、−15 |
| 420 常规三头 | 99.38% | 98.76% | 94.81% | +5、−1 |
| 420 增强三头 | 99.25% | 98.92% | 95.69% | −3、−22 |
| **420 增强单头** | **99.50%** | **99.14%** | **95.31%** | **−1、−10** |

固定集纠正 4 张，无新增错误，误判真实 5 张、漏判 AI 3 张。固定综合提升 0.76 个百分点，配对 95% 区间为 +0.48 至 +1.07。相对 Hybrid 的平滑度、视觉、纹理分组综合增益分别为 +0.32 [+0.07, +0.57]、+0.41 [+0.16, +0.67]、+0.27 [−0.01, +0.56] 个百分点。纹理组区间包含零，最平滑组有回退。优先单头基于精简程度与平均表现，若优先考虑最平滑组，保留 420 常规三头作备选。三头取种子 42、17、91 的平均，单头取第一个种子，不能保证换种子后仍然领先。

使用清单版本 `815319ff253dce73b08e4e7c19f5e857127bf0df`，种子 42，按原图划分 6,400/1,600。固定集综合指标沿用原图与同图扰动平均各占一半，WebP 单列。在 6,400 张训练图上沿用 Hybrid 的三套四折。各折所有增强版本跟随原图。按原图或整簇做配对重采样 5,000 次，种子 2026。比较参考了这些结果，区间未校正模型选择，多套划分也复用了同一批图片。

先用已有折外分数检查去掉分支的影响。仅用 Base 336 时，平滑度、视觉和纹理分组的原图分别净少答对 36、33、31 张。再加入 30% 残差分数，原图分别净变化 +5、+8、−2。改为拼接后训练。开发时对照了额外相邻图像块差异统计、单头、按处理痕迹衰减残差、提高残差幅度和新增增强。单头筛选只用于排除方案。额外空间统计在视觉组压缩图上有退化。将残差标准化后的幅度提高到 1.6 倍，420 版固定集原图达到 99.50%，但最平滑的四分之一压缩图比 Hybrid 少答对 13 张。

速度测试采用 RTX 4060、CUDA 混合精度、每批 16 张，预热 3 次后交替测量 12 次取中位数。只计 GPU 上的 Transformer 编码和池化，使用合成输入，不含读图、缩放、残差、树和分类头。Hybrid 每张 13.42 ms，Base 420 每张 9.70 ms，Base 336 每张 6.00 ms。完整推理另行计时，不能直接套用编码加速比。

## 训练与推理

按 [Hybrid 说明](HYBRID.md)准备数据和 Base 权重。原图及 mixed 已有 420 空间统计缓存时，脚本也能逐层去除空间统计列复用。测试无需预提取特征。

```powershell
conda activate ml
python deep_features.py --base --size 420 --batch-size 24 --views train mixed extra
python residual_features.py --views train mixed extra
python compact_fusion.py aug420 --single --train-only
python compact_predict.py outputs/fusion/compact_aug420_joint_1.pt
python compact_predict.py outputs/fusion/compact_aug420_joint_1.pt --verify
```

本机读取测试 ZIP、预处理和预测 1,000 张图片共 17.03、17.06 秒（批量 24，不含加载权重）。两次输出一致，真实 486、AI 514，与 Hybrid 相差 75 条。提交前再次重算并核对 `outputs/fusion/compact_aug420_joint_1_candidate.csv`，耗时 17.16 秒。

复测需先按 Hybrid 文档生成折外缓存、原模型和压力测试数据。该次折外报告的 `joint_first` 是单头，`joint` 是三个种子的平均。

```powershell
python deep_features.py --base --size 420 --spatial --batch-size 24 --views train mixed full jpeg resize blur chain double webp
python residual_features.py --views full jpeg resize blur chain double webp
python compact_fusion.py aug420 --tags smooth visual texture
python compact_fusion.py aug420 --single --fixed
python compact_fusion.py plain --fixed
python benchmark_encoder.py
```
