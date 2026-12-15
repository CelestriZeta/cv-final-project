# Hybrid 提交候选

2026-12-15。`outputs/fusion/hybrid_candidate.csv` 已提交 Kaggle，编号 59904644（ae1644f），状态 COMPLETE，公开准确率 **81.70%**。相对线上 336 版的 79.10% 净多答对 26 张。本地比较基准为[加权双尺度](MULTISCALE.md)。

## 选择依据

[上一轮](ROUTED.md)在最平滑四分之一留出组原图和缩放压缩图分别净少答对 7、6 张。本次使用原加权版的三个分支，再增加两种互补特征。先在平滑度、视觉分组比较单独加入每个分支的效果，再确定五路权重。阈值始终为 0.5，AI 分数严格超过阈值时判 1。

| 分支 | 权重 |
| --- | ---: |
| 原纹理树集成 | 15% |
| DINOv2-Small 336 | 10% |
| DINOv2-Small 504 | 20% |
| DINOv2-Base 336 | 40% |
| 局部残差特征分类头 | 15% |

新增 Base 分支与 Small 相同，取第 3、6、9、12 层的 CLS、图像块均值及标准差，得到 9,216 维。新残差分支对 512、256 两个尺度的 RGB、亮度和两个色差通道减去局部均值，再用局部残差能量归一化，统计矩、跨通道相关性、不同像素间距的空间相关性及周期相位差异，合计 648 维。特征本身无须训练。两条新分支均在原图与 mixed 增强图上训练三组分类头，种子 42、17、91，沿用 fusion.py 的 10 轮 AdamW。每折重训所有分类器和标准化统计量。

| 固定验证集对照 | 原图 | 二次压缩 | 综合 | WebP |
| --- | ---: | ---: | ---: | ---: |
| 加权双尺度 | 98.69% | 95.17% | 97.21% | 93.19% |
| 原版 70% + 残差 30% | 99.44% | 95.00% | 97.66% | 93.06% |
| 原版 70% + Base 30% | 99.00% | 96.58% | 97.98% | 94.19% |
| 仅 Base | 99.00% | 97.25% | 98.23% | 93.81% |
| **Hybrid** | **99.25%** | **97.17%** | **98.38%** | **94.56%** |

固定验证集 1,600 张，Hybrid 纠正 15 张、新错 6 张，误判 9 张真实图片、漏判 3 张 AI 图片。综合沿用原图与同图扰动平均分各占一半，提升 1.16 个百分点，配对 95% 区间为 +0.69 至 +1.65。WebP 单独评估，净多答对 22 张。仅 Base 在个别条件更优，但视觉分组原图有一折少答对 6 张。单独给残差 30% 在原图上较好，压缩表现不稳定。

## 分组复测

数据清单版本 `815319ff253dce73b08e4e7c19f5e857127bf0df`，划分种子 42。仅用 6,400 张训练图做三套四折。平滑度和视觉分组与上轮相同。新增纹理分组，从原图的 158 维纹理比值逐图取 log1p 再 L2 归一化，用 KMeans 分 80 簇（种子 812），按簇 GroupKFold 留出。聚类仅用于分组，分类器不接收簇标签。三套分组均在同折对比原版和 Hybrid，图像的所有增强版本随原图一起留出。

| 分组 | 原图准确率变化 | 缩放压缩准确率变化 | 综合增益及 95% 区间，百分点 |
| --- | ---: | ---: | ---: |
| 平滑度 | 97.80% → 98.36% | 93.77% → 96.06% | +1.43 [+1.14, +1.73] |
| 视觉 | 97.75% → 98.38% | 94.20% → 96.20% | +1.31 [+0.99, +1.63] |
| 纹理 | 98.34% → 98.77% | 94.67% → 96.81% | +1.28 [+0.97, +1.59] |

12 折中每折原图和压缩图均净改善。最平滑的 1,600 张原图净多答对 7 张、对应压缩图净多答对 36 张。综合为同图两种条件等权，按原图或整簇配对重采样 5,000 次，种子 2026。不同划分复用相同图片，分支方案和权重也参考了本地结果，区间未校正模型选择及重复训练波动。没有真实外部来源标签，不能推算 Kaggle 分数。课程对预训练权重许可仍需确认。

## 复现

先按[双尺度说明](MULTISCALE.md)准备纹理模型、Small 特征和分类头，再按[WebP 步骤](ROUTED.md)生成纹理及 Small 的 WebP 缓存。使用 [Meta DINOv2-Base 固定版本](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415)，脚本会检查 safetensors 的 SHA-256。已经有本地权重时跳过下载。

```powershell
conda activate ml
hf download facebook/dinov2-base config.json model.safetensors --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415 --local-dir checkpoints/dinov2-base
python residual_features.py
python deep_features.py --base --size 336 --batch-size 32 --views train mixed full jpeg resize blur chain double webp test
python domain_probe.py residual
python domain_probe.py base_336
python domain_probe.py hybrid
python domain_probe.py hybrid --export
python domain_probe.py hybrid --verify
```

以下命令复现三套分组。组合模型按行号、图片路径和折号对齐两条新分支的折外分数。改变数据、划分或特征算法后需重新生成相应缓存。

```powershell
python crosscheck.py --save-baseline
python crosscheck.py --save-baseline --visual
python crosscheck.py --save-baseline --texture
python domain_probe.py residual --oof
python domain_probe.py residual --texture
python domain_probe.py base_336 --oof
python domain_probe.py base_336 --texture
python domain_probe.py hybrid --oof
```

报告见 `outputs/fusion/hybrid_{fixed,smooth,visual,texture}.json`。本地 CSV 重载分类头并重算后逐行一致，真实 489、AI 511，与原加权版有 80 条不同，与线上 336 版有 92 条不同。文件 SHA-256 为 `5e1b746521c7d9b373b697d5f99aa8b4fe7983aa92df74b3a7805909d2d52e84`。
