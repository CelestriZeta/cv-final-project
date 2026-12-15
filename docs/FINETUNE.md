# Compact 420 共享编码 LoRA

2026-12-15。建议优先线上验证 `outputs/fusion/compact_aug420_shared_lora_1_candidate.csv`。本轮未提交。线上参照仍为 [Hybrid](HYBRID.md) 81.70% 和 [Compact 单头](COMPACT.md) 80.80%。

## 模型

原 Compact 的冻结 Base 420、9,864 维视觉及残差特征、种子 42 分类头完整保留。并行分支复制 DINOv2-Base 的第 6 个预训练块，在其注意力 Q、V 和 MLP 的 fc1、fc2 加秩 8、缩放因子 2 的 LoRA。共 86,016 个可训练的低秩参数。第 5 层输出的 30×30 网格中每个 3×3 单元保留中心块，得到 100 个图像块和 CLS。训练随机取一个 5×5 子网格，推理用互补的四个子网格，分别含 CLS。对每组计算 CLS、图像块均值和标准差，再对四组取均值。新增 2,304 维与原特征拼接，送入 12,168 → 256 → 1 分类头。两头 sigmoid 分数等权平均，严格大于 0.5 判 AI。

训练时只更新复制块中的低秩参数及新增分类头。导出前把低秩增量合回该块的预训练权重，主干第 6 层没有被覆盖。整张图只通过一次完整骨干，另有小规模第 6 块计算。发布候选使用本地 Base 权重和约 51 MB 的 `ft_shared.pt`。它包含原分类头、新分类头和合并后的第 6 块。文件名末尾的 1 表示一个训练种子。

## 选择过程

数据清单版本 `815319ff253dce73b08e4e7c19f5e857127bf0df`，种子 42 的 6,400/1,600 分组划分。首轮更新单个完整块，4 轮、学习率 2e-5，使用抽样块替换原有对应层统计。第 12 块和第 6 块在最平滑留出组原图各少答对 1 张，压缩图分别少答对 4、13 张，均未采用。首次低秩试验的 25 块训练与 100 块推理不一致，结果也未采用。

最终方案保留原特征，训练、标准化和推理使用相同的子网格大小。新增分支使用原图、mixed 和 [soft 保边增强](COMPACT_TUNE.md)。6 轮 AdamW，批量 128，低秩参数学习率 0.00015，分类头 0.001，余弦衰减，权重衰减 0.05，标签平滑至 0.02 和 0.98。视觉统计量在训练折内拟合，新分支统计量从其中随机取 1,536 个样本估计。第 6 块单用在最平滑组净多答对 11、25 张，第 12 块为 6、16 张。第 6 块单用时视觉和纹理分组平均回退，故保留原头互补。

## 同图配对结果

按 [Hybrid 的三套四折](HYBRID.md) 重训，所有视图随原图留在同一折。每套使用 6,400 张，综合指标对同图原图和缩放压缩各占一半。种子 42。以下增益及 95% 区间单位为百分点。

| 分组 | 原图 Compact → 新版 | 压缩 Compact → 新版 | 相对 Compact 综合 | 相对 Hybrid 综合 |
| --- | ---: | ---: | ---: | ---: |
| 平滑度 | 98.67% → 98.92% | 96.39% → 96.59% | +0.23 [+0.08, +0.38] | +0.55 [+0.31, +0.79] |
| 视觉 | 98.84% → 98.88% | 96.55% → 96.64% | +0.06 [−0.08, +0.19] | +0.47 [+0.21, +0.72] |
| 纹理 | 99.00% → 99.13% | 97.13% → 97.31% | +0.16 [+0.04, +0.27] | +0.43 [+0.14, +0.73] |

平滑度折中，种子 42、17、91 的新旧同种子对照综合分别提升 0.23、0.35、0.23 个百分点，最平滑四分之一的原图和压缩图分别净多答对 8/11、9/20、6/7 张。额外两个种子只复测平滑度。零学习率对照固定分支结构、增强、分类头训练和初始化，只冻结适配器。相比此对照，微调在平滑度、视觉、纹理分组各净多答对 8、8、5 个原图或处理图样本，综合增益约 0.063、0.063、0.039 个百分点，纹理区间下界为零。增益也有增强与双头融合的贡献。

在反复使用的固定集，原图 99.50% → 99.38%（新增 2 个误判），原有综合 99.14% → 99.05%，固定 WebP 95.31% → 95.63%，中值滤波 98.94% → 99.06%。锁定等权后，直接读取原图确认准确率与缓存评估一致。额外对 1,600 张验证图随机缩至 256–448 像素、WebP 质量 70–95、线性恢复，种子 92812 加行号，结果 93.88% → 93.56%，净少答对 5 张。分组区间用 5,000 次按原图或整簇配对重采样（种子 2026）。各分组共用同一批图片，区间未校正模型选择，不能视作独立外部测试或线上收益承诺。

## 复现

先按 Compact、平滑图专项和 Hybrid 文档准备 Base 420、局部残差、soft、WebP、中值滤波缓存、原单头权重及 Hybrid 折外分数。仅复现最终方案只需缓存第 6 块输入。第 12 块为可选筛选对照。

```powershell
conda activate ml
python token_cache.py --blocks 6 --views train mixed soft full jpeg resize blur chain double webp median
python finetune.py --block 6 --soft --lora --lr 0.00015 --epochs 6 --fixed
python finetune.py --block 6 --soft --lora --lr 0.00015 --epochs 6 --tags smooth visual texture
python finetune.py --block 6 --soft --lora --lr 0.00015 --epochs 6 --seed 17
python finetune.py --block 6 --soft --lora --lr 0.00015 --epochs 6 --seed 91
python finetune.py --block 6 --soft --lora --lr 0 --epochs 6 --tags smooth visual texture
python ft_review.py --control --replicate --pack
python ft_audit.py --clean
python ft_audit.py
python compact_predict.py outputs/fusion/ft_shared.pt
python compact_predict.py outputs/fusion/ft_shared.pt --verify
```

报告在 `outputs/fusion/ft_shared_review.json` 和 `ft_audit_*.json`。从测试 ZIP 两次独立推理，耗时 17.22、17.27 秒（不含权重加载）。结果一致，真实 505、AI 495，相对原 Compact 改变 29 条，相对 Hybrid 改变 62 条。CSV 的 SHA-256 为 `0c736e4ed5c2212f0c029d02b085ecd024afe383465a9f911c6f307c161f22ac`。
