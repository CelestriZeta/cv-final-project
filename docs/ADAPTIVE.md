# Compact LoRA 自适应融合

2026-12-15。数据版本 `815319ff253dce73b08e4e7c19f5e857127bf0df`。参照为已提交的 [Compact LoRA](FINETUNE.md) 81.30% 和本地 [WebP 专项版](CODEC.md)。沿用种子 42 的 6,400/1,600 划分，只在训练折拟合统计量，同图各版本随原图划分。测试集仅用于生成和核对预测。

## 结构与训练

沿用一次 DINOv2-Base 420 前向、原 LoRA 双头和 WebP 专项头。额外三个 MLP 复用现有特征，沿用 `fusion.fit` 的 256 隐藏维、Dropout 0.35、AdamW、余弦衰减和 10 轮训练。

- 原图专家只用 648 维局部残差，在未经增强的原图上学习真假分类。
- 处理图专家使用第 3、6 层共 4,608 维统计量，在原图、mixed、extra 和 detail 上训练。detail 的随机种子为 960000 加训练行号，先缩至 240 至 504 像素，再随机反锐化掩模增强，60% 概率加高斯噪声，随后 JPEG 压缩并随机插值恢复。JPEG 种子为 970000 加行号。
- 用另一个 648 维残差分类头区分原图与 mixed、extra、codec、soft 四种视图。它输出的原图概率决定原图专家占比，剩下分给处理图专家。

令 WebP 检测概率为 p。两个专家的混合分数以 0.4 × (1 − p) 的权重加入原 LoRA，其余保留原 LoRA。随后用原 WebP 权重 1.5 × max(0, p − 0.5) 融合专项分数。最终分数严格大于 0.5 判 AI。权重不依据测试集预测调整。

## 选择过程

初筛按折比较单独加入残差、浅层、深层及全部视觉特征。直接以 40% 权重加入纯原图残差模型在视觉分组原图多答对 30 张，但缩放压缩图少答对 57 张。相同权重的浅层模型在压缩图多答对 34 张。因此用原图检测头选择两类证据。

首版未用 detail，平滑度、视觉、纹理的四折综合增益分别为 0.164、0.336、0.102 个百分点。新增裁剪锐化测试从 94.81% 回退到 93.81%，其中 AI 漏检从 79 增至 97，故补充 detail 后重新训练浅层头。饱和度分组在确定新配方后才用于复核，按各图 HSV 饱和度均值排序，依次每 1,600 张留一折。

## 锁定配方的本地结果

种子 42。每套四折覆盖 6,400 张，原图与 mixed 等权。表中均为准确率变化，单位为百分点。以原图或整个视觉、纹理簇为单位配对重采样 5,000 次，种子 2026。

| 分组 | 相对 LoRA 原图 | 相对 LoRA 压缩 | 相对 LoRA 综合及 95% 区间 | 相对 WebP 专项综合 |
| --- | ---: | ---: | ---: | ---: |
| 平滑度 | +0.109 | +0.125 | +0.117 [−0.047, +0.289] | +0.156 |
| 视觉 | +0.172 | +0.391 | +0.281 [+0.116, +0.457] | +0.289 |
| 纹理 | +0.203 | −0.063 | +0.070 [−0.087, +0.235] | +0.055 |
| 饱和度 | +0.219 | +0.078 | +0.148 [0, +0.305] | +0.148 |

平滑度另用种子 17、91 重训所有头与 LoRA，综合变化分别为 +0.086、+0.188 个百分点。饱和度原图增益区间 [+0.078, +0.375]。几套划分使用同一批训练图，多个方案曾在其上筛选，区间未校正选择偏差。

| 固定验证场景 | LoRA | 新版 | 净多答对 |
| --- | ---: | ---: | ---: |
| 原图 | 99.375% | 99.688% | 5 |
| 固定 WebP | 95.625% | 96.938% | 21 |
| 随机 WebP | 93.563% | 96.313% | 44 |
| 加噪 JPEG | 96.625% | 97.375% | 12 |
| Gamma 变化 | 99.438% | 99.438% | 0 |
| 裁剪锐化再压缩 | 94.813% | 94.750% | −1 |

每行 1,600 张。原图纠正 5 张真实图，无新增错误。随机 WebP 和加噪 JPEG 的配对增益区间为 [+1.94, +3.63] 和 [+0.19, +1.31]。WebP 收益主要来自原专项头。Gamma 范围 0.75 至 1.35，种子 810000 加行号。裁剪锐化测试裁至 340 至 489 像素，固定强度锐化、JPEG 质量 72 至 95，Lanczos 恢复，种子 820000 加行号。裁剪锐化仍多漏检 2 张 AI 图，少误报 1 张真实图。常规固定综合 99.05% → 99.22%，变化区间 [−0.01, +0.38]。链式压缩 98.67% → 98.58%。

## 复现

先按 [WebP 专项记录](CODEC.md) 生成原模型、训练视图和折外缓存。若缺失 `outputs/distribution.csv`，先运行 `python distribution.py`。

```powershell
conda activate ml
python deep_features.py --base --size 420 --batch-size 24 --views detail
python finetune.py --block 6 --soft --lora --lr 0.00015 --epochs 6 --tags saturation
python adaptive_lora.py --fixed --detail
python adaptive_lora.py --detail --tags smooth visual texture saturation
python adaptive_lora.py --detail --seed 17
python adaptive_lora.py --detail --seed 91
python ft_audit.py --detail --clean
python ft_audit.py --detail
python ft_audit.py --detail --noise
python ft_audit.py --detail --tone
python ft_audit.py --detail --sharpen
python compact_predict.py outputs/fusion/adaptive_detail.pt
python compact_predict.py outputs/fusion/adaptive_detail.pt --verify
```

首版对照使用 `python adaptive_lora.py --fixed` 和 `python adaptive_lora.py`，审计时把 `--detail` 换成 `--adaptive`。报告位于 `outputs/fusion/adaptive_detail*.json`。

2026-12-15 提交 59909839（99b5cd3），COMPLETE，公开准确率 **80.50%**。相比原 LoRA，50 条差异中改对 21 张、改错 29 张，净少答对 8 张。低于 Hybrid 1.20 个百分点。仅凭总分无法定位具体误判或归因到单个分支。候选 `outputs/fusion/compact_aug420_adaptive_detail_1_candidate.csv` 从测试 ZIP 重算两次一致，真实 519、AI 481。相对原 LoRA、WebP 专项和 Hybrid 分别改变 50、34、70 条。SHA-256 为 `87ca5408160f8ad0a70ef051664f5072451a3016aacb79921992806bd6bd48d0`。
