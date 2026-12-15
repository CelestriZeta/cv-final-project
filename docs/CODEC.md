# Compact LoRA 的 WebP 专项改进

2026-12-15。基准为 [Compact LoRA](FINETUNE.md) 公开准确率 81.30%。本轮仅本地验证。数据清单版本 `815319ff253dce73b08e4e7c19f5e857127bf0df`，种子 42 划分 6,400 张训练、1,600 张固定验证。每张训练图新增一次 WebP 往返，种子 620000 加训练行号，边长 224 至 512，质量 60 至 98，下采样和还原时随机选择插值方法。同源图始终同折，标准化仅用本折训练部分。

## 方案选择

直接重训原分类头，保留 LoRA 分支。原图、mixed、extra 和 WebP 四种视图使固定 WebP 从 95.625% 升至 97.00%，但平滑度四折综合下降 0.164 个百分点，配对 95% 区间 [−0.328, −0.008]。再加入 soft 保边增强后，固定 WebP 为 96.75%，平滑度综合仍下降 0.109 个百分点。两者均不采用。

最终保留原有两头与微调权重。复用 9,864 维输入，新增 64 维隐藏层，两个输出分别预测训练图是否经过新增 WebP 流程、是否由 AI 生成。联合训练五种视图，WebP 视图的真假损失乘 5，检测损失等权。AdamW 训练 10 轮，批量 256，学习率 0.001，余弦衰减。检测概率 p 决定专项分数权重 max(0, p − 0.5) × 1.5，剩余权重归原 LoRA。最终概率严格大于 0.5 判 AI。只做一次完整编码，新增 631,618 个可训练参数。检测概率衡量与增强图的相似性，不能证明图片的实际编码历史。

## 验证结果

| 测试 | 原 LoRA | 专项版 | 净多答对 |
| --- | ---: | ---: | ---: |
| 原图 | 99.375% | 99.375% | 0 |
| 固定 WebP | 95.625% | 96.938% | 21 |
| 随机 WebP | 93.563% | 96.313% | 44 |
| 新增加噪 JPEG | 96.625% | 96.688% | 1 |

种子 42。固定综合均为 99.05%，仍按原项目定义，不含 WebP、中值滤波和加噪 JPEG。随机 WebP 沿用原审计流程，真实图误报 97 → 52，AI 漏检 6 → 7。固定 WebP 真实图误报 64 → 36，AI 漏检 6 → 13。按原图配对重采样 5,000 次，固定、随机 WebP 增益的 95% 区间分别为 [0.56, 2.06]、[1.94, 3.63] 个百分点。加噪 JPEG 用种子 740000 加行号，Lanczos 缩至 280 至 480 像素，加标准差 2 的高斯噪声，JPEG 质量 88，双三次恢复。其增益区间包含零。

固定 LoRA，仅更换专项头种子 17、91 时，固定 WebP 分别净多答对 25、28 张。按原三套四折重训专项头，配对同折 LoRA 折外分数。种子 42 平滑度、视觉、纹理的原图与 mixed 等权综合变化分别为 −0.039、−0.008、+0.016 个百分点，区间均含零。平滑度同种子配对 17 和 91 各下降 0.016 个百分点。固定验证图反复用于开发，WebP 为针对性训练，不能推断普遍提升。

## 复现

先按 [LoRA 实验记录](FINETUNE.md) 准备权重、缓存和折外分数。前两条 codec_head 命令仅用于直接重训对照。

```powershell
conda activate ml
python deep_features.py --base --size 420 --batch-size 24 --views codec
python residual_features.py --views codec
python codec_head.py --tags smooth visual texture
python codec_head.py --fixed
foreach ($seed in 42,17,91) {
    python codec_router.py --fixed --seed $seed
    python codec_router.py --seed $seed
}
python ft_audit.py --router
python ft_audit.py --router --noise
python compact_predict.py outputs/fusion/codec_router.pt
python compact_predict.py outputs/fusion/codec_router.pt --verify
```

报告位于 `outputs/fusion/codec_router*.json`。种子 42 的 `outputs/fusion/compact_aug420_codec_router_1_candidate.csv` 两次从 ZIP 独立推理一致，真实 513、AI 487。和原 LoRA 有 16 条预测不同，其中 12 条由 AI 改为真实，4 条相反。SHA-256 为 `9e73eedecda6e0f3640b28bf123c2c8f508ce36c1a018bc18a33054bb47541fe`。
