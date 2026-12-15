# Compact 420 平滑图专项实验

2026-12-15。参照为线上 80.80% 的 [Compact 单头](COMPACT.md)，不改变其推理结构、参数量、分辨率或 0.5 阈值。新增 `replace` 作为平滑图专项候选。保留原版作为通用 Compact 基准，线上最高分仍为 Hybrid 81.70%。本轮未提交。

## 训练变化

继续使用清单版本 `815319ff253dce73b08e4e7c19f5e857127bf0df`、种子 42 的 6,400/1,600 划分和原单头优化器。训练图按原图、mixed 和第三个版本排列，每图 3 个版本。原版第三个版本是 extra。新候选改为 soft，取边长 384 至 512 的随机方形区域，双三次插值放回 512，再做保边双边滤波。半数概率再执行随机缩放压缩。裁剪和滤波使用 340000 加全局训练行号，混合处理使用 450000 加行号。训练 10 轮共 19,200 个样本，所有同源版本留在同一折。测试不做上述处理。

平滑度四折按原图相邻灰度相等比例排序。最平滑的四分之一（1,600 张）整体留出时，训练缺少天然平滑图片。以下均为同种子新旧模型对同图的净多答对数。

| 训练种子 | 最平滑组原图 | 最平滑组缩放压缩 | 全部平滑度折原图 | 全部平滑度折缩放压缩 |
| --- | ---: | ---: | ---: | ---: |
| 42 | +11 | +16 | +16 | +2 |
| 17 | +11 | +16 | +14 | +6 |
| 91 | +12 | +23 | +14 | +25 |

种子 42 最平滑组原图 97.19% → 97.88%，压缩图 93.44% → 94.44%。按图 5,000 次配对重采样的增益 95% 区间分别为 +0.13 至 +1.25、+0.25 至 +1.75 个百分点。压缩图漏判 AI 从 65 降至 47，同时误判真实图从 40 增至 42。不同种子共享图片，区间未校正多次筛选。

## 代价与选择

| 条件 | 原单头 | replace |
| --- | ---: | ---: |
| 固定原图 | 99.50% | 99.44% |
| 固定综合 | 99.14% | 98.94% |
| WebP | 95.31% | 94.06% |
| 新增 3×3 中值滤波 | 98.94% | 98.44% |

固定综合仍按原图和各图扰动均值各半，WebP、中值滤波另计。种子 42 的平滑度、视觉、纹理三套四折综合变化分别为 +0.14、−0.07、−0.02 个百分点，三个配对区间均包含零。专项结果不能推算线上分数。更改 Dropout、标签平滑、训练轮数、跨图及同图插值、特征归一化等 14 种方案均未在平滑度四折同时提升原图和处理图。追加 soft、重复 mixed、合并参数、混合特征和部分替换也没有稳定全面改善。只替换 extra 中带缩放压缩的部分保住了固定综合，但 WebP 下降 1.50 个百分点。

## 复现

先按 Compact 和 Hybrid 说明准备 420 原版特征、压力测试、基准模型及三套分组缓存，再在项目根目录运行。固定集对照同时生成权重，测试推理仅需 Base 权重和新分类头。

```powershell
conda activate ml
python deep_features.py --base --size 420 --views soft median --batch-size 24
python residual_features.py --views soft median
python compact_tune.py screen low_drop hard mix paired long weak_res
python compact_tune.py regular norm norm_drop drop strong drop_res smooth transfer norm_transfer
python compact_tune.py soft replace soft repeat --tags smooth visual texture
python compact_tune.py confirm replace --seeds 17 91 --tags smooth visual texture
python compact_tune.py soft replace soft repeat --fixed
python compact_tune.py balance merge swap blend --tags smooth visual texture
python compact_tune.py balance merge swap blend --fixed
python compact_tune.py select select partial double --tags smooth visual texture
python compact_tune.py select select partial double --fixed
python compact_tune.py confirm replace merge blend --audit
python compact_tune.py select select partial double --audit
python compact_predict.py outputs/fusion/compact_aug420_replace_42_1.pt
python compact_predict.py outputs/fusion/compact_aug420_replace_42_1.pt --verify
```

结果在 `outputs/fusion/tune_*.json`。默认以种子 42 原版为参照，换种子时查看 matched_seed_net 和 matched_seed_last 同种子对照。仅 smooth 的末折代表最平滑组。
