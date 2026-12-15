# 项目工作记忆

更新于 2026-12-15。当前线上最佳为 [Hybrid 五路融合](HYBRID.md)，Kaggle 公开准确率 81.70%，较 336 版提高 2.60 个百分点。

## 当前状态

- 2026-12-15 [Compact LoRA 自适应融合版](ADAPTIVE.md) 提交 59909839（99b5cd3），COMPLETE，公开分数 0.80500。比原 LoRA 低 0.80 个百分点，比 Hybrid 低 1.20 个百分点。固定原图 99.69%，综合 99.22%，随机 WebP 96.31%，加噪 JPEG 97.38%。相对原 LoRA 平滑度、视觉、纹理、饱和度四折综合提升 0.117、0.281、0.070、0.148 个百分点，仅视觉综合区间严格高于零。平滑度另两个种子也有改善。裁剪锐化净少答对 1 张。种子 42 的 `outputs/fusion/compact_aug420_adaptive_detail_1_candidate.csv` 两次重算一致，相对原 LoRA 改变 50 条。划分、训练、验证和复现命令见实验记录。

- 2026-12-15 [Compact LoRA WebP 专项版](CODEC.md) 完成两组直接重训对照、条件融合及三种子复测。固定和随机 WebP 分别净多答对 21、44 张，固定综合 99.05% 持平，平滑度四折三个种子均小幅下降，区间含零。数据版本、命令和局限见实验记录。种子 42 的 `outputs/fusion/compact_aug420_codec_router_1_candidate.csv` 两次独立推理一致，与原 LoRA 相差 16 条，未提交。

- 2026-12-15 [Compact 420 共享编码 LoRA](FINETUNE.md)完成训练、冻结对照和两次独立推理。清单版本、命令、分组及配对区间见实验记录。种子 42 的平滑度、视觉、纹理四折综合相对 Compact 分别提升 0.23、0.06、0.16 个百分点，视觉区间包含零。相对 Hybrid 提升 0.55、0.47、0.43 个百分点。平滑度分组用种子 17、91 复测均有改善。固定验证综合回退 0.09 个百分点，随机 WebP 少答对 5 张。重算核对 `outputs/fusion/compact_aug420_shared_lora_1_candidate.csv`，真实 505、AI 495。提交 59907661（d39d4ca），COMPLETE，公开分数 0.81300，比原 Compact 高 0.50 个百分点，比 Hybrid 低 0.40 个百分点。

- 2026-12-15 [Compact 平滑图专项实验](COMPACT_TUNE.md)保留 Base 420 单头，训练第三个版本改用裁剪、保边滤波和可选缩放压缩。三个种子同种子对照下，最平滑组原图净多答对 11 至 12 张，压缩图多答对 16 至 23 张。种子 42 固定综合 98.94%，WebP 94.06%，弱于旧版，暂不替换。outputs/fusion/compact_aug420_replace_42_1_candidate.csv 两次重算一致，真实 504、AI 496，与已提交 Compact 相差 50 条。未提交。

- 2026-12-15 [Compact 420 增强单头](COMPACT.md) 提交 59905808（3ff4e60），COMPLETE，公开分数 0.80800，较 Hybrid 低 0.90 个百分点。冻结 Base 420 并拼接残差，一个 MLP，种子 42。固定原图 1592/1600，综合 99.14%，三套分组综合比 Hybrid 高 0.27 至 0.41 个百分点，但最平滑组原图和压缩图分别少答对 1、10 张。保留 plain 三头备选。outputs/fusion/compact_aug420_joint_1_candidate.csv 已重算核对，真实 486、AI 514，与 Hybrid 有 75 条差异。

- 2026-12-15 已重算并核对 Hybrid 预测，提交 59904644（ae1644f），COMPLETE，公开分数 0.81700。与 336 版相比，92 条预测变化，净多答对 26 张。固定验证集仍高出线上 17.55 个百分点。

- 目标是按整图判断真实照片（0）和 AI 生成图（1），以 Accuracy 评测。训练集两类各 4,000 张，测试集 1,000 张。提交格式见[比赛要求](../比赛要求.md)。
- 已有[五折评估入口](../texture_probe.py)、[四种分类模型](../ai_detection/models/detector.py)、[训练入口](../train.py)和[预测脚本](../predict.py)。
- RGB 第 13 轮最佳权重已生成 submissions/submission.csv，模板顺序和 1,000 行校验通过，预测真实 736、AI 264。Kaggle CLI 位于项目 .venv。2026-12-14 已提交一次，编号 59865783，状态 COMPLETE，公开分数 0.49600，比本地验证低 29.65 个百分点。后续优先复核推理一致性和数据分布，未经授权不要再次提交。
- 本机已用 Conda 环境 `ml`（Python 3.12）验证，原始数据在 `data/ai_detection/`，可直接读取 ZIP。其他环境按 [README](../README.md) 准备。
- 最近 51 项单元测试通过，纹理小样本流程检查通过。使用清单版本全量训练集，128 位 dHash 距离 ≤ 4 得到 8,000 组，未检出近重复。种子 42，训练 6,400、验证 1,600，各自类别均衡。
- 2026-12-15 新增 DINOv2-Base 336 与局部残差。Hybrid 固定原图 1588/1600，WebP 94.56%。对原加权版的三种四折综合提升 1.28 至 1.43 个百分点，最平滑组原图和缩放压缩分别净多答对 7、36 张。outputs/fusion/hybrid_candidate.csv 已重算核对，真实 489、AI 511，与线上 336 版相差 92 条。权重版本、训练配置、复现命令与局限见 HYBRID.md。
- 2026-12-15 复测裁剪、跨尺度差、分类头分训、额外增强、核岭回归和自适应融合。routed 相比原加权版固定原图同为 1579/1600，视觉分组缩放压缩净多答对 40/6400，WebP 净多答对 10/1600。平滑度分组综合持平，最平滑组原图和压缩图分别少答对 7、6 张。outputs/fusion/routed_candidate.csv 已重算核并重载分类头核对，与原加权版有 19 条差异。配置、区间和命令见 ROUTED.md。
- 本地候选 outputs/fusion/weighted_336_504_candidate.csv 已重载验证，预测真实 483、AI 517，与已提交 336 版有 36 条差异。固定原图 1579/1600，视觉分组复测原图和缩放压缩分别净多答对 31、33 张。尚未提交。详见 MULTISCALE.md。
- 线上基线 DINOv2 336 与纹理等权融合。固定原图 1566/1600，四组留出原图相对 224 净多答对 61/6400。outputs/fusion/dino336_candidate.csv 已重载复核，真实 493、AI 507。2026-12-14 提交 59868530（d84b06b），COMPLETE，0.79100，较 Augmented Ensemble 提高 14.60 个百分点。复现与局限见 FUSION.md。
- 新融合原图 1554/1600，二次压缩 93.83%。重新留出最平滑四分之一训练图后两版重新拟合，融合 95.44%，旧版 86.31%。详见 FUSION.md。outputs/fusion/dino_texture_candidate.csv 已重载核对，尚无线上成绩。
- 按 README 用 stress.py 生成训练与验证缓存，train_augmented.py 训练 158 维 Extra Trees 与梯度提升集成，种子 42。原图 92.75%，缩放压缩组合 75.58%，二次压缩 72.58%。outputs/augmented.joblib 已重载验证，outputs/augmented_candidate.csv 预测真实 543、AI 457，与 Robust 有 258 个差异。2026-12-14 已提交 Augmented Ensemble（44c8c69），编号 59867071，COMPLETE，公开分数 0.64500，比 Robust 提高 6.80 个百分点。
- RGB 重跑提交哈希一致。robust 在固定验证集答对 1,486/1,600，矩阵 [[737,63],[51,749]]。三种子平坦图压力测试均值 87.31%。模型 outputs/robust.joblib 重新加载后复现 outputs/robust_candidate.csv，预测真实 741、AI 259，与 RGB 有 315 个不同预测。2026-12-14 已提交 Robust（b721b7b），编号 59866485，COMPLETE，公开分数 0.57700，比 RGB 提高 8.10 个百分点。来源 AUC 0.952，域差异仍待解决。
- RTX 4060 8 GB 上用默认种子 42、224 输入、批量 32 测通 `python train.py --model dual --run outputs/check_dual --smoke --epochs 2 --stop-after 1` 和 `python train.py --run outputs/check_dual --resume --workers 0`。另跑 RGB 一轮小样本检查。两个模型均将 32 张验证图片全部判为真实，不能用于性能比较。
- RGB 基线使用 1c47537、清单版本数据、固定划分、种子 42、224 输入、批量 32。python train.py --model rgb --run outputs/rgb224 --device cuda 在第 19 轮早停。第 13 至 19 轮训练准确率 81.00% → 88.42%，验证准确率 79.25% → 78.69%，验证损失 0.459 → 0.565，提示过拟合。
- python evaluate.py outputs/rgb224/best.pt 在原验证集复现第 13 轮 1268/1600，矩阵 [[638,162],[170,630]]。真实与 AI 的精确率、召回率、F1 分别为 78.96/79.75/79.35% 和 79.55/78.75/79.15%。预测置信度低于 0.7 的 404 张中有 161 张错误。详情见 outputs/rgb224/best.eval.json。
- 为控制模型容量，新增 compact 中层纹理统计池化。python train.py --model compact --smoke --epochs 1 --workers 0 --device cuda --run outputs/check_compact 已跑通，32 张验证图均预测真实，仅验证流程。新旧权重均可加载。

## 实验 E0 · 手工纹理特征

2026-12-14 使用[清单固定版本](../data/manifest.json)的训练集，每类无放回抽取 800 张，种子 42，分层五折，每折验证 320 张。每折用训练数据标准化并拟合线性岭分类器。当前复现命令为 `python texture_probe.py --per-class 800 --seed 42`。

| 特征 | 五折合计正确数 | 本地准确率 |
| --- | ---: | ---: |
| 灰度均值与标准差 | 805 / 1600 | 50.31% |
| 原图 512 × 512 纹理 | 941 / 1600 | 58.81% |
| 双线性缩放至 224 × 224 后的纹理 | 1056 / 1600 | 66.00% |

以上来自模块拆分前的探索实验。拆分后仅做了小样本检查。纹理取水平差分、垂直差分和平滑残差的绝对值均值及标准差。缩小后的特征在该子集上更好，尚不能推断 CNN 的最佳分辨率或测试集表现。

## 下一步建议

1. 先核实课程对外部权重的许可。未获新的用户授权前仅做本地验证。不要重复上传已评测的文件。
2. 保留 Hybrid 为线上最佳，原 Compact LoRA 为精简基线。Adaptive 的四套本地分组增益均未转化为线上提升。后续优先复核分布差异和分支泛化能力，避免单凭同一批图片上的增强结果选择提交。
3. 课程依据可回查 Lecture 2 第 42–55 页（滤波与纹理）、Lecture 4 第 87–89 页（EfficientNet）和 Lecture 7 第 36–45 页（数据偏差）。

## 待确认

课程截止日期、外部数据和预训练权重许可尚未明确。使用预训练方案前核对最新课程通知与比赛规则。从头训练的基线可以独立推进。
