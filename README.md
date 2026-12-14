# 复旦计算机视觉课程项目 · AI 生成图像检测

对 512 × 512 的图片进行二分类，真实为 0，AI 生成为 1。比赛按准确率排名。数据来源、规则和提交格式见[比赛要求](比赛要求.md)。

接续开发时先读 [Agent 协作约定](AGENTS.md)和[项目工作记忆](docs/WORKING_MEMORY.md)，了解已完成的实验和下一步建议。

## 快速开始

在项目根目录运行以下命令。已在 Python 3.12 下验证。当前依赖覆盖纹理基线与测试。

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试使用合成数据。运行基线前，按[数据清单](data/manifest.json)将 `train.zip` 和 `train_labels.csv` 放入 `data/ai_detection/`，无需解压。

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
| `ai_detection/models/` | 预留分类模型实现 |
| `texture_probe.py` | 纹理基线入口 |
| `tests/` | 单元测试 |
| `data/manifest.json` | 数据版本、大小和校验值 |
| `data/ai_detection/` | 本地比赛数据 |
| `outputs/`、`checkpoints/`、`submissions/` | 本地实验结果、模型权重、提交文件 |

原始数据和实验产物由 Git 忽略。新克隆的仓库需自行准备本地数据，输出目录可在写入时创建。团队协作请遵守比赛的数据与代码共享规则。
