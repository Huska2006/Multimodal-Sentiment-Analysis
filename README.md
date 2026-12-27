# 实验五：多模态情感分析

## 1. 任务说明
给定配对的社交媒体文本与图像，预测 `positive`、`neutral`、`negative` 三类情感。训练集来自 `train.txt`，测试集来自 `test_without_label.txt`。数据目录中以 GUID 命名的 `.txt` 与 `.jpg` 文件一一对应。

## 2. 方法概述
本项目实现可复现的传统机器学习多模态基线，分类器使用带类别权重的 SGDClassifier（logistic loss），避免依赖必须联网下载的大型预训练模型：
- **文本分支**：清理 URL、用户提及和异常字符；使用词级 TF-IDF（1-2 gram）与字符级 TF-IDF（3-5 gram）组成文本表示。
- **图像分支**：将图像缩放到统一尺寸，提取 HOG 梯度方向特征，并拼接 HSV/RGB 颜色直方图。
- **早期融合（Early Fusion）**：将文本稀疏向量与经样本级 L2 归一化的图像特征拼接，图像特征权重设为 0.25。
- **后期融合（Late Fusion）**：分别训练文本和图像分类器，对两路类别概率加权平均；在验证集搜索图像权重，确定最终融合权重。
- **消融实验**：在完全相同的训练/验证划分下分别训练 text-only、image-only，并与早期融合、后期融合比较。

## 3. 环境配置
建议 Python 3.10–3.12。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 4. 数据准备
解压课程提供的数据集，使目录结构如下（原始数据不应上传到 GitHub 或提交压缩包）：

```text
project/
├── data/
│   ├── 1.jpg
│   ├── 1.txt
│   └── ...
├── train.txt
├── test_without_label.txt
├── src/train.py
├── requirements.txt
└── README.md
```

`train.txt` 和 `test_without_label.txt` 的表头均为 `guid,tag`。

## 5. 运行流程
在项目根目录执行：

```bash
python src/train.py --data-dir data --train-file train.txt --test-file test_without_label.txt --output-dir results --model-dir models --seed 42
```

程序将自动：
1. 读取带标签训练集，并按 8:2、分层、随机种子 42 划分训练集和验证集；
2. 在训练子集拟合文本向量器与图像标准化器，避免验证集信息泄露；
3. 在同一验证集上运行文本单模态、图像单模态、早期融合和后期融合实验；
4. 后期融合在验证集上搜索图像模态权重；
5. 输出 Accuracy、Macro-F1、Weighted-F1、分类报告和混淆矩阵；
6. 使用全部带标签训练样本重新拟合模型，对测试集预测并生成 `results/test_predictions.csv`。

## 6. 输出文件
- `results/validation_metrics.json`：四种实验方案的完整验证指标、分类报告、混淆矩阵；
- `results/validation_summary.csv`：验证集指标汇总；
- `results/fusion_alpha.json`：后期融合的文本/图像权重；
- `results/test_predictions.csv`：测试集预测，列为 `guid,tag`；
- `models/`：验证模型、全量训练模型及文本/图像预处理器；
- `results/*features_cache.npz`：特征缓存，重复运行可减少特征提取时间。

## 7. 复现说明
默认随机种子为 42。所有验证模型使用相同的分层训练/验证索引；文本向量器和图像标准化器仅在训练子集拟合。最终测试预测阶段才使用全部带标签数据重新训练。若更改随机种子、数据或超参数，需在报告中同步记录。

## 8. 参考资料
1. Salton, G., Wong, A., Yang, C. S. A Vector Space Model for Automatic Indexing. *Communications of the ACM*, 1975.
2. Dalal, N., Triggs, B. Histograms of Oriented Gradients for Human Detection. *CVPR*, 2005.
3. scikit-learn Developers. SGDClassifier API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html
4. scikit-learn documentation: https://scikit-learn.org/stable/
5. OpenCV documentation: https://docs.opencv.org/

## 9. GitHub

项目仓库：[https://github.com/Huska2006/Multimodal-Sentiment-Analysis](https://github.com/Huska2006/Multimodal-Sentiment-Analysis)

代码提交前请确认 GitHub 仓库中已包含本项目源码、README.md、requirements.txt 与必要的运行脚本。原始数据集不应上传到公开仓库。
