# 超导材料临界温度预测

基于 UCI 超导材料数据集，使用主成分分析（PCA）和 K-Means 聚类分析材料特征，并比较岭回归、随机森林与直方图梯度提升树的临界温度预测性能。

## 实验结果

PCA 将 81 维特征压缩至 17 维，累计解释方差为 95.53%。K-Means 的最优聚类数为 2，轮廓系数为 0.3583。

监督学习采用材料分组划分和三折分组交叉验证，训练集包含 17,171 条记录，独立测试集包含 4,092 条记录。随机森林取得最佳测试结果。

| 模型 | RMSE (K) | MAE (K) | R² |
| --- | ---: | ---: | ---: |
| 岭回归 | 18.4966 | 13.7834 | 0.7065 |
| 随机森林 | 9.9324 | 5.4641 | 0.9154 |
| 直方图梯度提升树 | 10.0741 | 5.7388 | 0.9129 |

## 运行环境

- Python 3.13.5
- NumPy、pandas、scikit-learn、Matplotlib、threadpoolctl
- 中文字体：Noto Sans CJK SC、微软雅黑或黑体

## 快速开始

克隆仓库并进入项目目录：

```bash
git clone https://github.com/R-CC177/Superconductivity-ML-Coursework.git
cd Superconductivity-ML-Coursework
python -m pip install -r requirements.txt
python run_all.py
```

程序自动下载并校验 UCI 原始数据，随后执行 PCA 与聚类、监督回归和论文绘图，随机种子固定为 2026。完整实验运行后，可直接重绘论文图：

```bash
python redraw_publication_figures.py
```

## 项目结构

```text
.
├── data/                         自动下载生成的原始数据
├── download_data.py              下载并校验原始数据
├── unsupervised.py               PCA 与 K-Means 实验
├── supervised.py                 回归模型训练与评价
├── redraw_publication_figures.py  中文论文图绘制
├── run_all.py                    一键运行入口
├── requirements.txt              Python 依赖版本
├── unsupervised_results/         非监督实验结果
├── supervised_results/           监督实验结果
└── publication_figures/          17 张独立论文图（附 SVG；运行生成 PNG、SVG）
```

## 实验方法

1. 对 81 项数值特征进行标准化，并使用累计解释方差 95% 确定 PCA 降维维度。
2. 搜索 K=2–10 的 K-Means 聚类结果，结合肘部曲线和轮廓系数确定最优簇数。
3. 依据相同材料名称及相同特征向量建立分组，按组划分训练集和测试集。
4. 在训练集内部进行三折分组交叉验证，选择岭回归、随机森林和直方图梯度提升树的最优参数。
5. 使用独立测试集评价 RMSE、MAE 和 R²，并结合残差、学习曲线分析各模型表现。

## 主要输出

仓库保留主要实验指标汇总表和 17 张独立 SVG 论文图；完整逐样本结果与 PNG、SVG 论文图可由一键运行脚本生成。

| 文件 | 内容 |
| --- | --- |
| `unsupervised_results/pca_variance.csv` | PCA 方差贡献及累计解释方差 |
| `unsupervised_results/k_scan.csv` | 不同簇数的轮廓系数与簇内平方和 |
| `unsupervised_results/clustering_comparison.csv` | 降维前后聚类评价 |
| `supervised_results/cv_best.csv` | 交叉验证最优参数 |
| `supervised_results/model_metrics.csv` | 三种模型训练集与测试集指标 |
| `supervised_results/test_predictions.csv` | 独立测试集预测结果 |
| `supervised_results/learning_curve_summary.csv` | 训练规模与误差变化 |
| `publication_figures/` | 论文图 1–8，共 17 张独立子图 |

论文图采用敦煌壁画暖色系配色，文字为黑色，标题、坐标轴及图例使用中文。绘图脚本自动选择中文字体。

## 数据来源

Kam Hamidieh. [Superconductivty Data](https://archive.ics.uci.edu/dataset/464/superconductivty+data), UCI Machine Learning Repository, 2018. DOI: [10.24432/C53P47](https://doi.org/10.24432/C53P47). 数据许可：CC BY 4.0。

原始数据含 21,263 条记录、81 项数值特征及材料临界温度。运行 `python download_data.py` 从 UCI 下载至 `data/train.csv` 和 `data/unique_m.csv`，并通过 SHA-256 校验数据版本。
