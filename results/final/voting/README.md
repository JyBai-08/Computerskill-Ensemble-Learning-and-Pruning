# 完整分类投票对照

本文对照等权硬投票和等权软投票。硬投票把每个成员的类别预测计一票，软投票对齐每个模型的 `predict_proba` 类别后取等权平均，再选取概率最高的类别。两种规则同分时沿用类别编号较大优先。Brier 使用完整的硬投票票份或软投票平均概率。分类器的概率未经额外校准。

DREP 论文以二类硬标签投票定义集成，之后研究输出空间里的成对多样性。Caruana 等的 Ensemble Selection 以模型预测的平均值构造集成，是软投票方向的参考。验证准确率加权、召回率组合和朴素贝叶斯组合也是已有做法。Stacking 则在留出预测上训练二级模型。 [DREP](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/ecml12.pdf) · [Ensemble Selection](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf) · [加权投票](https://lucykuncheva.co.uk/papers/lkjrKAIS14.pdf) · [Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1)

| 维度 | 完整实验 |
| --- | --- |
| 数据集 | Breast Cancer、Dry Bean、Pen Digits、Spambase、Wine Quality Red |
| 池 | 同质 CART bootstrap 池、异质模型池，每池 100 个成员 |
| 种子 | 每个数据集、每个池都是 2026–2040 |
| 方法 | Full、Random、Top-K、Forward、DREP、COMP、mRMR、Macro-COMP、Greedy Brier |
| 预算 | 1、10、25、40。Full 为 100。Random 每个种子 20 次 |
| 汇总指标 | Accuracy、Balanced Accuracy、multiclass Brier |

每个种子和池保留同一批模型的硬标签与预测概率。每个选组方法的成员路径和验证集所选预算在两种投票间共享，便于把差异归因于聚合规则。Full 作为全池基准。分类器训练和选组见项目主 README。新数据用分层划分，两种池共享划分。Spambase 和 Wine Quality Red 移除同特征且标签冲突的样本，其他重复样本仅保留一次。 [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) · [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)

程序逐行核对硬投票的三项指标与原评分器，正式三个原有数据集的所有硬预测与冻结预测相同。完整网格 150 个池实例、32,700 条原始评分。先在种子内平均 Random 的重复，再跨 15 个种子计算均值和标准差。`fixed_summary.csv` 有 660 个单元格，`paired_minus_hard.csv` 是每个设置逐种子软投票减硬投票的 4,950 组配对差值。`validation_selected_summary.csv` 汇总共同选定预算。

330 个数据集 × 池 × 方法 × 预算的设置中，按种子平均后，软投票准确率高于硬投票 224 个，低于 87 个，相同 19 个。这个计数描述实验网格，各设置共享部分样本和模型。以 25 成员预算为例，跨八个可裁剪/抽样方法平均，Pen Digits 同质池和异质池的准确率分别提高约 0.31、0.23 个百分点。Wine Quality Red 两个池的 Brier 分别降低约 0.027 和 0.032。Breast Cancer 异质池和 Spambase 同质池的平均准确率分别降低约 0.11、0.03 个百分点。

## 复现

从项目根目录执行。前三个数据集的预测和选组记录已随项目提供。另下载两份 UCI 数据，使用四个进程，每进程一个计算线程。首次运行会在本地重新训练模型以获取预测概率。


```powershell
New-Item -ItemType Directory -Force build/voting-inputs | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/94/spambase.zip' -OutFile 'build/voting-inputs/spambase.zip'
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/186/wine+quality.zip' -OutFile 'build/voting-inputs/wine+quality.zip'
python -m experiments.run_voting_comparison --jobs 4 --output build/replay/voting
```
