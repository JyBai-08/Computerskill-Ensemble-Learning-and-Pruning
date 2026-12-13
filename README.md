# 模型池集成学习的高效选组计算

给定一批训练好的分类器，如果只能选出其中一部分投票，应该选哪些？该项目比较了九种选组方法，并尝试在不改变入选成员及顺序的前提下，减少反复计票和计算模型间相关性的开销。同时我们将集成学习推广到大语言模型集成，对于已经给出不同答案的大语言模型，我们还比较了听取最强成员、采用多数票和利用共同错答记录等选答方式。

[GitHub 仓库](https://github.com/JyBai-08/Computerskill-Ensemble-Learning-and-Pruning)

## 快速运行

以下 PowerShell 命令均从项目根目录执行。原实验使用 Windows 11、Intel Core i5-11300H（4 核 8 线程）、16 GiB 内存和 Python 3.13.9。依赖版本见 [requirements.txt](requirements.txt)，其中 NumPy 为 2.4.2，scikit-learn 为 1.7.2。

~~~powershell
python -m pip install -r requirements.txt
python -m experiments.run_budget --datasets breast_cancer --seeds 2026 --numpy-only --output build/example
python -m tools.final_report_assets
~~~

第一项实验读取随包提供的 Breast Cancer 异质池预测，无需训练或编译。打开 `build/example/accuracy.csv` 可查看九种方法的成员编号、验证错误数和测试指标。每行对应一种方法、一次重复和一个人数设置，`selected` 标明按验证集选择的结果。

图表命令读取 `results/` 中的正式记录，输出到 `build/final-report-assets/`。图 1 为 `figures/final_balanced_curves.pdf`，图 2 为 `report_conflict.tex`（LaTeX 的 TikZ 图），其余表格为可插入文档的 TeX 文件。重跑实验产生的 `build/replay/` 记录与正式记录分开保存。

## 代码和实验记录

| 内容 | 实现 | 对应记录 |
| --- | --- | --- |
| 分类器训练与数据划分 | [prepare_pools.py](experiments/prepare_pools.py) | [数据与 90 组预测](data/pools/) |
| 九种选组方法与两种模型池 | [算法](pool_ensemble/)、[run_budget.py](experiments/run_budget.py) | [分类结果](results/final/classification/) |
| 提前停止与配对树池 | [run_stopping.py](experiments/run_stopping.py)、[run_tree_pools.py](experiments/run_tree_pools.py) | [提前停止](results/stopping/)、[树池对照](results/extensions/tree_pools/) |
| 硬投票和软投票 | [run_voting_comparison.py](experiments/run_voting_comparison.py) | [五个数据集的配对结果](results/final/voting/README.md) |
| 选组耗时与线程数 | [C++ 实现](native/)、[benchmark_selectors.py](experiments/benchmark_selectors.py) | [计时及逐轮核验](results/timing/) |
| 大模型分歧选答 | [run_disagreement_compute.py](experiments/run_disagreement_compute.py) | [逐题结果与批量计时](results/final/llm_disagreement/README.md) |
| 主要图表与测试 | [final_report_assets.py](tools/final_report_assets.py)、[tests/](tests/) | [正式实验记录](results/final/) |

## 编译和测试

Windows 使用 Visual Studio C++ x64 Build Tools，原实验为 MSVC 19.51，Linux 使用支持 OpenMP 的 g++。完整测试和原生计时前先编译三个模块。

~~~powershell
python native/build.py comp
python native/build.py selectors
python native/build.py mi
python -m pytest -q -p no:cacheprovider
~~~

测试覆盖平票、单类与多分类、提前停止、投票和选答等情况。比较不同实现时，入选顺序、错误数、覆盖数和选答结果应逐项一致，互信息允许的绝对误差为 `1e-12` nat。耗时随机器和负载变化。原机复现主要实验约需 25–30 分钟，不含下载、编译和额外的本机模型推理。

## 分类实验

### 两种模型池与九种选组方法

Breast Cancer 和 Dry Bean 按类别分层，训练、验证、测试集约占 60%、20%、20%。Pen Digits 保留官方测试集，从官方训练集取四分之一作验证。每个数据集使用 2026–2040 共 15 个种子。两种池共用样本划分，每池 100 个模型。

- 异质池包含 CART、ExtraTree、逻辑回归和 K 近邻各 25 个。同质池由 100 棵深度上限为 6 的 CART 树组成。
- 比较 Full、Random、Top-K、Forward、DREP、COMP、mRMR、Macro-COMP 和 Greedy Brier。Full 始终用 100 个模型，其余方法分别取前 1、10、25、40 个。另选验证错误数最少的一档，并列时优先取人数较少的一档。
- 报告测试准确率、平衡准确率与多分类 Brier 损失。Random 在每个种子内先平均 20 条随机路径，再跨种子汇总。

~~~powershell
python -m experiments.run_budget --pools heterogeneous bagging --numpy-only --output build/replay/classification
python -m experiments.summarize_final --input build/replay/classification
python -m experiments.run_stopping --output build/replay/stopping
python -m experiments.run_tree_pools --output build/replay/tree_pools
~~~

第二条命令核对 45 对数据划分，逐个重算 90 条 Greedy Brier 选组路径，并汇总结果。提前停止比较前三个数据集的 45 个异质池。配对树池只用 Dry Bean 和 Pen Digits 的 2031–2040 十个种子，固定自助样本和树的随机种子，将一半 CART 换成 ExtraTree。

如需从特征重新训练两种池，可执行下列命令。最后一条核对异质池的划分、标签和预测。

~~~powershell
python -m experiments.prepare_pools --all-pools --pools heterogeneous bagging --seeds 2026 2027 2028 2029 2030 2031 2032 2033 2034 2035 2036 2037 2038 2039 2040 --output build/replay/pools
python -m experiments.run_budget --predictions build/replay/pools --pools heterogeneous bagging --numpy-only --output build/replay/retrained
python -m experiments.verify_replay --pools build/replay/pools
~~~

### 五个数据集的投票比较

除前三个数据集外，还使用 Spambase 和 Wine Quality Red。新增数据若特征相同且标签冲突，删除该组记录，否则相同特征只保留一次。首次运行要重新训练以取得预测概率。四个进程各用一个计算线程。

~~~powershell
New-Item -ItemType Directory -Force build/voting-inputs | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/94/spambase.zip' -OutFile build/voting-inputs/spambase.zip
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/186/wine+quality.zip' -OutFile build/voting-inputs/wine+quality.zip
python -m experiments.run_voting_comparison --jobs 4 --output build/replay/voting
~~~

硬投票按类别计票，软投票对齐各模型的类别后平均概率，两者使用相同成员和人数。150 个池共得到 32,700 条评分。按种子平均后，330 组比较中软投票准确率提高 224 组、降低 87 组、持平 19 组。

### 选组计时

~~~powershell
python -m experiments.benchmark_selectors
python -m experiments.benchmark_selectors --methods comp macro
python -m experiments.benchmark_selectors --drep-path
~~~

依次比较 mRMR、DREP 和 Forward 的直接实现、改进 NumPy 与 C++ 实现，比较 COMP 和 Macro-COMP 的计数方式，再测 DREP 的 OpenMP 并行。输出在 `build/replay/timing/`。从已载入的验证预测开始计时，到返回成员列表结束。预热后随机交错测量五次，逐种子取中位数，再汇总配对耗时比。编译、读盘、训练、核验和绘图不计入选组时间。

## 大模型已有答案发生分歧时如何选择

从[公开回答归档](https://huggingface.co/datasets/josefchen/co-failure-67-models)下载与实验记录对应的两个文件（约 34 MB）。此步骤使用已生成的回答，无需模型权重或 API 密钥。

~~~powershell
$rev = (Get-Content -Raw results/final/llm_disagreement/run.json | ConvertFrom-Json).source_revision
$base = "https://huggingface.co/datasets/josefchen/co-failure-67-models/resolve/$rev"
New-Item -ItemType Directory -Force build/llm-reasoning-source | Out-Null
Invoke-WebRequest "$base/runs/items_snapshot.json" -OutFile build/llm-reasoning-source/items_snapshot.json
Invoke-WebRequest "$base/responses/responses.jsonl.gz" -OutFile build/llm-reasoning-source/responses.jsonl.gz
python -m experiments.run_disagreement_compute --output build/replay/llm_disagreement
~~~

52 个候选模型覆盖 GPQA 130 题、MMLU-Pro 200 题及 MATH-Hard 整数子集 182 题。按题文分组做五折交叉拟合，种子为 20261206。另做 GPQA 与 MMLU-Pro 双向迁移。主表按开发集共同作答率选五位成员，只比较五人均有有效答案且存在分歧的题目。

图 2 进一步只看最强成员与多数票给出不同答案的题。GPQA 的 23 题中两者分别答对 9 和 8 题，MMLU-Pro 的 36 题中分别答对 27 和 6 题。Python 与 NumPy 在同一批编码答案上核对赢家，预热后交错测量 9 次。计时只包含投票和选答。

[本机 ARC 复核](results/supplement/llm_disagreement_final/README.md)使用 llama.cpp、SmolLM2 和 Qwen，需另下载服务端和权重。

## 数据来源、参考资料与项目实现

- Breast Cancer 来自 scikit-learn，见[数据说明及许可](data/sources/)。[Dry Bean](https://doi.org/10.24432/C50S4B) 和 [Pen Digits](https://doi.org/10.24432/C5MG6K) 从 UCI 数据转换为 NPZ，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 分发。[Spambase](https://archive.ics.uci.edu/dataset/94/spambase) 和 [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) 通过上面的命令从 UCI 获取。
- 训练、预处理、数据划分和逻辑回归复用 scikit-learn。选组与投票参考 [Ensemble Selection](https://doi.org/10.1145/1015330.1015432)、[DREP](https://www.lamda.nju.edu.cn/publication/ecml12.pdf)、[COMP](https://doi.org/10.1007/978-3-540-74690-4_33) 和 [mRMR](https://home.penglab.com/proj/mRMR/)。项目实现多分类选组、Macro-COMP、Greedy Brier、增量计数、位集评分、C++ 与 OpenMP 加速及配对核验。
- 大模型部分参考 [Self-Consistency](https://arxiv.org/abs/2203.11171) 和[共同失败研究](https://arxiv.org/abs/2606.27288)。本项目实现答案解析、成员选择、共同错答修正、重排和批量选答。
- [作者实现对照](results/timing/author/)单独保留。mRMR 使用 Peng Lab 的 GNU C++ 版本，DREP 使用 [LAMDA 的 MATLAB 包](https://www.lamda.nju.edu.cn/code_DREP.ashx)。正式实验将短名单位置映射回原模型编号，按实际硬投票类别计错。JMI 对照参考 [FEAST](https://academic.adampocock.com/FEAST.html)。

### 可选对照与汇报实验

正式实验不依赖 MATLAB。若要核对原作者的实现，将 Peng Lab 的 `mrmr_c_src.zip` 放到 `build/mrmr_author/`，将 LAMDA 的 `DREP.zip` 放在根目录。先完成上面的双池实验，再用 g++ 和 MATLAB R2024a 运行相应对照。

~~~powershell
python -m experiments.benchmark_authors --method mrmr
python -m experiments.audit_rules --drep-zip DREP.zip
matlab -singleCompThread -batch "addpath(fullfile(pwd,'native')); bench_author_drep(fullfile(pwd,'build','drep_author'));"
python -m experiments.audit_rules --collect --output build/replay/classification
python -m experiments.benchmark_authors --method drep --matlab-results build/drep_author/results.mat
~~~


## AI 工具使用说明

项目使用 OpenAI Codex 辅助润色报告、排查编译问题、制作图表。代码实现与核心计算经过人工核对。报告经过人工核验内容、图表与代码结果一致。
