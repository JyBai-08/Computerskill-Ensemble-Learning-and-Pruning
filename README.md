# 模型池集成学习的高效选择探索

给定同一批训练好的分类器，我们比较怎样选择投票成员以综合分类器的结果得到更好的输出，以及怎样在保持选组顺序的前提下减少评分耗时。

## 文件位置与分类

| 要找的内容 | 位置 |
| --- | --- |
| 数据集和 45 个冻结模型池 | `data/`，每个池的划分索引、预测和校验值在 `pools/` |
| 选组算法和 C++ 内核 | `pool_ensemble/` 存放 Python 实现，`native/` 存放 C++ 实现、编译入口和 MATLAB 对照脚本 |
| 训练、选组、计时和逐项核对 | `experiments/`，正式实验的种子和成员预算见 `cases.py` |
| 实验记录 | `results/budget/`、`results/stopping/` 和 `results/timing/`。前两项的 `cases/` 保存逐种子的成员记录 |
| 测试和构建 | `tests/` 存放回归测试，`tools/` 存放制表和打包脚本 |

## 安装与快速复现

从项目根目录运行。原实验使用 Windows 11、Intel i5-11300H（4 核 8 线程）、约 16 GiB 内存和 Python 3.13.9。依赖版本见 `requirements.txt`，包括 NumPy 2.4.2 和 scikit-learn 1.7.2。

```powershell
python -m pip install -r requirements.txt
python reproduce.py
```

`python reproduce.py` 从保存的逐种子记录重新核对指标，把结果图写到 `results/figures/`，数值表写到 `results/tables/`。

例如：在一个 Breast Cancer 模型池上比较八种方法，输出成员编号、验证错误数和测试准确率。

```powershell
python -m experiments.run_budget --datasets breast_cancer --seeds 2026 --numpy-only --output build/example
```

## 训练与选组

正式实验使用 Breast Cancer、Dry Bean 和 Pen Digits三个数据集，每套数据取种子 2026 至 2040。前两套按类别分层划分训练、验证和测试集，比例约为 60/20/20。Pen Digits 保留官方测试集，在官方训练集内分出四分之一作验证。每池含决策树、极随机树、逻辑回归、K 近邻各 25 个，按模型自助抽样并抽取超参数。投票等权，平票取数值较大的类别。

固定预算为 1、10、25、40。主表按每个种子、每种方法的验证错误数选预算，同分取较小值，再报告测试准确率。Random 先在每个种子内平均 20 条随机路径，再跨 15 个种子平均。Full 始终保留 100 个成员。每条逐种子记录给出对应预测文件在 `data/pools/` 下的路径。每个池都附有训练记录，早期十个池分别记录训练和预测耗时，其余池记录两步的合计耗时。

### 从原始特征重新训练、选组并核对

Windows 使用 Visual Studio C++ x64 Build Tools。Linux 构建脚本使用支持 OpenMP 的 g++。以下重跑命令把新记录写到 `build/replay/`。

```powershell
python native/build.py comp
python native/build.py selectors
python native/build.py mi
python -m pytest -q -p no:cacheprovider

python -m experiments.prepare_pools --all-pools --pools heterogeneous --seeds 2026 2027 2028 2029 2030 2031 2032 2033 2034 2035 2036 2037 2038 2039 2040 --output build/replay/pools
python -m experiments.run_budget --predictions build/replay/pools --output build/replay/quality
python -m experiments.run_stopping --predictions build/replay/pools --output build/replay/stopping
python -m experiments.verify_replay --pools build/replay/pools --quality build/replay/quality --stopping build/replay/stopping
```

核对程序逐项检查索引、标签和预测的类型与值，检查成员、顺序、指标和计时的轮次安排。

### 参考实现


mRMR 使用 Peng Lab 发布的 `mrmr_c_src.zip`，放到 `build/mrmr_author/` 后运行下列第一条命令，需要 GNU C++。脚本编译原件及只增加计时代码的版本，并核对两者选组。作者 DREP 是 MATLAB 二分类程序，原包的短名单编号和平票规则与正式实验有差异。用 LAMDA 的 `DREP.zip` 准备输入，按以下命令运行作者程序、检查逐轮序列。已有作者记录保存在 `results/timing/author/` 和 `results/budget/drep_binary_audit.csv`。[Peng Lab](https://home.penglab.com/proj/mRMR/) · [LAMDA DREP](https://www.lamda.nju.edu.cn/code_DREP.ashx)

```powershell
python -m experiments.benchmark_authors --method mrmr
python -m experiments.audit_rules --drep-zip "DREP.zip"
matlab -singleCompThread -batch "addpath(fullfile(pwd,'native')); bench_author_drep(fullfile(pwd,'build','drep_author'));"
python -m experiments.audit_rules --collect --output build/replay/quality
python -m experiments.benchmark_authors --method drep --matlab-results build/drep_author/results.mat
```

## 数据、代码来源

- Breast Cancer 使用 scikit-learn 内置的 Wisconsin Diagnostic Breast Cancer 数据。原始说明与软件许可见 `data/sources/`。
- Dry Bean 使用 Koklu 与 Ozkan 的 UCI 表格，将 ARFF 转为 NPZ。Pen Digits 使用 Alpaydin 与 Alimoglu 的 UCI 训练、测试文件，合并存储并记录官方分界。两套数据按 CC BY 4.0 分发，处理记录和校验值位于 `data/*/provenance.json`。缺少本地缓存时可运行 `python -m experiments.fetch_dry_bean` 和 `python -m experiments.prepare_pools` 获取官方数据。[Dry Bean](https://doi.org/10.24432/C50S4B) · [Pen Digits](https://doi.org/10.24432/C5MG6K) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 基分类器、预处理与划分复用 scikit-learn。项目实现硬投票选组、多分类 DREP、Macro-COMP、NumPy 与 C++ 评分及配对比较。

