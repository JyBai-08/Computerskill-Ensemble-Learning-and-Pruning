# 补充实验与本机 ARC 复核

书面报告采用 [52 个模型的分歧选答实验](../../final/llm_disagreement/README.md)。本目录另保留早期八模型回放和报告中的 ARC 复核记录。

## 八模型回放

- **数据。** GPQA 130 题、MMLU-Pro 200 题、MATH-Hard 整数子集 182 题。每道题都存在八个模型的已归档输出。把终答规范成整数或选项，无法提取的答复算弃权。题目按规范化题文分组，五折交叉拟合使每题恰好做一次留出测试。另冻结 GPQA 的全部训练结果，再去测试 MMLU-Pro，评估任务变化的影响。 [GPQA](https://arxiv.org/abs/2311.12022) · [MMLU-Pro](https://arxiv.org/abs/2406.01574) · [固定版本公开原始回答](https://huggingface.co/datasets/josefchen/co-failure-67-models/tree/f2dd304420cfe48bf8e5c10dcb6735ec3dd5252c)
- **组队比较。** 在训练折内按单体准确率做 Top-K，按新增覆盖的全错样本做互补贪心，或按试加入后投票准确率做 Forward，预算固定为 3 或 5。对不同组队方法比较全题正确率，对同一组成员再比较最终选答规则。
- **选答比较。** 排名最高成员独立作答、最强有答成员优先、相对多数票、开发准确率加权、学习重排。重排器是 CPU 上拟合的逻辑回归，输入是候选答案的票数、领先票差、候选可用性、主模型是否支持、支持模型在开发集的正确率和相对输出长度。训练题自身不计入该题的可靠度特征。按特征组做消融，训练和选组都使用折内标签。
- **指标。** 既看全题准确率，也看固定成员后存在至少两个不同终答的分歧题。相对最强有答成员和多数票分别报告救回与误改。另报告候选中至少一个答对的比例，用作组内选答上限。配对区间按题重抽，条件为已拟合的折。`parser_audit.csv` 核对本地评分与发布者评分的一致情况。

### 八模型回放结果

| 固定 Top-5 的分歧题 | 最强有答成员 | 相对多数票 | 仅用共识特征的重排 | 完整重排 | 组内选答上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPQA 五折 | 38/64 | 42/64 | 43/64 | 41/64 | 56/64 |
| MMLU-Pro 五折 | 61/70 | 60/70 | 60/70 | 60/70 | 67/70 |
| GPQA 迁移到 MMLU-Pro | 58/132 | 96/132 | 96/132 | 117/132 | 122/132 |

同任务内，多数票在 GPQA 有小幅收益，学习重排与多数票的差异很小。MATH-Hard 一共只有 5 道 Top-5 分歧题，组内选答上限与多数票一致。迁移时排序方式更重要，但 132 道分歧题中只有 25 道能提取到全部五个终答。在这 25 道题上，完整重排相对多数票净收益为零。观察到的迁移收益集中在有成员缺答的题上，因此报告应分别讨论缺答时如何选可用候选，以及多个成员都作答时如何仲裁。

组队本身也影响结果。例如 MMLU-Pro 五折、五位成员、统一使用多数票时，Top-K、互补贪心、Forward 分别答对 182/200、184/200、185/200。GPQA 中三者分别为 102/130、102/130、99/130。组队比较采用固定预算和相同汇总规则。

## 本机演示 · 两个模型生成，分歧时由本机复核

用 llama.cpp 在 CPU 上分别运行 SmolLM2-360M 和 Qwen2.5-0.5B。两者独立读取同一问题，在 ARC 四选一题上用语法约束输出单个选项。用开发题确定优先模型。测试题出现两个不同的答案时，Qwen 只在这两个候选中复核。交换候选顺序再复核一次，用于测量顺序敏感性。`generation_trace.csv` 保存每次请求的输入 token、输出 token 和本机耗时。

先前尝试的自由格式 GSM8K 在 100 token 上限下很少产生两个可解析终答，因此正式本机演示使用可直接比较的四选一题。ARC 的前 40 道用于可行性试跑，正式本机演示另外使用 24 道开发题与 64 道测试题。小模型结果是部署流程的验证。

正式演示中有 19 道分歧题。开发集选出的 Qwen 单独答对其中 8 道，一次复核答对 5 道，双顺序复核一致才改判时答对 8 道。交换候选顺序改变了 6 道题的复核结论。64 道测试题上，固定优先、单次复核和双顺序复核分别答对 18、15、18 道。原机用 3 个 CPU 线程，对每道分歧题的顺序请求合计均值分别约为 0.88、1.28、1.68 秒，此处固定优先的耗时包含两个候选的生成。 [逐题本机结果](local_arc_final/summary.csv)

## 复现

八模型回放使用 `requirements.txt` 依赖和约 34 MB 的公开输入。按[原始文件下载命令](../llm_reasoning/README.md)取得 `items_snapshot.json` 和 `responses.jsonl.gz` 后，从项目根目录执行。

```powershell
python -m experiments.run_disagreement_final --output build/replay/eight_models
```

本机演示需要 llama.cpp 的 CPU 服务端和两个 GGUF 文件。把下载的文件放在以下相对路径，也可传入重新下载的绝对路径。 [llama.cpp b12927](https://github.com/ggml-org/llama.cpp/releases/tag/b12927) · [SmolLM2 权重](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF) · [Qwen Q2_K 权重](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/blob/41ba88d/Qwen2.5-0.5B-Instruct-Q2_K.gguf)

```powershell
$llmAssets = 'build/llm-local'
python -m experiments.run_local_disagreement_demo --server "$llmAssets/runtime/llama-server.exe" --smol "$llmAssets/smollm2-360m-instruct-q8_0.gguf" --qwen 'build/llm-local/Qwen2.5-0.5B-Instruct-Q2_K.gguf' --skip 40 --n-development 24 --n-test 64 --output 'build/replay/local_arc'
```

`predictions.csv` 保存逐题决策，`summary.csv` 保存各方法在全部题与分歧题上的统计，`rankers_vs_plurality.csv` 保存消融和解析敏感性对照。两个 `run.json` 分别记录回放的输入哈希、划分和训练统计，以及本机演示的模型哈希和计时范围。`disputed_accuracy.png` 展示八模型回放结果。
