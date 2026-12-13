# 多模型推理与按需追加调用

这是一组用于替换摘要融合的候选实验。数据使用 2026 年公开的模型原始回答、重复采样和成本记录。两项回放均在本机完成。成本来自数据发布时的记录。 [固定数据版本](https://huggingface.co/datasets/josefchen/co-failure-67-models/tree/f2dd304420cfe48bf8e5c10dcb6735ec3dd5252c) · [原始研究](https://arxiv.org/abs/2606.27288)

## 同样三次调用，重复采样还是混合模型

MATH-500 发布的重复采样面板含六个模型，每模型每题九份输出。限定参考答案是整数的 94 题，用其中 31 题选定单模型及不同提供方的三模型组合，在余下 63 题比较调用策略。每题轮换九个已发布样本索引，先在题内平均，再按题配对汇总。单次调用、同一模型三次、三个模型各一次的准确率分别为 97.00%、97.88%、97.71%。两种三次调用方案的配对差值区间包含零。三个模型平均成本为 0.00502 美元，同一个 Claude Opus 4.8 重复三次为 0.01329 美元，均为原始记录口径。 [结果](math500_integer/summary.csv)

## 什么时候需要第三次调用

AIME 用 17 条共同覆盖的 2024 年题目确定顺序，在 30 条 2025 年题目测试。固定组合为 Claude Sonnet 4.6、DeepSeek V4 Pro 和 Gemini 3.5 Flash。先运行前两个模型，两份可解析整数一致时直接返回，否则再调用第三位。前三票中已有两份相同时，第三票无法改变赢家。

首位模型答对 17/30，固定三模型与按需追加均为 19/30。按需追加的输出与固定三模型逐题相同，平均调用从 3 降到 2.63，归档的平均输出 token 少 11.2%。整数从题目指定的 `####` 或 `\boxed{}` 抽取，未提交可解析终答的模型弃权。多份输出触及约 4,096 token 的上限。结果反映原归档推理设置。 [结果](aime/summary.csv)

## 本地复现

```powershell
$rev = 'f2dd304420cfe48bf8e5c10dcb6735ec3dd5252c'
$base = "https://huggingface.co/datasets/josefchen/co-failure-67-models/resolve/$rev"
New-Item -ItemType Directory -Force build/llm-reasoning-source | Out-Null
foreach ($path in 'responses/responses.jsonl.gz', 'runs/items_snapshot.json', 'runs/fusion_eqq2_math_final.json') {
    Invoke-WebRequest "$base/$path" -OutFile (Join-Path 'build/llm-reasoning-source' (Split-Path -Leaf $path))
}
python -m experiments.run_reasoning_ensemble
```
