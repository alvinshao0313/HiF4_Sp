# Qwen 的 norm 融合与在线旋转六任务消融

在 Qwen3-30B-A3B 和 QUASAR Qwen3.5-4B 上，从同一发布版本的 NVFP4 权重出发，分别转为 HiF4 和 MXFP4。所有原 NVFP4 文本投影的权重和激活均按目标格式量化。分别报告 GSM8K、GPQA Diamond、LiveCodeBench v6、ARC-Challenge、OpenBookQA 和 BoolQ。

| 方案 | 残差 RMSNorm 的通道增益 | 旋转 |
| --- | --- | --- |
| 直接转换 | 保留 | 无旋转 |
| 仅融合 norm | 并入相邻权重，每个分支作相应补偿 | 无旋转 |
| 完整 BRQ | 并入相邻权重 | 在残差空间使用带随机符号的 Walsh–Hadamard 块，固定种子 17 |
| 标准 Walsh 在线旋转 | 保留 | 每个量化投影的权重离线右乘标准 Walsh–Hadamard 矩阵，输入激活在线右乘相同矩阵 |

两种旋转方案的分组宽度均为 HiF4 用 64、MXFP4 用 32。在线组使用归一化的标准 Sylvester 矩阵。仅融合时，逐 token 归一化照常执行。Qwen3.5 的实际增益是模型所存参数加 1，其融合后的中性参数为 0。共享输入 embedding 与输出头的模型在融合末层增益时单独导出输出头，并保留输入 embedding。

### 分数怎样解读

主消融逐项计算“仅融合 norm − 直接转换”（百分点）。两组都无旋转，负值表示该任务融合后下降。“完整 BRQ − 仅融合 norm”衡量在已融合时加入 BRQ 旋转的变化，“标准 Walsh 在线旋转 − 直接转换”衡量保留 norm 时加入在线旋转的变化。BRQ 与标准在线 Walsh 的直接差值还包括旋转位置和随机符号的差异。

前三项推理每个种子分别覆盖 1,319、198、175 题，使用种子 1234、1235、1236。后三项问答使用种子 1234，分别覆盖 1,172、500、3,270 题。ARC-C 与 OpenBookQA 取归一化准确率，BoolQ 取准确率。比较使用全部指定轮次的答对数，先计算百分点差，再保留两位小数。

直接转换复用外机正式结果，四种模型与目标格式组合的六项成绩均完整。外机逐题提示词与 token 指纹尚未同步到本机。QUASAR 的完整 BRQ 复用本机已验收的 24 个任务种子轮次。其余十个配置的 120 轮均已验收。四种方法合计 96 个任务得分。无旋转时仅融合 norm 后，24 项中有 17 项下降、7 项上升。[完整得分与差值](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/brq_vs_online_walsh_six_20261127/comparison.csv) · [模型、任务与直转来源](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/brq_vs_online_walsh_six_20261127/references.json) · [QUASAR 既有 BRQ 成绩](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/brq_vs_online_walsh_six_20261127/quasar_brq_reference.json) · [正式评测计划](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/brq_vs_online_walsh_six_20261127/eval/plan.json)

在仓库根目录的 `hif4` 环境中运行以下命令，可读取已验收的正式分数和逐项差值。未集齐指定种子的得分及依赖它的差值留空。

```bash
python -m fp4_convert.experiments.norm_fusion.compare
```

### 权重幅值与量化损失

对 Qwen3-30B-A3B 的 18,624 个原生 NVFP4 文本投影和 QUASAR 4B 的 200 个投影，分别从融合前后的量化误差平方和除以各投影的元素数，得到逐投影 MSE。每个模型在 HiF4 和 MXFP4 下独立按 MSE 差值的绝对值排序。两种格式在 Qwen3-30B-A3B 上均选中零基第 47 层专家 109 的 `gate_proj`，在 QUASAR 上均选中第 27 层自注意力的 `v_proj`。图 4 画入选矩阵融合前后的绝对权重，每个连续的 32×32 显示区域取最大值。图 5 将全部投影的误差平方和相加再除以权重总数，报告全模型 MSE。[入选投影与选择依据](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/brq_vs_online_walsh_six_20261127/weight_diagnostics/mse_extrema.json) · [全模型损失与计数](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/brq_vs_online_walsh_six_20261127/weight_diagnostics/summary.csv)

在仓库根目录的 `hif4` 环境中，第一条命令在一张已分配的 GPU 上生成逐投影统计并核对已有的仅融合权重。已有完整统计时，从第二条命令开始即可在 CPU 上复现选图及两张论文图。

```bash
python -m fp4_convert.experiments.norm_fusion.weight_diagnostics
python -m fp4_convert.experiments.norm_fusion.select_mse_extrema
python LaTeX/figures/draw_norm_fusion_weights.py
```

### WikiText-2 激活幅值与量化损失

用种子 42 打乱 `Salesforce/wikitext` 的 `wikitext-2-raw-v1` 验证集行号，取前 32 段在两款模型分词器下均为 128 至 256 个 token 的完整正文。每段独立前向，两款模型共用原文。Qwen3-30B-A3B 和 QUASAR Qwen3.5-4B 分别读入 6,092 和 6,057 个 token。每个解码层在注意力和前馈分支入口各记录一次残差 RMSNorm。对同一个源模型残差输入，分别使用该层的原始增益和单位增益，得到保留增益和仅融合增益时送入目标激活量化器的张量。下一层使用源 NVFP4 模型的输出。

分别对 HiF4（64 通道）和 MXFP4（32 通道）累加重建误差平方和，除以所记录的 token、通道和位置的元素总数，得到柱状图中的总体 MSE。多投影与多专家共用的输入只计一次。各格式独立按逐位置 MSE 差的绝对值选层；曲面统一展示预先固定的验证集第 197 行前 128 个 token，每个 4 token × 32 通道区域取最大绝对激活。两款模型分别定标，同款模型的所有曲面共用高度和色标。[样本与 token ID](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/brq_vs_online_walsh_six_20261127/activation_wikitext2/cohort.json) · [总体 MSE、入选位置与峰值](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/brq_vs_online_walsh_six_20261127/activation_wikitext2/figure_summary.json)

在仓库根目录用 `hif4` 运行。第二、三条命令各使用调用者已分配的单张 GPU。已有两个模型的统计时，最后一条命令即可在 CPU 上重绘。

```bash
python -m fp4_convert.experiments.norm_fusion.activation_cohort
python -m fp4_convert.experiments.norm_fusion.activation_diagnostics --model Q30
python -m fp4_convert.experiments.norm_fusion.activation_diagnostics --model Q4Q
python LaTeX/figures/draw_norm_fusion_activations.py
```
