# 四种格式转换基线

<a id="mx-scale"></a>

**MXFP4 实验用的共享尺度（2026-12-21 起）**

| 新实验 | G32 的 E8M0 共享尺度 |
| --- | --- |
| UnPair，包括与 RTN、GPTQ、AWQ、GPTAQ 或 MR-GPTQ 的组合 | AMD Quark 的 [`scale_calculation_mode="even"`](https://quark.docs.amd.com/release-0.11/_modules/quark/torch/quantization/config/config.html#OCP_MXFP4Spec) |
| 直转、配对和其他不含 UnPair 的方法 | 项目原有 [`floor`](../qwen3_mxfp4/format.py) |

按实际是否使用 UnPair 选规则，矩阵名称和 GPTQ 统计方式不决定尺度。目标激活从求解补偿、累积二阶统计、逐层传播到推理均用同一规则。目标权重定标、量化及导出也要一致。MR-GPTQ 保留自身的 MSE 搜索和全局倍率，单独核对转为 E8M0 的步骤。源 NVFP4、HiF4 和逐元素 E2M1 舍入保持原样。

对正常范围内的非零块，令最大绝对值为 `m × 2^e`，其中 `1 ≤ m < 2`。项目 `floor` 的尺度指数为 `e − 2`。[Quark 的 EVEN 实现](https://github.com/amd/Quark/blob/df76ad948a5783cc193ba9875f7bfc5b03213883/quark/torch/kernel/mx/triton.py#L47-L85) 在 `m ≥ 1.75` 时再加 1。两者都限制在 E8M0 的指数范围。最大绝对值为 7 时，两种规则的尺度分别为 1 和 2。检查阈值本身、两侧相邻值、零块及极小值，避免将 `round(log2(amax))` 当成 `even`。

**运行与复用。** 以一组模型开始转换为界。已开始的组连同其后续评测保持原配置。旧版命令及导出中的 `scale_rule`、`activation_scale_rule`、`weight_grid` 按当时实现解释。下文旧入口仍使用原有定标，不能据方法名把它们记作 `even`。新组先核实校准和推理实际执行的量化器，在配方中分别记录权重和激活规则。不同规则的结果分列，不能合并成同一配置的多任务均分或单因素消融。

此入口读取发布的 NVFP4 权重，分别执行 BRQ 随机块旋转、GPTQ、AWQ 或 SmoothQuant，然后按 HiF4（每 64 个值一组）或 MXFP4（每 32 个值一组）模拟权重和激活。转换覆盖文本推理使用的全部 NVFP4 投影。本阶段先运行 Nemotron Nano 9B 和 QUASAR Qwen3.5-4B；两个 30B MoE 单项实验暂缓。QUASAR 使用 compressed-tensors 存储，适配解码时需将全局尺度转换为内部的反量化尺度；其运行状态以验证记录为准。

| 方法 | 权重处理 | 推理输入 |
| --- | --- | --- |
| 在线随机块旋转（`brq`，历史配置） | 组内使用带随机符号的归一化 Walsh–Hadamard 矩阵。当前实现按种子生成一块矩阵，在各组重复使用，权重旋转后量化。 | 在线执行相同的旋转后量化。 |
| 完整融合 BRQ（`brq_fused`，第三章基线） | norm 增益并入输入权重，embedding、残差输出、路由及输出头配套旋转；共享输入侧随机符号 DH 块。 | 残差流已在旋转空间，直接做目标激活量化。 |
| 保留 norm 的在线 Walsh–Hadamard（`walsh_online`） | 保留归一化参数，将无随机符号、自然序归一化 Sylvester 矩阵右乘到每个原 NVFP4 投影的权重上后按目标格式量化。HiF4 用 H64，MXFP4 用 H32。 | 各目标投影在量化输入前施加相同矩阵，覆盖注意力和 MoE 的 gate/up 输入、门控激活后的 down 输入。 |
| 仅融合 norm（`norm_fused`，Qwen3 MoE / Qwen3.5） | 将残差路径 RMSNorm 的通道增益并入全部直接消费者，包括未量化的消费者和末端输出头，随后按目标格式直接量化原 NVFP4 权重。共享词嵌入的模型单独写入融合后的输出头。 | 对应 norm 保留归一化计算、通道增益置为中性值。各目标投影直接量化激活。 |
| GPTQ | 从校准输入估计二阶统计量，按列补偿权重误差。按目标分组选择尺度，处理块宽 128，阻尼系数 0.01。 | 直接按目标格式量化。 |
| AWQ 通道尺度搜索 | 以平均绝对激活为统计量，对 20 个指数候选计算仅量化权重的输出误差。共用输入的融合投影共同选尺度。实验只启用通道缩放。 | 先将激活各通道除以选定尺度，再按目标格式量化。 |
| SmoothQuant | 取激活和权重的逐通道峰值，当前采用 α = 0.5。将尺度乘入权重后量化。 | 先除以对应通道尺度，再按目标格式量化。 |

校准默认采用固定的 128 条完整 S1K 训练文本。四个模型共享样本编号，各用自己的分词器。MoE 的校准输入覆盖所有专家，推理仍按模型原有的 top-k 路由选择专家。三个校准入口逐层保存权重，AWQ 和 SmoothQuant 同时保存输入的通道尺度。导出直接读取校准产物中的权重值，检查模型版本、方法、目标格式和完整投影清单。

## 运行

以下命令在仓库根目录执行。示例选用 Qwen3-30B，历史模型验证范围见[验证记录](../../../docs/experience/records/fp4_paper_baselines_20261119.md)。为便于比较，每个模型、方法和目标格式使用独立目录。

```bash
source /home/shaoyuantian/anaconda3/etc/profile.d/conda.sh
conda activate hif4
P=fp4_convert.experiments.paper_baselines
SOURCE="$HOME/.cache/huggingface/hub/models--nvidia--Qwen3-30B-A3B-NVFP4/snapshots/2538ded2a4edb247b4d2b4a8ba24e44bd4c017c3"
RUN="$PWD/Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/qwen3-30b"
```

融合 BRQ 直接导出（旧 `--method brq` 仍指在线版本）。下面的 17 是旋转种子，与下游生成种子独立。

```bash
python -m "$P.export" "$SOURCE" "$RUN/brq-fused-mxfp4-seed17" --method brq_fused --target mxfp4 --seed 17
```

GPTQ、AWQ 和 SmoothQuant 先校准再导出。分别设置 `METHOD=gptq`、`METHOD=awq` 或 `METHOD=smoothquant`，`TARGET` 取 `hif4` 或 `mxfp4`。以下校准命令使用默认的完整数据，仅在正式实验获准且有相应资源时执行。

```bash
METHOD=awq
TARGET=hif4
python -m "$P.calibrate" "$SOURCE" "$RUN/$METHOD-$TARGET-fit" --method "$METHOD" --target "$TARGET" --device cuda
python -m "$P.export" "$SOURCE" "$RUN/$METHOD-$TARGET" --method "$METHOD" --target "$TARGET" --calibration "$RUN/$METHOD-$TARGET-fit"
```

工程短测在校准命令中加 `--smoke-text 'One plus one equals two.'`，使用新的输出目录。可加 `--smoke-layers 1` 验证首层。短文本会在 `recipe.json` 中标为 `qualification`。只覆盖部分投影的目录无法导出为全量模型。

双卡推理短测通过模块入口启动 vLLM，在知道有两张空闲卡时设置 `CUDA_VISIBLE_DEVICES`。以下命令使用前述 BRQ 导出，两次独立请求各生成六个 token，记录所选 token 的对数概率。

```bash
CUDA_VISIBLE_DEVICES=4,5 python -m "$P.smoke" "$RUN/brq-fused-mxfp4-seed17" "$RUN/brq-fused-mxfp4-seed17-tp2.json"
```

正式评测复用仓库入口的参数。生成任务通过 `python -m "$P.entry"` 传入原 `main.py` 参数，选择题通过 `python -m "$P.entry" lm_eval` 传入 `lm_eval` 参数。模型目录选导出目录。目标格式的激活量化已由模型执行，生成入口使用 `--fake_act_quant none`。统一题目、三轮生成、MMLU-Pro 全量与评分口径见[论文实验规划](../../../Native_NVFP4_HiF4_Linear_Puncture/plans/2026-11-19-fp4-paper-experiments-cn.md)。

导出的 safetensors 以 BF16 保存目标格式解码后的操作数，推理时对激活执行目标格式的量化与反量化。该路径用于数值精度研究，磁盘占用和运行时间按实际 BF16 仿真实现解释。GPU 双卡执行与各阶段已取得的证据见[验证记录](../../../docs/experience/records/fp4_paper_baselines_20261119.md)。

正式长度短测可用 `--smoke-sequence-index 35` 选取一条完整 S1K 序列，并以 `--smoke-layers` 减少覆盖层数。它与 `--smoke-text` 互斥，结果始终标为 qualification。Nemotron 校准采用有界显存的完整 SSD 递推，保留跨 chunk 状态及 Linear 输入采集，不截断文本。

普通 QA：`python -m fp4_convert.experiments.paper_baselines.entry lm_eval`，任务为 `arc_challenge,arc_easy,openbookqa,boolq`，`--num_fewshot 0 --batch_size 128 --seed 1234 --log_samples`，不加 `--apply_chat_template`。本机 lm_eval CLI 没有新版 `run` 子命令。引擎参数按用户外机设置固定为 TP2、4096 context、BF16 KV、`enforce_eager=False`、`gpu_memory_utilization=0.90`、`max_num_seqs=128`、`max_num_batched_tokens=8192`；目标模型由 `paper_fp4` 负责 W4A4，无需给它叠加原生 NVFP4 的 linear/moe emulation 开关。五项推理仍走 lighteval。

最新的两个小模型执行范围、融合BRQ、正式QA与下载状态见[2026-11-20记录](../../../docs/experience/records/fp4_single_methods_20261120.md)。

本轮固定队列由 `batch.py` 读取实验目录中的 `all_single_methods/plan.json`：16个配置、304个任务/种子轮次，其中已核验的N9融合BRQ→MXFP4四项QA直接复用。先完成其余普通QA与12次完整校准，再执行五项推理任务的三个种子；同一校准权重跨种子复用。两项校准可在各自单卡并行，评测固定TP2。队列不轮询空闲卡、不自动重试，已有执行目录不能重复启动。

三轮推理使用 `reasoning.py`，沿用根目录 `main.py` 的结果保存与相同的lighteval Pipeline；独立传入引擎及采样种子、模型推荐参数，避免修改其他活动实验依赖的公共入口。每个任务/种子使用独立模型视图与预测缓存，数据路径及摘要固定在 `data/manifest.json`，GPQA使用ModelScope的198题。默认任务prompt和评分保持不变；本机LCB指标的历史名称含`:16`，但实际任务的`num_samples=1`，执行时再次核验每题只有一份回答。两模型的输出上限均为32768、上下文40960，FA2、编译/CUDA Graph、max_num_seqs=128、max_num_batched_tokens=8192。

`results.py` 核对完整题数、逐题分数与汇总一致性、生成次数和实际采样参数后，写入 `scores.csv` 与 `LaTeX/tables/single_methods_results.tex`。推理任务只有三个种子均完成才填均值；未完成项保持空白。QA同时保留acc和acc_norm，以便与外机基线对齐。短测目录不参与正式结果汇总。

### WikiText 上的逐块旋转对照

以无旋转、保留 RMSNorm 增益的源模型逐层处理相同的 32 段 WikiText-2 验证集正文，截取投影量化前的 BF16 激活。在深度最接近模型中点的原生 NVFP4 投影中，两款 Qwen 取完整自注意力的 `q_proj`，两款 Nemotron 取 Mamba 的 `in_proj`。同一幅图的三种方法取完全相同的源输入，HiF4 用 G64，MXFP4 用 G32。

在每段正文中枚举连续 128 个 token（步长 1）和连续 128 个通道（步长 128）。全窗和窗内至少一个量化组均须满足固定 R 的平均 MSE 更低，且在至少 65/128 个 token 上 MSE 更低。该组还须包含符合原机制条件的非零块，即标准 Walsh 的第零坐标达到绝对峰值，其峰值能量占比与 MSE 均高于固定 R。在所有合格窗中按全窗降幅 `1 − MSE_R / MSE_H` 取最大者，并列时取段序、token 起点和通道起点较早者。窗内按同一降幅选择合格组，最后按 `(MSE_H − MSE_R) / mean(x²)` 在该组符合机制条件的 token 中选出星号样例。每款模型、每种格式独立选样。

曲面高度为激活绝对值。表中分别统计星号 token 的入选块、同组全部 128 个 token 和完整窗口。在每一范围内，MSE 由带符号激活与真实目标格式反量化值逐元素计算，峰值能量占比对非零块等权平均。`window_selected/*-selection.json` 保存窗口坐标、筛选数量、筛选前的窗口分布及所选窗口的逐 token 比较。`window_selected/window_metrics.json` 和 `*-window-values.npz` 保存重放的数值与原始或旋转后的带符号坐标和反量化值。原目录中的 `*-examples.json` 保留筛选前全体非零块的 MSE 及旧版单块选样记录。[语料与逐块总体统计](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/rotation_wiki_blocks_20261130) · [按完整窗口重选的证据](../../../Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines/rotation_wiki_blocks_20261130/window_selected)

在仓库根目录以 hif4 运行；采集、筛选与窗口量化各使用调用者分配的一张 GPU。窗口步骤会重新量化全部展示值并复核入选块。已有 window_selected/window_metrics.json 与该目录的四份窗口 NPZ 时，直接运行最后一条即可在 CPU 重绘。

```bash
python -m fp4_convert.experiments.paper_baselines.rotation_inputs
python -m fp4_convert.experiments.paper_baselines.rotation_examples --model Q30
python -m fp4_convert.experiments.paper_baselines.rotation_examples --model Q4Q
python -m fp4_convert.experiments.paper_baselines.rotation_examples --model N9
python -m fp4_convert.experiments.paper_baselines.rotation_examples --model N30
python -m fp4_convert.experiments.paper_baselines.rotation_window_selection
python -m fp4_convert.experiments.paper_baselines.rotation_windows --window-selected
python LaTeX/figures/draw_rotation_wiki_examples.py
```

<a id="mixh"></a>

**MXFP4 的 MixH 转换与推理**

[转换入口](mixh_convert.py)支持 Q30、N9、N30 和 Q4Q 的原生 NVFP4 快照。每个投影沿输入维分成连续的 32 列，各块先翻转从 0 编号的第 0、1、4、21 个输入，再右乘原 R32。记这个组合为 R。保留归一化增益、路由器和残差流。注意力、MLP、MoE 的 gate/up 输入以及非线性之后的 down 输入均在线计算 `A = Q_MXFP4(XR)`。CUDA 路径在同一 Triton 核中完成 FP32 旋转和 G32 舍入。

| 方法 | 离线权重操作，W 按 [输出维, 输入维] 存储 | 校准 |
| --- | --- | --- |
| `mixh` | 对 WR 直接做 MXFP4 舍入 | 无 |
| `mixh_gptq` | 对 WR 做 MXFP4 GPTQ | 默认 `--stats xr` |
| `mixh_unpair_gptq` | 分块求解 M = Rᵀ + Δ，对 WMᵀ 做 MXFP4 GPTQ | 默认 `--stats a --eta 0.01` |

两组 GPTQ 均按 128 列处理、32 列定标，阻尼系数为 0.01。`xr` 用量化前的 FP32 旋转结果，`a` 用舍入后的 A。UnPair 的求解始终使用 A 和同一输入上的 `S = Q_NVFP4(X)`，公式见下节。做配对消融时两条命令使用相同的 `--stats`。MoE 校准用全部 token 覆盖每个专家，校准下一层和推理时按正常路由传播。

在仓库根目录激活 `hif4`。以下示例使用本机 Q4Q 和既有 vLLM 编译扩展，`RUN` 下每个导出路径须为新目录。校准目录提供种子 42 的 S1K 清单及隔离审计，实际读取 128 条完整训练文本。示例显式写出默认统计方式。

```bash
P=fp4_convert.experiments.paper_baselines
REF=/root/data/lzl_program/sec_proj_quant/HiF4
export PYTHONPATH="$PWD:$REF/3rdparty/vllm:$REF/3rdparty/lighteval/src"
SOURCE=/root/data/.cache/huggingface/hub/models--QUASAR-QAT--Qwen3.5-4B-QUASAR-NVFP4-W4A4/snapshots/0a5cc922801e77fd53b69fa7c135ab53d084ef0c
CALIBRATION="$REF/Native_NVFP4_HiF4_Linear_Puncture/results/appendix_q30_hif4/20261201/calibration_rebuild"
RUN=/root/data/HiF4_Sp/results/mixh_q4q
python -m "$P.mixh_convert" "$SOURCE" "$RUN/direct" --method mixh --device cuda
python -m "$P.mixh_convert" "$SOURCE" "$RUN/pair-xr" --method mixh_gptq --stats xr --calibration "$CALIBRATION" --device cuda
python -m "$P.mixh_convert" "$SOURCE" "$RUN/unpair-a" --method mixh_unpair_gptq --stats a --eta 0.01 --calibration "$CALIBRATION" --device cuda
python -m "$P.mixh_convert" "$SOURCE" "$RUN/regh-unpair-a" --method regh_unpair_gptq --stats a --eta 0.01 --calibration "$CALIBRATION" --device cuda
```

最后一条命令在同一转换入口运行 HiF4 的 RegH 分块 UnPair，按 64 列求解，保留归一化增益，使用 A 统计，GPTQ 块宽 128、阻尼 0.01。两种格式分别注册为 `paper_regh` 和 `paper_mixh`。若 TP 切分跨越激活量化组，先还原完整输入做旋转和量化，再取本卡分片。

**标准 Hadamard 对照。** 在同一转换入口使用下列命令，变量沿用上例。两种方法在校准和推理中共用[自然序 Walsh 变换](walsh.py)，保留归一化增益，无随机符号或列重排。HiF4 用 H64，MXFP4 用 H32。两者使用同输入分块补偿及 A 统计，η 与 GPTQ 阻尼各为 0.01。[运行时](standard_h_runtime.py)注册为 `paper_standard_h`，从导出配置核对矩阵、格式和投影范围。

```bash
python -m "$P.mixh_convert" "$SOURCE" "$RUN/h64-unpair" --method h64_unpair_gptq --device cuda --calibration "$CALIBRATION" --stats a --eta 0.01
python -m "$P.mixh_convert" "$SOURCE" "$RUN/h32-unpair" --method h32_unpair_gptq --device cuda --calibration "$CALIBRATION" --stats a --eta 0.01
```

在 Q30 或 N30 上可给以上命令指定两张可见 GPU 并加 `--expert-parallel`。两卡各负责一半专家，使用完整的校准输入。每卡的 gate 和 up 共享统计与补偿解，每个权重仍独立执行 GPTQ。down 按各自专家的实际非线性输出校准，回到首卡后按原路由传播。此参数只控制转换，评测另选 TP。N9 的前两层不含目标投影，短测用 `--smoke-layers 4` 才覆盖两个含目标投影的层。

D3 的四项 QA 使用 [d3_qa.py](d3_qa.py)，生成任务使用 [d3_reason.py](d3_reason.py)。两者都接受 `--entry "$P.entry" --model 模型目录 --gpu 2 --output 新目录`，TP2 使用 `--gpu 2,3`。生成任务还需指定 `--task`（`math500`、`gpqa`、`gsm8k` 或 `lcb`）和 `--seed`（1234、1235 或 1236）。`--qualification` 只做短测。Q4Q HiF4 复用已有的固定旋转权重时，入口使用 `fp4_convert.experiments.appendix_q4q_fixed_rotations.entry`。本机批次的原版 MMLU 入口和九项运行配置见 [D3 批次目录](/root/data/HiF4_Sp/results/unpair/d3_20261219/) 中的 `d3_mmlu.py` 和 `run.py`。

仅做工程检查时可用 `--smoke-text 'One plus one equals two.'` 替换 GPTQ 的 `--calibration`，并加 `--smoke-layers 1` 只转换首层。前缀导出不生成推理配置。短文本或前缀导出在 `conversion.json` 中标为 `qualification`，其中还记录来源、校准输入摘要、投影数及分片哈希。完整模型通过本仓库的 `python -m "$P.entry" lm_eval` 加载，沿用原任务参数。当前 D2 批次脚本指定了旧工程路径，无法注册新的 `paper_mixh`。完整模型的权重以 BF16 保存舍入后的操作数，适用于 W4A4 数值模拟，不能据此估算原生 4 位存储或吞吐。

可在 CPU 上验证矩阵、Triton 解释执行、权重重载和双进程分片。

```bash
CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 python -m unittest -v fp4_convert.experiments.test_mixh
CUDA_VISIBLE_DEVICES='' python -m unittest -v "$P.test_mixh_convert" "$P.test_mixh_runtime" "$P.regh_test"
```

### UnPair 与 AWQ、MR-GPTQ、GPTAQ 的组合

[转换入口](unpair_ptq.py)读取 NVFP4 快照，目标为 MXFP4。下例沿用上文的 `P`、`PYTHONPATH`、Qwen3.5-4B 的 `SOURCE` 和 `CALIBRATION`。正式转换读取同一份完整 S1K 训练集，短测可改用 `--smoke-text`。每次指定新的输出目录。

| `--method` | `--transform` | 后续量化 |
| --- | --- | --- |
| `awq` | `none`、`paired`、`unpair` | 共享输入的投影共用通道尺度，融合后直接舍入 |
| `mrgptq` | `paired`、`unpair` | 在原始 G32 分组上定标，按 Hessian 对角线降序补偿，恢复原列序 |
| `gptaq` | `none`、`paired`、`unpair` | 以独立传播的原生 NVFP4 前缀为参照，逐列加入非对称校正 |

```bash
RUN=/root/data/HiF4_Sp/results/unpair/ptq_q4q
python -m "$P.unpair_ptq" "$SOURCE" "$RUN/check" --method awq --device cuda --smoke-text 'One plus one equals two.' --smoke-layers 4
python -m "$P.unpair_ptq" "$SOURCE" "$RUN/awq-paired" --method awq --transform paired --device cuda --calibration "$CALIBRATION"
python -m "$P.unpair_ptq" "$SOURCE" "$RUN/awq-unpair" --method awq --transform unpair --device cuda --calibration "$CALIBRATION"
python -m "$P.unpair_ptq" "$SOURCE" "$RUN/mr-unpair" --method mrgptq --transform unpair --device cuda --calibration "$CALIBRATION"
python -m "$P.unpair_ptq" "$SOURCE" "$RUN/gptaq-unpair" --method gptaq --transform unpair --device cuda --calibration "$CALIBRATION"
CUDA_VISIBLE_DEVICES='' python -m unittest -v "$P.test_unpair_ptq"
```

`unpair` 为默认值，阻尼 `--eta` 默认 0.01。配对和 UnPair 的在线路径均只做一次标准 H32 和一次项目 MXFP4 激活量化。两种逆变换都在最终权重量化前融合。MR-GPTQ 与 GPTAQ 都用实际量化激活 A 累积二阶统计，阻尼 0.01，处理块宽 128。详见[分组校准](unpair_ptq_fit.py)和[列更新](unpair_quant.py)。

- **AWQ** 沿用原来的 20 个缩放指数和仅量化权重的搜索损失。`none` 复用原单项校准。旋转组先选通道尺度 D，再以 `A = Q_MXFP4((X / D) R)` 校准。将同输入的源参照 `S = Q_NVFP4(X)` 除以 D，对 `W D` 融合逆变换。推理先除以 D，再做 H32。
- **MR-GPTQ** 采用 [FP-Quant 的 MSE 观察器](https://github.com/IST-DASLab/FP-Quant/blob/master/src/quantization/quantizer.py)和[静态列重排](https://github.com/IST-DASLab/FP-Quant/blob/master/src/quantization/gptq.py)。每组搜索 100 个候选，误差幂次为 2.4。权重网格采用 E8M0 组尺度和固定的全局系数 4/3，导出时将该系数并入 BF16 反量化值。激活保持本项目的 G32 规则。这是格式转换适配，未启用 QuTLASS。
- **GPTAQ** 沿用[作者实现](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/main/fake_quant/gptaq_utils.py)的校正系数 0.25。UnPair 用当前输入求 M，GPTAQ 则使用原生前缀得到的 `S_ref`。为使融合权重对应的参照输出仍为 `S_ref Wᵀ`，取 `Z M = S_ref`，按块解 `Mᵀ(ZᵀA) = S_refᵀA`，用 `ZᵀA − AᵀA` 构造校正。M 奇异或残差校验失败时停止。

完整导出用[专用入口](unpair_ptq_entry.py)注册 `paper_unpair_ptq`。选择题运行 `python -m "$P.unpair_ptq_entry" lm_eval` 并传入原评测参数，生成任务运行 `python -m "$P.unpair_ptq_entry"` 并传入 `main.py` 的参数。AWQ 的 `paper_metadata/input_divisors.safetensors` 须随模型保留。短文本和前缀导出在 `conversion.json` 标记为 `qualification`，前缀没有推理配置。权重按 BF16 保存量化并反量化后的值，仅用于 W4A4 数值模拟。

### UnPair 的局部验证与 Q4Q 对照

[固定矩阵](../../README.md#matrices)在 HiF4 下为 RegH（64 维），在 MXFP4 下为 MixH（32 维）。同一目标格式下，配对和 UnPair 共用激活侧矩阵。早期窗口实验的 MXFP4 对照使用原 R32，不能将其成绩记入 MixH。

普通配对 GPTQ 默认用量化前的 `XR` 统计。UnPair 默认按目标组宽分块、用同输入参照，η = 0.01，GPTQ 使用量化后的 `A`。全维 QEP 式补偿和跨层参照只在明确指定时启用。单独消融补偿时两组须使用相同的统计方式和[共享尺度规则](#mx-scale)。复核旧实验以导出配方的 `gptq_input` 或实际 `input_scope` 为准。

在同一输入上构造源激活 `S = Q_NVFP4(X)` 和目标激活 `A = Q_target(XR)`。对每组计算 `G = AᵀA`、`λ = η tr(G)/g`，求解 `(G + λI)Δ = Aᵀ(S − ARᵀ)`，将 `M = Rᵀ + Δ` 左乘到 `Wᵀ` 后再做 GPTQ。零能量组保留配对矩阵。η 与 GPTQ 阻尼独立。推理只执行原有的激活旋转和量化，权重按 BF16 QDQ 保存。

在仓库根目录用已激活的 `hif4` 和一张可见 GPU 运行。Q30 为 NVFP4 快照，CALIBRATION 为含 `calibration/s1k_clean` 和隔离审计的校准目录，PROBE 为新输出目录。首层 Q/K/V 分别报告连续解、GPTQ 权重的 FP32 点积及实际 BF16 乘法误差。GPTQ 统计使用 A。

```bash
python -m unittest fp4_convert.experiments.paper_baselines.test_unpair
python -m fp4_convert.experiments.paper_baselines.unpair_eval "$Q30" "$CALIBRATION" "$PROBE" --eta 0.01 --damping 0.01
```

**Q30 旋转和补偿联合搜索（局部实验）**

[独立入口](joint_study.py)在 GPU 2、3 上分别运行 HiF4 和 MXFP4，均为 TP1。使用 [C2](unpair_eval.py) 的原始报告定位已核验的快照和 S1K，按文件哈希绑定本机 WikiText-2 的原生前缀缓存。下列命令在仓库根目录、已激活的 `hif4` 环境执行，`RUN` 指向新的结果目录。先验证短测，再单独运行正式命令。

```bash
P=fp4_convert.experiments.paper_baselines
REF=/root/data/lzl_program/sec_proj_quant/HiF4
export PYTHONPATH="$PWD:$REF/3rdparty/vllm:$REF/3rdparty/lighteval/src"
C2="$PWD/Native_NVFP4_HiF4_Linear_Puncture/results/unpair/c2_q30_20261218/verified/report.json"
WIKI=/root/data/HiF4_Sp/results/mixh_nmse_20261219
CUDA_VISIBLE_DEVICES='' python -m unittest discover -v -s fp4_convert/experiments/paper_baselines -t . -p 'test_joint*.py'
CUDA_VISIBLE_DEVICES=2,3 python -u -m "$P.joint_study" "${RUN:?}/qualify" --c2 "$C2" --wiki "$WIKI" --qualification
CUDA_VISIBLE_DEVICES=2,3 python -u -m "$P.joint_study" "${RUN:?}/formal" --c2 "$C2" --wiki "$WIKI"
```

正式运行从标准 H64 或 H32 出发，以 FP64 计算分块补偿后的正则化目标，比较完整单翻转、停滞后试双翻转及三个固定种子的随机搜索。每组 QKV 共用一个输入掩码。完整评分预算为 g 和 4g，初始解单列，共享已经计算的相同邻域。固定对照为标准 H 和 RegH 或 MixH，所有方案都按量化后的 A 统计完整 GPTQ 矩阵，阻尼 0.01。

用前 24 段拟合、后 8 段验证，先测第 0、7、15、23 层。优先选两种格式都优于较强固定基线的共同策略，按较小的相对降幅排序，逐段配对差值区间含零时优先低成本方案。某格式未胜出时，固定搜索策略和预算，在开发层对搜索方案和两个固定对照补测 η = 0.001、0.03、0.1，沿用 0.01 的结果。边界最优且优于相邻值时，向外补测一次 0.0001 或 0.3。其余 20 层未通过时只对尚未调参的格式触发同一流程，复用层的结论注明探索性。冻结选型后才以 S1K 的 128/32 条独立重拟合和复核。

`--qualification` 压缩层数、种子和复核预算，强制覆盖一次 η 补测，S1K 用训练池中最长的两条作测量，其余 126 条拟合。短测另存，正式运行不读取其选型或权重。`launch.json` 记录输入和代码版本，逐层目录保存 `scores.json`、搜索轨迹、`rows.json` 及带掩码和冻结尺度的 BF16 操作数。`frozen.json` 在 S1K 测量前写入。最终查看 `completed.json`、`summary.json` 和 `REPORT.md`。结论限于投影模拟，不代表整网任务表现、压缩存储或推理提速。

**Q30 校准规模复测。** [独立入口](joint_scale.py)固定上轮的随机 g 方案、三种子和第 7、15、23 层，分格式比较同 η 的标准 H、RegH 或 MixH 和搜索结果。主比较 η=0.01，MXFP4 另测 0.001。WikiText-2 raw v1 训练文本用双换行拼接，从完整的 2048-token 不重叠分块中用种子 42 无放回抽 128 个窗口，窗口间隔离注意力。校准用 GPU 重放原生前缀，验证用原缓存的 8 段、1,500 个 token。旧校准集是 24 个短段落，规模、文本、上下文长度和前缀设备都有变化。

沿用上面的环境变量，`C3` 指向已完成的原始联合搜索正式目录，`RUN` 是新的空父目录。每张卡各重放一半完整序列，合并后每种格式用相同的冻结输入在单卡完成搜索和评测。

```bash
C3=/root/data/HiF4_Sp/results/unpair/joint_q30_20261220_1841/formal
CUDA_VISIBLE_DEVICES=2,3 python -u -m "$P.joint_scale" "${RUN:?}/qualify" --c2 "$C2" --wiki "$WIKI" --reference "$C3" --qualification
CUDA_VISIBLE_DEVICES=2,3 python -u -m "$P.joint_scale" "${RUN:?}/formal" --c2 "$C2" --wiki "$WIKI" --reference "$C3"
```

短测在第 7 层用完整 Wiki 校准规模、一个种子，另用 S1K 训练池中最长八条覆盖前两次原生层前向、两层投影和跨语料切换，其中最长两条用作短测验证。正式运行按格式独立判断，η=0.01 的搜索方案相对两种同 η 固定对照都需降低合并 GPTQ 后 BF16 NMSE 且分别至少改善两层。未通过的格式接着用标准 S1K 128 条完整训练文本重新拟合，并在 32 条完整留出文本上复核。η=0.001 不影响此判断。`cohort.json` 记录实际抽样，`train.json` 记录校准输出误差，`ranks_current.json` 和 Wiki 的 `ranks_previous.json` 记录选型冻结后的同候选秩相关。每个阶段更新 `REPORT.md` 与 `summary.json`，最终完成另查 `completed.json` 和退出码。

Q4Q 对照复用 2026-12-17 的 H10 评测工程 REF 和其中的编译扩展。Q4Q 为 QUASAR 原生快照，RUN 为新的绝对路径。`--h10` 提供校准和推理配方。以下命令使用默认分块 UnPair，复现最初的 H10 同统计消融时，在两条转换命令中均改用 `--stats xr`，并另选输出目录。先核验参考文件并用最长两条完整序列测试前四层，再用全部 128 条从原模型重新转换。导出校验和五组评测短测均通过后才执行正式 16 轮，`evaluation/summary.json` 汇总原始分数（0–1）。

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REF/3rdparty/vllm:$REF/3rdparty/lighteval/src:$PWD"
H10="$REF/Native_NVFP4_HiF4_Linear_Puncture/results/appendix_20261217/evaluation/Q4Q-H10/export"
python -m fp4_convert.experiments.paper_baselines.unpair_q4q_eval --reference "$REF" --preflight
python -m fp4_convert.experiments.paper_baselines.unpair_q4q "$Q4Q" --h10 "$H10" --stats a --eta 0.01 --output "${RUN}_qualification" --qualification
python -m fp4_convert.experiments.paper_baselines.unpair_q4q "$Q4Q" --h10 "$H10" --stats a --eta 0.01 --output "$RUN"
python -m fp4_convert.experiments.paper_baselines.unpair_q4q_eval --reference "$REF" --model "$RUN/model" --output "$RUN/evaluation"
```

Q4Q 的全维 QEP 式对照使用独立的 `RUN` 目录，将上述两条转换命令中的 `unpair_q4q` 换为 `unpair_q4q_full`。评测入口仍用 `unpair_q4q_eval`。全维解保留跨块项，以每个投影的输入宽度 d 计算 `λ = η tr(AᵀA)/d`，η 为 0.01。源参照仍为 NVFP4 的 S，在线旋转和 HiF4 量化组宽仍为 64。导出后按 `conversion.json` 中的 `ablation=Q4Q-Full-QEP` 与 `compensation=full` 区分全维权重。离线保存的全维矩阵与尺度约占 15.35 GiB，推理不加载它们。

Q4Q 原版 MMLU 的历史 H10 消融固定用 XR。其 `q4q_mmlu.py` 对两种补偿都要求 `--stats xr` 导出的权重，不能用默认 A 权重替换。已激活 `hif4` 的调用者使用[本次启动配置](../../../Native_NVFP4_HiF4_Linear_Puncture/results/unpair/q4q_mmlu_20261218/kv65/launch.txt)。`q4q_mmlu.py ROOT NAME` 读取 `ROOT/prep/{plan,dataset}.json`，核对权重、数据和入口版本。原生组 `nv` 复核已有的 `nv/qualification_ct`，其余组各跑 80 题短测，再用 `lm_eval` 做 57 科完整 5-shot。正式结果逐题核对后写入 `NAME/formal/items.json` 和 `NAME/summary.json`。

`q4q_mmlu_compare.py ROOT` 接续已分别启动的 NV 评测和 H10 转换，依赖两组的 `tmux.pid` 和退出记录 `nv/run.exit`、`pair/convert.exit`。若计划指定 `pair_owner`，直接接收该次 H10 的 `pair/run.exit` 和完整结果，避免另一组失败后重复转换或评测。空出的卡依次承接 `block`、`full`。仅当 `block` 相对 `pair` 的净增答对数乘 200 小于 14,042 时，才用 `q4q_mx.py` 转换并评测 `mx_pair` 和 `mx_block`。各组 GPTQ 统计使用量化前的 FP32 XR。逐题胜负、准确率差及配对自助法区间写入 `comparison.json`。

Q4Q 验证集选优复用 [MMLU 计划](/root/data/HiF4_Sp/results/unpair/q4q_mmlu_20261218/four_gpu_2341/prep/plan.json) 的源权重和 H10 配方。固定 RegH、GPTQ 块长 128、阻尼 0.01。原配对、分块、全维的 XR 权重直接用作三组对照。将 GPTQ 的统计改为量化后的 A 时，另测配对和两种补偿，后两者各取 η ∈ {0.001, 0.01, 0.03, 0.1, 0.3, 1}。再固定 A 和 η = 0.01，各测一次分块与全维的跨层补偿，共 18 个配置。

`q4q_search_fit.py` 默认等价于 `--mode block --stats a --reference local --eta 0.01`。`--mode pair` 默认使用 XR，不传 η。全维需指定 `--mode full`。两种补偿都用 A 拟合源激活 S。`--reference local` 在目标模型的同一份输入上计算 S，`--reference native` 则从原生 NVFP4 模型独立前向得到对应投影的 S。校准过程中逐层校验权重、变换和尺度的重载，导出只保留融合后的 BF16 模拟权重。以下为跨层分块的短测示例。激活 `hif4` 后，沿用上文的参考工程路径，`PLAN` 指向 MMLU 计划，`RUN` 为新目录。

```bash
CUDA_VISIBLE_DEVICES=0 python -m fp4_convert.experiments.paper_baselines.q4q_search_fit --plan "$PLAN" --mode block --stats a --reference native --eta 0.01 --output "$RUN/fit_short" --qualification
CUDA_VISIBLE_DEVICES=0 python -m fp4_convert.experiments.paper_baselines.q4q_drift --plan "$PLAN" --output "$RUN/drift_short" --qualification
```

`q4q_mmlu_val.py` 和 `q4q_qa_val.py` 都接受 `--model MODEL --gpu GPU --output OUT`，短测另加 `--qualification`。使用原 `lm_eval` 和同一推理入口，只通过任务配置指定 validation。MMLU 取 57 科共 1,531 题的准确率，ARC-C、ARC-E、OpenBookQA 取 acc_norm，BoolQ 取 acc。五项各占 20%，按未舍入的均分排序，精确相同时并列。BoolQ 参与选优，不能再当作独立测试证据。各模型的 S1K 留出误差只用于分析。[本次批次命令与分配](/root/data/HiF4_Sp/results/unpair/q4q_search_20261219/run.py)记录各候选的转换、评测、输入一致性检查和汇总。

四模型 D2 基线用原版 MMLU 测试集。[本次批次](/root/data/HiF4_Sp/results/d2_mmlu_20261219/run.py)复用 Q4Q 的原生结果，补测另外三组原生及八组直转。运行 `python -m "$P.d2_mmlu" --entry "$P.entry" --model "$MODEL" --gpu 0 --output "$OUT"` 时，`MODEL` 指向原生视图或直转导出，`OUT` 必须是新目录。原生组加 `--backend emulation`，原生 MoE 另加 `--moe-backend emulation`。30B 直转使用 `--gpu 0,1`。每组先加 `--qualification` 验证 80 题，再换目录评完 57 科的 14,042 题。两阶段均核对 5-shot 提示、四选项有限似然、逐题答案和分科得分。正式结果还核对按题数加权的总分。具体模型快照与输入长度见[实验记录](../../../docs/experience/records/fp4_paper_baselines_20261119.md)。
