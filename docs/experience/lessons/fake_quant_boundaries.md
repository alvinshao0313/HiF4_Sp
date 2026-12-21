# fake quant 与实际低比特执行

检验旋转搜索是否过拟合时，固定同一组输入、补偿系数和 GPTQ 统计，分开核对校准与留出上的配对残差、补偿后激活、连续投影和冻结权重输出。比较原候选在每层内的排序，避免把层间误差量级当成候选预测力。[2026-12-20 Q30 联合搜索复核](../records/fp4_paper_baselines_20261119.md)中，无需拟合补偿矩阵的配对误差在校准文本两半间排序已很不稳定。首层 QKV 前只有嵌入与归一化，按序列隔离仍可能有大量重复的输入行。首层排序较稳定，不能单凭首层和中间层的差异推断增加校准量的效果。

比较校准规模时，用相同层、种子、固定对照和留出输入，分别检查候选排序稳定性与候选的实际误差差距。[Q30 三层复测](../records/fp4_paper_baselines_20261119.md)中，S1K 上校准目标与留出激活的秩相关高于 Wiki，但随机候选间的留出连续投影误差差距也更小，最终搜索相对标准 H 的优势仍不确定。两种语料的校准集和验证集都不同，不能将跨语料的相关性变化只归因于校准量。应在同一 η 下报告搜索增量，另固定方法比较 η。

同时复用 CPU 缓存与 GPU 原生前缀时，单独核查路由器并列得分和跨样本注意力隔离。[Q30 校准规模复测](../records/fp4_paper_baselines_20261119.md)首段在相同输入上，路由 logits 逐值相同，CPU 与 GPU top-k 的专家集合仍有 [4 个位置不同](/root/data/HiF4_Sp/results/unpair/joint_wiki128_20261220_2025/prep/check2.log)。对齐原 CPU 的 softmax 与 top-k 后，[同一输入的专家集合一致](/root/data/HiF4_Sp/results/unpair/joint_wiki128_20261220_2025/prep/check2_fixed.log)。变动批中某条序列也会改变专家 GEMM 的行数和舍入，跨序列隔离应在注意力输出处核查。该段第 1 层的完整 GPU 前缀对旧 CPU 缓存仍有 [0.00788% NMSE](/root/data/HiF4_Sp/results/unpair/joint_wiki128_20261220_2025/prep/check_fixed.log)，仅为首段抽查。不同旋转共用冻结输入，不据此假设设备间逐层数值一致。

逐层转换短测先从发布快照的量化清单定位实际需要转换的层，保留从第 1 层到目标层的完整前向。按投影名核对实际转换集合、权重索引和重载分片。[2026-12-20 N9 分块 UnPair 短测](../records/fp4_paper_baselines_20261119.md)中，前两层的前向正常完成，目标投影数仍为零。把前缀延长到第 4 层后，HiF4 和 MXFP4 各覆盖两个含目标投影的层。所需前缀长度取决于快照的量化范围。

原生前缀的计算精度也会影响局部量化损失。比较不同旋转时冻结同一份输入，单独检查前缀的点积与回写精度。若单层结果用于展示，保留事先比较的范围、选层依据与合并结果。[四模型 MXFP4 对照](../records/fp4_paper_baselines_20261119.md)中，Q4Q 首段按同精度重放的 32 层输入完全一致，改用 CPU 默认 BF16 线性运算后部分层的胜负改变。Q4Q 的激活合并结果在前 24 层和全部 32 层上方向相反。该现象只在这批文本及对应快照上验证。

量化损失要写清参照。激活与权重的新增舍入误差分别对照 XR、WR，投影误差还受另一侧的能量分布和误差方向影响。[Q30 前 24 层实测](../records/fp4_paper_baselines_20261119.md)中，超过 Walsh 能量占比 5/8 的非零激活块只有 2/9,357,312，Q/K/V 权重块只有 5/7,864,320。直接比较最大绝对值，MixH 在 49.91% 的激活块和 49.79% 的权重块上低于 H32。阈值只给出峰值下降的充分条件，实际占比和舍入损失要分别测量。

比较固定旋转时，各组复用每层的同一份原生输入，保留逐层、逐段的误差平方和和参照能量。跨层合并按参照输出能量加权，逐层 NMSE 等权均值回答的是另一问题。[2026-12-19 Q30 前 24 层](../records/fp4_paper_baselines_20261119.md)中，MixH 对 H32 的微小优势只出现在 Q/K/V 按能量合并的统计中，逐层等权时顺序反转。比较近似持平的方法应同时给出逐层方向和合并口径，单个选中窗口不能代表全部真实输入。

MixH 按行右乘时先翻转每组输入的第 0、1、4、21 列，再做原 R32。矩阵不对称，配对权重也要用 WR。用单位矩阵核对方向，再核对旋转前后的点积和舍入边界。仅检查正交性无法发现转置用反。以当前 vLLM 的 ModelOpt MoE 模拟为 UnPair 参照时，同层专家的第一、第二个 GEMM 分别取各自输入尺度的最大值再求倒数。Q30 首层的 128 个 down 投影有 96 种尺度，逐专家取倒数会改变拟合目标。这一规则只适用于该模拟实现。见 [MixH 验证记录](../records/fp4_paper_baselines_20261119.md)。

2026-12-18 的 [UnPair 对照](../records/fp4_paper_baselines_20261119.md)核实，Q4Q 的 H10 用量化前的 FP32 X·RegH 累积 GPTQ 统计，在线矩阵乘法使用舍入后的激活 A。复用 H10 做消融时，分别累积 GPTQ 统计和 UnPair 的块内 AᵀA。第一组可直接对照相同输入下的 Hessian 迹，后续层接收已转换前缀的输出，统计值会随权重改变。只有 GPTQ 本身也使用 A 时才可共用同一份 Gram 矩阵。

2026-12-18 在 [Q4Q MMLU 短测](../records/fp4_paper_baselines_20261119.md)中，当前 vLLM 对 GDN 融合投影的元组分片只写入一个全局尺度槽。用 `bind_fused_scales` 展开分片，逐槽对照源权重和输入尺度，确认 200 个投影映射到 128 个融合层。A800 上图编译路径遇到 FP8 指令支持问题，本次各组统一用 eager。原生 NVFP4 快照通过模拟核评测，不能据此推断原生 FP4 硬件吞吐。

同次 MMLU 的首轮 80 题短测含最长输入，完整集按长度排序后第一批的长题更集中，`prompt_logprobs` 在 FP32 `log_softmax` 处显存不足。逐题长度合规不保证整批评分能放进显存。核对词表、长题分布和 KV 预留，给概率计算留出空间，并验证正式首批。见[评测记录](../records/fp4_paper_baselines_20261119.md)。

2026-12-18 的 [Q4Q 同题复跑](../records/fp4_paper_baselines_20261119.md)中，保留原 `lm_eval` 与 vLLM 入口，同一张 A800 上的 H10 在 80 题中有 2 题预测变化。即使总分相同，逐题选择也可能变化。排查推理改动的影响时，先以未改动的路径重复相同输入，分别比较权重和输入指纹、逐题预测及总分。该短测只覆盖两个学科，无法据此确定波动来源或估计全量分数的波动范围。

QUASAR Qwen3.5-4B 的 compressed-tensors NVFP4 全局尺度是量化乘数，转换为 ModelOpt 风格的反量化尺度时需取倒数；字段改名本身不够。2026-11-20 对200个投影各抽取8行，映射后的解码与 compressed-tensors FP32参考解码后转BF16完全一致。该模型共享embedding/head，完整norm融合旋转需拆开输出头，分别处理embedding旋转与末层norm增益；GDN、普通注意力和头部等价性检查，以及完整200投影导出见[本次记录](../records/fp4_single_methods_20261120.md)。这是该发布版本的数值及拓扑证据，不代表任务精度或其他存储方案的通用约定。

[D2 直转核验](../records/fp4_paper_baselines_20261119.md)中，Qwen3-30B-A3B 的 K、V 投影还带有 `k_scale`、`v_scale`。对[保留原分片的 BF16 直转导出](../../../fp4_convert/experiments/paper_baselines/export.py)，从源逻辑索引中只剔除 NVFP4 投影的 `weight_scale`、`weight_scale_2`、`input_scale`，将剩余键及其分片与导出索引比对。按投影前缀整体排除再补回 `weight` 会误删预期清单中的 KV 尺度。此规则只适用于该导出路径。

全量转换先核对发布索引中的逻辑投影，再映射到引擎融合层。Qwen3.8-27B 的 NVFP4 范围包含输出头，另有 94 个 FP8 投影。AWQ 和 SmoothQuant 对同一融合输入的各分支使用共同尺度，推理按该尺度处理输入。Nemotron 9B 的整模型 CPU 短测验证了校准权重和尺度的保存、重载及实际调用。[四模型基线验证记录](../records/fp4_paper_baselines_20261119.md)

证据状态：包含早期 dense fake quant 实现记录，以及 2026-10-16 原生 packed NVFP4 的真实 TP2 性能短测；不代表正式准确率或原生 FP4 硬件计算核的性能。

2026-11-16 的[格式转换补充实施](../records/thesis_format_conversion_20261116.md)验证了选定权重的导出边界：主线 `_state_to_tensors()` 会再次执行标准HiF4量化，不能直接用于保留层级scale搜索或GPTQ的结果。独立适配直接保存选定BF16 QDQ值，真实第0层388个投影验证了保存重载一致性，实际attention/专家输入检查验证了运行时使用这些值。此证据仅覆盖导出与算子语义，不能由权重MSE降低推断下游精度改善，也不代表packed存储或原生FP4加速。

2026-11-17 的同项续查复现了GPTQ第5层expert35在128条完整S1K上的零路由，router计数与实际投影输入采集计数一致；第0层全部专家被访问并不保证深层覆盖。完全零输入不能交给dead-column逻辑清零权重。扩大校准须保留测试/验证/开发隔离，逐层记录全部专家的真实有效token，并核对gate/up/down采集；样本数增加本身不是覆盖证明。扩大GPTQ数据预算后，与保持128条的A20比较须明确数据量和成本差异，不能继续称为等校准量对照。

2026-11-18 的完整尝试进一步确认：850条S1K修复了旧层4的覆盖，但在新GPTQ前缀下的层21仍有expert29零命中；局部失败层修复不能外推全模型。用户随后改用纯C4并要求先做512×512覆盖检查。原生前缀的覆盖预检和GPTQ转换后的实际覆盖应分别记录；更换数据来源可能改变路由分布，但是否改善覆盖或下游精度仍须新证据，不能由C4名称或样本数量推定。

2026-11-18 用户后续授权改用LLM Compressor式全token、全专家校准，并恢复与A20完全相同的128条S1K。此时必须区分**校准输入覆盖**与**自然路由命中**：gate/up统计全部有效层输入，down统计每个专家实际的SiLU(gate)×up，不能用公共MoE输入替代down；最终输出仍只聚合原top8及其原权重。零自然路由不再触发原来的“无校准输入”失败，真正的零校准或计数遗漏仍失败。32专家分批只限制Hessian驻留，不减少每个专家看到的语料。恢复稀疏传播/推理后检查路由与输出、保存重载，不能把局部校准覆盖写成全模型质量保证；具体实测与最新状态仍见[同一实施记录](../records/thesis_format_conversion_20261116.md)。

[HiF4 实现记录](../records/implementation/hif4_vllm_fake_act_quant.md) 和 [NVFP4 实现记录](../records/implementation/nvfp4_vllm_fake_act_quant.md) 描述 dense Linear 输入上的 quant-dequant，再交给原浮点 GEMM。它们不等于 packed 低比特计算核，也不覆盖全部 MoE 路径。

- fake quant 用于研究数值扰动，不能据此声称模型实际位宽、存储压缩率或推理速度已经改善。存储口径需另说明 scale、zero-point 等额外开销。
- HiF4 记录包含按 64 分组和非整组 padding 等处理；应按实际实现核对形状和 lm_head 排除条件，不能把该局部入口等同于完整 W4A4 模型。
- NVFP4 记录要求对应 activation-scale sidecar 与 layer prefix；缺失或不匹配应明确失败，不能无依据改成其他 scale 或静默降级。
- 文末的“建议验证”描述待做检查，不是通过记录。精度与吞吐结论仍需要相应运行证据。

2026-11-10 的 [NVFP4 算子核查](../../../NVFP4/reports/operator_flow_audit_20261110T092657Z/REPORT.md)
区分了两条常被混称为“BF16＋QDQ”的路径：当前 `native_nvfp4_linear` 直接复用 vLLM
QDQ，在 A800 上走 PyTorch reference；`--fake_act_quant nvfp4` 使用另一套 Triton QDQ。
6 个真实 W2 输入上，前者与普通 Linear emulation 输出完全相同；更明显的外围差异是研究
MoE 将 router 权重转 BF16、在 W2 输出转 BF16 后加权并逐专家累加，而 vLLM 保留 FP32
router 权重、在 FP32 accumulator 上加权并调用 top8 sum。独立隔离测试已确认这些差异，
但未归因下游准确率。另一路 Triton fake QDQ 的 66 个真实张量中有 257/86016 个输出不同；
已定位倒数计算舍入跨 E2M1 中点的反例，不能把该结果归给没有调用它的研究路径，也不能
从位不一致直接推断准确率下降。当前真实 BF16 SiLU 后乘 up 与 vLLM 相同，不应擅自
改成 FP32 合并后仅舍入一次。原始日志、源码/输入哈希、逐例指标与适用边界均在核查记录。

2026-10-16 的[轨迹校准运行](../../../Native_NVFP4_HiF4_Linear_Puncture/results/reasoning_trace_calibration/continue_20261016T135141Z/REPORT.md)进一步核实：原生 packed NVFP4 checkpoint 在 A800 上实际使用 Linear/MoE emulation，attention 已是 FlashAttention 2；packed 存储本身不代表获得原生 FP4 硬件加速。16 条整批等待还会因长尾题造成低并发，应先检查真实请求队列和吞吐。独立 TP2 小规模诊断中，CUDA Graph 的 16 请求/64 步吞吐为 eager 的约 1.32 倍，1024 个 greedy token 一致；此证据不覆盖正式批量 128、完整长轨迹或 HiF4 自定义路径，不能直接改正式引擎并声称等价或加速。

## 动态专家数须保留实际量化与累加边界

2026-10-23 的 [matrix_norm Ban 接入](../records/ban_matrix_norm_20261023.md)实测确认：
独立 vLLM 校准入口需像根 main.py 一样传递 HiF4 sidecar 环境变量，不能仅靠构造期
current-config；嵌套 MoE helper 的无路径查询可能遗漏 RegH。应在实际 worker 核对
显式与隐式 sidecar 一致，不直接以普通 Transformers 加载 BF16 导出替代 HiF4 校准。

同一次验证发现，改变 top-k 也可能切换求和实现：当前 vLLM top-3/4 专用核逐次 BF16
舍入，而 top-8 使用通用求和，最小数值对照已证实不同。Ban 紧凑分发保留原 QDQ/GEMM，
并在末端补零到原 top-8 后求和；真实 TP2 masked/compact 的最后位置 logits 一致。
此证据限于本次 2×2048 输入和短 decode，不证明所有模型/内核的低精度求和都相同。

参考 PyTorch 路由重算与原 fused 路由的微小局部差异，在该 HiF4 模型上仍产生可见的
完整模型 logits 差异。因此须将原生路由 no-op、参考路由未剪枝、实际剪枝三者分开，
避免把重算路由或分发实现变化当成剪枝效果；不据局部一致宣称下游准确率或吞吐提升。

当前调用方式见 [仓库 README](../../../README.md)，底层 HiF4 量化过程见 [量化流程](../../guides/hif4_gpu_quant_flow.md)。

## 量化残差代理的闭式下降不保证留出误差下降

2026-11-05的[H-only CPU真实q_proj诊断](../records/matrix_only_analytic_20261105.md)中，固定norm与基础权重，
完整跨块Gram缓存配合两次闭式扫块和真实权重QDQ回溯，可显著降低训练误差，但留出验证误差反而升高；
初始RegH参与验证选优后，解析候选被舍弃。此证据限于真实4096×2048 Linear、256训练token及固定阻尼，
既不证明闭式方法普遍无效，也不支持直接用于全层转换。

实现时须区分三个量：冻结量化残差的凸二次代理、重新量化后操作数的实数乘积误差、最终BF16输出误差。
缓存恒等式可以精确评价第二个量，但不能省去第三个量及留出数据上的检查。权重采用`[in,out]`推导时，
仍应转回`[out,in]`后按输入维G64量化，不能随矩阵记号转置而改量化轴。

层0 embedding加输入norm是逐token独立的，所以可用少量真实token检验Linear机制；重复token不增加输入覆盖，
该便利不适用于attention之后或更深层。应保留末步和选优结果，并将小样本过拟合解释标作待隔离假设。
CPU低预算求解耗时、训练目标下降都不能替代等质量GPU转换或下游验证。

## 共用 E2M1 数值不等于 scale 格式相同

2026-11-04 的 [MiniMax MXFP4 转换](../../guides/minimax_mxfp4.md)中，NVFP4 与 MXFP4
均使用 E2M1，但前者是 group-16 / E4M3 scale 加全局倍率，后者是 group-32 / E8M0。
既有 packed GEMM 内核可参数化传入 group-32 和解码后的 FP32 scale，其 NVFP4 wrapper
却固定了 group-16/E4M3，不能直接用于 MXFP4。新路径的 CPU 格式/保存重载及真实
专家转换、SM80 编译已有证据；GPU 数值和正式准确率仍须依据 RUN 后续产物，不能
用权重 NMSE 或离线编译通过替代。

2026-11-09 的 [Qwen3 路由专家 MXFP4 对照](../records/qwen3_mxfp4_20261109.md)补充了
CPU 格式与真实权重证据：Qwen 的 `weight_scale_2` 是组 scale 的乘数，不能复用
MiniMax 转换器的倒数语义。应先按现有 GEMM 的顺序解码并舍入 BF16，再应用指定变换。
FP32 RegH 之后直接 MXFP4 量化与先舍入 BF16 再量化不同；须把中间 dtype 写入契约。
floor scale 使用二进制指数／`frexp` 并测试二次幂邻域，避免浮点 `log2` 舍入跨指数。
直接版后续 GPU 验证补充：vLLM `activation_kernels.cu` 的 SiLU 结果先舍入 BF16，
再与 up 相乘并舍入 BF16。独立参考若把两步合并为 FP32，会改变下游 MXFP4 编码，
本例 batch256 完整 MoE NMSE 达 `4.27e-4`；保留原生两次舍入后，在真实 layer0
TP4 rank0、tokens=1/256/8192 下完整 MoE NMSE 均为 0。不能用放宽量化误差解释
这种参考边界错误。运行接入应调用现有 `apply_moe_activation`，此版本
`vllm._custom_ops` 不再导出 `silu_and_mul`。完整模型和下游准确率另按 RUN 验证。

2026-11-10 同一 Qwen3 对照新增 UOS c7.25 的 ceiling 规则时，指数采用精确阈值比较：
`amax=m*2**k, m∈[0.5,1)` 时，`ceil(log2(amax/7.25)) = k-3+int(m>29/32)`。
等于阈值时不能加一；`floor(log2(amax/7.25))+1` 在这些点不等价。CPU 用 `frexp`，
GPU 用 FP32 指数和尾数位比较，避免近似 `log2` 导致跳档。独立阈值搜索核验10,822个
随机/边界值，实际 GPU 内核核验822组精确阈值及相邻浮点数的 scale/编码/重建。
这仅证明该尺度公式及格式边界正确，不证明下游精度优于旧直转；完整证据继续归于
[同一实验记录](../records/qwen3_mxfp4_20261109.md)。

2026-11-10 的 [Qwen 二级 scale 对照](../records/qwen3_mxfp4_20261109.md)进一步发现，
相同 PyTorch 表达式 `amax / 6` 在 CUDA 与 CPU 上可能相差1 ULP；本轮真实BF16输入
使2/2048个值跨过E2M1舍入中点。Triton `tl.div_rn` 与既定CPU参考的外层scale和
QDQ结果完全一致，而CUDA参考的外层scale有3组不同。对此只修正验证参考：量化在CPU
按已确定的FP32除法边界计算，GEMM参考仍独立；不放宽编码一致性、不改生产算子。
两候选随后在真实TP4、tokens=1/256/8192下完整MoE及输出SUM参考NMSE均为0。
此结论限于本次实现及输入；不能概括为所有CPU/GPU除法都不同或局部验证证明下游收益。
