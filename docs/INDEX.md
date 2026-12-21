# HiF4_Sp 自有文档索引

由 `python tools/docs.py index` 自动生成，请勿手工维护。返回 [文档入口](README.md)。

按用途列出当前工作区的自有文档（含忽略的结果文件）；不搬动实验目录，不包含第三方文档、缓存和模型数据。
方案、历史状态及运行证据的出现不代表当前已完成或获准执行。

共 157 份正文或导航文件；本索引不计入自身。

## 指南与协作规则（57）

| 文档 | 路径 |
| --- | --- |
| [UnPair 论文对话记录](../ACL/ACL-CHAT.md) | `ACL/ACL-CHAT.md` |
| [ACL 论文协作规范](../ACL/AGENTS.md) | `ACL/AGENTS.md` |
| [UnPair: Rethinking Paired Rotations for FP4 Format Conversion](../ACL/README.md) | `ACL/README.md` |
| [ACL 中文初稿自审记录](../ACL/REVIEW.md) | `ACL/REVIEW.md` |
| [ACL 中文稿回读与自审清单](../ACL/WRITING_STANDARD.md) | `ACL/WRITING_STANDARD.md` |
| [初稿的数据来源与解释范围](../ACL/data/README.md) | `ACL/data/README.md` |
| [FP4 格式转换实验汇总与 ACL 论文用数索引](../ACL/data/legacy_results.md) | `ACL/data/legacy_results.md` |
| [UnPair 实验规划](../ACL/experiments/plan.md) | `ACL/experiments/plan.md` |
| [两套可以直接替换 R32 的固定变换](../ACL/experiments/r32_fixed/README.md) | `ACL/experiments/r32_fixed/README.md` |
| [RegH 是否值得替换](../ACL/experiments/regh_fixed/README.md) | `ACL/experiments/regh_fixed/README.md` |
| [UnPair 旋转与权重补偿联合求解实现指南](../ACL/experiments/unpair_joint_rotation.md) | `ACL/experiments/unpair_joint_rotation.md` |
| [UnPair: Rethinking Paired Rotations for FP4 Format Conversion](../ACL/outline.md) | `ACL/outline.md` |
| [工作约定](../AGENTS.md) | `AGENTS.md` |
| [HiFloat4](../HiFloat4/README.md) | `HiFloat4/README.md` |
| [HiF4 层级 Scale 与阶段阈值优化实验](../HiFloat4/hif4_scale_threshold_optimization/README.md) | `HiFloat4/hif4_scale_threshold_optimization/README.md` |
| [HiF4_Sp：NVFP4 格式转换与 GPU 验证](../README.md) | `README.md` |
| [文档管理规范](MANAGEMENT.md) | `docs/MANAGEMENT.md` |
| [FP4 格式转换论文大纲](guides/fp4_paper_outline.md) | `docs/guides/fp4_paper_outline.md` |
| [GPU 评测与量化命令参考](guides/gpu_commands.md) | `docs/guides/gpu_commands.md` |
| [HiF4 GPU 量化流程说明](guides/hif4_gpu_quant_flow.md) | `docs/guides/hif4_gpu_quant_flow.md` |
| [环境安装文档](guides/install.md) | `docs/guides/install.md` |
| [MiniMax-M3.1-Flash 文本推理回移](guides/minimax_m3.md) | `docs/guides/minimax_m3.md` |
| [MiniMax NVFP4 → MXFP4 权重与激活对比](guides/minimax_mxfp4.md) | `docs/guides/minimax_mxfp4.md` |
| [仓库目录与文件归属](guides/repository_layout.md) | `docs/guides/repository_layout.md` |
| [NVFP4 → HiF4 / MXFP4 转换工程](../fp4_convert/README.md) | `fp4_convert/README.md` |
| [NVFP4 → HiF4 / MXFP4 实验导航](../fp4_convert/experiments/README.md) | `fp4_convert/experiments/README.md` |
| [matrix_norm HiF4 上的 Ban](../fp4_convert/experiments/ban/README.md) | `fp4_convert/experiments/ban/README.md` |
| [自生成轨迹重新校准 Ban](../fp4_convert/experiments/ban_trace_calibration/README.md) | `fp4_convert/experiments/ban_trace_calibration/README.md` |
| [Native NVFP4 → HiF4 逐层重建框架](../fp4_convert/experiments/e2e_diag_reconstruction/README.md) | `fp4_convert/experiments/e2e_diag_reconstruction/README.md` |
| [单层 KL 方向复用实验](../fp4_convert/experiments/kl_direction_reuse/README.md) | `fp4_convert/experiments/kl_direction_reuse/README.md` |
| [Qwen3-30B-A3B NVFP4→HiF4 长轨迹稳定性诊断](../fp4_convert/experiments/long_trajectory_stability/README.md) | `fp4_convert/experiments/long_trajectory_stability/README.md` |
| [H-only 解析更新与 CPU Linear 验证](../fp4_convert/experiments/matrix_only_analytic/README.md) | `fp4_convert/experiments/matrix_only_analytic/README.md` |
| [非等价变换重建：独立实验](../fp4_convert/experiments/non_equivalent_reconstruction/README.md) | `fp4_convert/experiments/non_equivalent_reconstruction/README.md` |
| [Qwen 的 norm 融合与在线旋转六任务消融](../fp4_convert/experiments/norm_fusion/README.md) | `fp4_convert/experiments/norm_fusion/README.md` |
| [四种格式转换基线](../fp4_convert/experiments/paper_baselines/README.md) | `fp4_convert/experiments/paper_baselines/README.md` |
| [Progressive error cancellation](../fp4_convert/experiments/progressive_error_cancellation/README.md) | `fp4_convert/experiments/progressive_error_cancellation/README.md` |
| [Qwen3-235B matrix_norm 转换与四任务对照](../fp4_convert/experiments/qwen3_235b_matrix_norm/README.md) | `fp4_convert/experiments/qwen3_235b_matrix_norm/README.md` |
| [八候选 GPQA：仅替换 AISBench prompt](../fp4_convert/experiments/qwen3_aisbench_gpqa/README.md) | `fp4_convert/experiments/qwen3_aisbench_gpqa/README.md` |
| [G512 与 UOS 的 TP2 并行及 KV 容量验证](../fp4_convert/experiments/qwen3_gpqa_tp2_budget/README.md) | `fp4_convert/experiments/qwen3_gpqa_tp2_budget/README.md` |
| [Qwen3-30B-A3B routed-expert MXFP4](../fp4_convert/experiments/qwen3_mxfp4/README.md) | `fp4_convert/experiments/qwen3_mxfp4/README.md` |
| [原生 NVFP4／直接 MXFP4：AISBench prompt 下游对照](../fp4_convert/experiments/qwen3_mxfp4_baseline_eval/README.md) | `fp4_convert/experiments/qwen3_mxfp4_baseline_eval/README.md` |
| [四组组合：LCB／MMLU-Pro 五次平均](../fp4_convert/experiments/qwen3_mxfp4_combination_eval/README.md) | `fp4_convert/experiments/qwen3_mxfp4_combination_eval/README.md` |
| [Qwen3 路由专家组合实验](../fp4_convert/experiments/qwen3_mxfp4_combinations/README.md) | `fp4_convert/experiments/qwen3_mxfp4_combinations/README.md` |
| [Qwen3 路由专家二级 scale MXFP4](../fp4_convert/experiments/qwen3_mxfp4_dualscale/README.md) | `fp4_convert/experiments/qwen3_mxfp4_dualscale/README.md` |
| [G512 的隔离 TP2 评测](../fp4_convert/experiments/qwen3_mxfp4_dualscale_tp2/README.md) | `fp4_convert/experiments/qwen3_mxfp4_dualscale_tp2/README.md` |
| [Qwen3 MXFP4：regular R16 扩展到 32 维](../fp4_convert/experiments/qwen3_mxfp4_r16x2/README.md) | `fp4_convert/experiments/qwen3_mxfp4_r16x2/README.md` |
| [H32 与 R16 扩展 R32：四任务下游对照](../fp4_convert/experiments/qwen3_mxfp4_rotation_eval/README.md) | `fp4_convert/experiments/qwen3_mxfp4_rotation_eval/README.md` |
| [Qwen3 路由专家 UOS c7.25](../fp4_convert/experiments/qwen3_mxfp4_uos/README.md) | `fp4_convert/experiments/qwen3_mxfp4_uos/README.md` |
| [校准轨迹与 Router 对齐实验](../fp4_convert/experiments/reasoning_trace_calibration/README.md) | `fp4_convert/experiments/reasoning_trace_calibration/README.md` |
| [原 B 的完整 KL 与硬 CE 对照](../fp4_convert/experiments/reasoning_trace_full_kl_ce/README.md) | `fp4_convert/experiments/reasoning_trace_full_kl_ce/README.md` |
| [完整 KL / 硬 CE 的 TP2 并行评测接续](../fp4_convert/experiments/reasoning_trace_full_kl_ce_parallel/README.md) | `fp4_convert/experiments/reasoning_trace_full_kl_ce_parallel/README.md` |
| [B 末层与输出端词表蒸馏](../fp4_convert/experiments/reasoning_trace_last_head/README.md) | `fp4_convert/experiments/reasoning_trace_last_head/README.md` |
| [B 的 BF16 Router 对齐](../fp4_convert/experiments/reasoning_trace_router_bf16/README.md) | `fp4_convert/experiments/reasoning_trace_router_bf16/README.md` |
| [两个发布模型的六任务 scale 对照](../fp4_convert/experiments/table3/README.md) | `fp4_convert/experiments/table3/README.md` |
| [格式转换章节补充实验](../fp4_convert/experiments/thesis_format_conversion_supplement/README.md) | `fp4_convert/experiments/thesis_format_conversion_supplement/README.md` |
| [手动 GPU 评测配置](../scripts/eval/README.md) | `scripts/eval/README.md` |
| [Qwen3-30B-A3B 官方 BF16 GPQA](../tools/qwen3_bf16_gpqa/README.md) | `tools/qwen3_bf16_gpqa/README.md` |

## 可复用经验（5）

| 文档 | 路径 |
| --- | --- |
| [评测协议与真实执行路径](experience/lessons/evaluation_evidence.md) | `docs/experience/lessons/evaluation_evidence.md` |
| [fake quant 与实际低比特执行](experience/lessons/fake_quant_boundaries.md) | `docs/experience/lessons/fake_quant_boundaries.md` |
| [大模型迁移的训练执行验证](experience/lessons/model_transfer_execution.md) | `docs/experience/lessons/model_transfer_execution.md` |
| [vLLM 构建与 torch ABI](experience/lessons/vllm_build.md) | `docs/experience/lessons/vllm_build.md` |
| [目录归档与活动实验保护](experience/lessons/workspace_protection.md) | `docs/experience/lessons/workspace_protection.md` |

## 实验与维护记录（18）

| 文档 | 路径 |
| --- | --- |
| [HiF4 S0/e8/e4 阈值优化实验记录](../HiFloat4/hif4_scale_threshold_optimization/experiments/EXPERIMENT_REPORT.md) | `HiFloat4/hif4_scale_threshold_optimization/experiments/EXPERIMENT_REPORT.md` |
| [全仓库实验结果总账（2026-11-20）](experience/records/all_experiment_results_20261120.md) | `docs/experience/records/all_experiment_results_20261120.md` |
| [2026-10-23：matrix_norm HiF4 的 Ban 接入与短测](experience/records/ban_matrix_norm_20261023.md) | `docs/experience/records/ban_matrix_norm_20261023.md` |
| [2026-10-28：自生成轨迹重新校准 Ban](experience/records/ban_trace_calibration_20261028.md) | `docs/experience/records/ban_trace_calibration_20261028.md` |
| [2026-11-19 四模型格式转换基线环境验证](experience/records/fp4_paper_baselines_20261119.md) | `docs/experience/records/fp4_paper_baselines_20261119.md` |
| [两个小模型的单项方法准备与运行](experience/records/fp4_single_methods_20261120.md) | `docs/experience/records/fp4_single_methods_20261120.md` |
| [HiF4 vLLM Fake Activation Quantization Log](experience/records/implementation/hif4_vllm_fake_act_quant.md) | `docs/experience/records/implementation/hif4_vllm_fake_act_quant.md` |
| [NVFP4 vLLM Fake Activation Quantization Log](experience/records/implementation/nvfp4_vllm_fake_act_quant.md) | `docs/experience/records/implementation/nvfp4_vllm_fake_act_quant.md` |
| [Experiment cleanup record — 2026-09-20](experience/records/maintenance/2026-09-20-experiment-cleanup.md) | `docs/experience/records/maintenance/2026-09-20-experiment-cleanup.md` |
| [历史无用数据清理记录（2026-09-24）](experience/records/maintenance/2026-09-24-history-cleanup.md) | `docs/experience/records/maintenance/2026-09-24-history-cleanup.md` |
| [2026-11-18 仓库用途、Git 收录与目录盘点](experience/records/maintenance/2026-11-18-repository-organization.md) | `docs/experience/records/maintenance/2026-11-18-repository-organization.md` |
| [2026-11-04：matrix_norm短程转换五任务结果](experience/records/matrix_norm_efficiency_20261104.md) | `docs/experience/records/matrix_norm_efficiency_20261104.md` |
| [H-only 闭式代理的 CPU 单 Linear 验证（2026-11-05）](experience/records/matrix_only_analytic_20261105.md) | `docs/experience/records/matrix_only_analytic_20261105.md` |
| [Qwen3-30B-A3B 原生 NVFP4 GPQA 基线（2026-11-09）](experience/records/nvfp4_gpqa_20261109.md) | `docs/experience/records/nvfp4_gpqa_20261109.md` |
| [2026-10-26：235B matrix_norm 实现与资源阻塞](experience/records/qwen3_235b_matrix_norm_20261026.md) | `docs/experience/records/qwen3_235b_matrix_norm_20261026.md` |
| [Qwen3-30B-A3B 官方 BF16 GPQA 顺序三轮（2026-11-11）](experience/records/qwen3_bf16_gpqa_20261111.md) | `docs/experience/records/qwen3_bf16_gpqa_20261111.md` |
| [Qwen3-30B-A3B 路由专家 MXFP4 直接转换与 RegH 对照（2026-11-09）](experience/records/qwen3_mxfp4_20261109.md) | `docs/experience/records/qwen3_mxfp4_20261109.md` |
| [2026-11-16：格式转换补充实验实施](experience/records/thesis_format_conversion_20261116.md) | `docs/experience/records/thesis_format_conversion_20261116.md` |

## 方案与历史（53）

| 文档 | 路径 |
| --- | --- |
| [vLLM NVFP4 Emulation torch.compile / CUDA Graph 支持设计](../NVFP4/plans/2026-08-21-vllm-nvfp4-emulation-cudagraph-design-cn.md) | `NVFP4/plans/2026-08-21-vllm-nvfp4-emulation-cudagraph-design-cn.md` |
| [vLLM NVFP4 Emulation torch.compile / CUDA Graph Support Implementation Plan](../NVFP4/plans/2026-08-21-vllm-nvfp4-emulation-cudagraph-plan-cn.md) | `NVFP4/plans/2026-08-21-vllm-nvfp4-emulation-cudagraph-plan-cn.md` |
| [vLLM v0.27.0 NVFP4 Emulation 局部回移设计说明](../NVFP4/plans/2026-08-21-vllm-v027-nvfp4-emulation-backport-design-cn.md) | `NVFP4/plans/2026-08-21-vllm-v027-nvfp4-emulation-backport-design-cn.md` |
| [vLLM v0.27.0 NVFP4 Dense + MoE Emulation 局部回移实施计划](../NVFP4/plans/2026-08-21-vllm-v027-nvfp4-emulation-backport-plan-cn.md) | `NVFP4/plans/2026-08-21-vllm-v027-nvfp4-emulation-backport-plan-cn.md` |
| [NVFP4 转 HiF4 与 MXFP4 的论文主实验](../Native_NVFP4_HiF4_Linear_Puncture/plans/2026-11-19-fp4-paper-experiments-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/2026-11-19-fp4-paper-experiments-cn.md` |
| [论文附录表 14–21 待补实验（2026-11-28 更新）](../Native_NVFP4_HiF4_Linear_Puncture/plans/2026-11-26-fp4-appendix-14-21-prompt.txt) | `Native_NVFP4_HiF4_Linear_Puncture/plans/2026-11-26-fp4-appendix-14-21-prompt.txt` |
| [Qwen3-30B-A3B 原生 NVFP4 → HiF4 MoE E2E DIAG/RegH 消融实验计划（不使用 Teacher-CoT）](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-21-qwen3-30b-a3b-native-nvfp4-to-hif4-moe-e2e-ablation-no-teacher-cot-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-21-qwen3-30b-a3b-native-nvfp4-to-hif4-moe-e2e-ablation-no-teacher-cot-plan-cn.md` |
| [Qwen3-30B-A3B Native NVFP4 → HiF4：Task 14+ 重构后正式实验重规划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-25-qwen3-30b-a3b-native-nvfp4-to-hif4-moe-task14-plus-refactor-replan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-25-qwen3-30b-a3b-native-nvfp4-to-hif4-moe-task14-plus-refactor-replan-cn.md` |
| [Qwen3-30B-A3B HiF4 E2–E7 vLLM Runtime Kernel 设计](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-28-vllm-hif4-e2-e7-runtime-kernel-design-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-28-vllm-hif4-e2-e7-runtime-kernel-design-cn.md` |
| [E0 vLLM TP2 ↔ semantic NVFP4 parity 定位计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-31-e0-vllm-semantic-parity-triage-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-31-e0-vllm-semantic-parity-triage-cn.md` |
| [Qwen3-30B-A3B NVFP4→HiF4 长轨迹稳定性诊断实验执行计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-31-qwen3-30b-hif4-long-trajectory-stability-diagnostic-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-08-31-qwen3-30b-hif4-long-trajectory-stability-diagnostic-plan-cn.md` |
| [E0 NVFP4 Frozen-Input Operator Parity 诊断计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-e0-nvfp4-operator-parity-frozen-input-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-e0-nvfp4-operator-parity-frozen-input-plan-cn.md` |
| [长轨迹诊断：Fused-MoE Semantic 对齐计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-long-trajectory-fused-moe-semantic-alignment-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-long-trajectory-fused-moe-semantic-alignment-cn.md` |
| [长轨迹诊断：先对齐 vLLM 残差 / RMSNorm / RoPE，再进入 TP2 adapter](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-long-trajectory-vllm-residual-semantic-alignment-before-tp2-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-long-trajectory-vllm-residual-semantic-alignment-before-tp2-cn.md` |
| [Qwen3-30B-A3B NVFP4→HiF4 格式转换误差累计与 LiveCodeBench 推理轨迹因果诊断计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-qwen3-30b-hif4-format-conversion-error-accumulation-livecodebench-causal-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-qwen3-30b-hif4-format-conversion-error-accumulation-livecodebench-causal-plan-cn.md` |
| [Qwen3-30B-A3B NVFP4→HiF4 长轨迹失稳：真实 vLLM Hook 重构与完整验证计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-qwen3-30b-hif4-long-trajectory-real-vllm-hook-replan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-01-qwen3-30b-hif4-long-trajectory-real-vllm-hook-replan-cn.md` |
| [Qwen3-30B-A3B NVFP4→HiF4 格式转换精度损失机制：LiveCodeBench 真实 vLLM 端到端 Go 执行计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-07-qwen3-30b-hif4-lcb-format-conversion-mechanism-go-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-07-qwen3-30b-hif4-lcb-format-conversion-mechanism-go-plan-cn.md` |
| [Qwen3-30B-A3B NVFP4→HiF4 误差定位后续实验重计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-08-qwen3-30b-hif4-error-localization-replan-after-lcb-prompt-audit-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-08-qwen3-30b-hif4-error-localization-replan-after-lcb-prompt-audit-cn.md` |
| [Qwen3-30B-A3B NVFP4→HiF4 模型内部误差累计机制完整实验计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-09-qwen3-30b-hif4-internal-error-accumulation-mechanism-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-09-09-qwen3-30b-hif4-internal-error-accumulation-mechanism-plan-cn.md` |
| [格式转换章节补充实验计划：Qwen3-30B-A3B NVFP4 → HiF4](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-11-16-thesis-format-conversion-supplement-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-11-16-thesis-format-conversion-supplement-plan-cn.md` |
| [Qwen3-30B-A3B 全量直接转为 MXFP4 的精度补测](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-11-19-qwen3-30b-a3b-full-mxfp4-direct-loss-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/2026-11-19-qwen3-30b-a3b-full-mxfp4-direct-loss-plan-cn.md` |
| [Qwen3-30B-A3B 当前实验计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/README.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_30b_a3b/README.md` |
| [Qwen3-8B 原生 NVFP4 QAT → HiF4 Linear 穿刺实验 Implementation Plan](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-12-qwen3-8b-native-nvfp4-to-hif4-linear-puncture-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-12-qwen3-8b-native-nvfp4-to-hif4-linear-puncture-plan-cn.md` |
| [HiF4 4维 Hadamard 块旋转实验计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-13-hif4-h4-block-rotation-activation-experiment-plan.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-13-hif4-h4-block-rotation-activation-experiment-plan.md` |
| [NVFP4→HiF4 理论均权最优网格缩放：真实捕获激活验证 Implementation Plan](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-13-theoretical-grid-scale-activation-validation-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-13-theoretical-grid-scale-activation-validation-plan-cn.md` |
| [Qwen3-8B 原生 NVFP4 → HiF4 逐层 DIAG/RegH 端到端重建 Implementation Plan](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-17-qwen3-8b-native-nvfp4-to-hif4-e2e-diag-r64-layerwise-reconstruction-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-17-qwen3-8b-native-nvfp4-to-hif4-e2e-diag-r64-layerwise-reconstruction-plan-cn.md` |
| [Qwen3-8B Native NVFP4→HiF4 E2E DIAG/RegH 消融实验执行计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-18-qwen3-8b-native-nvfp4-to-hif4-e2e-ablation-experiment-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-18-qwen3-8b-native-nvfp4-to-hif4-e2e-ablation-experiment-plan-cn.md` |
| [Qwen3-8B Native NVFP4→HiF4 E2E 消融实验计划（暂不使用 Teacher-CoT）](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-18-qwen3-8b-native-nvfp4-to-hif4-e2e-ablation-no-teacher-cot-plan-cn.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/2026-08-18-qwen3-8b-native-nvfp4-to-hif4-e2e-ablation-no-teacher-cot-plan-cn.md` |
| [Qwen3-8B QAT 历史实验计划](../Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/README.md) | `Native_NVFP4_HiF4_Linear_Puncture/plans/qwen3_8b_qat/README.md` |
| [归档入口](../archive/README.md) | `archive/README.md` |
| [Legacy archive](../archive/legacy/README.md) | `archive/legacy/README.md` |
| [Qwen3-8B QAT：激活 3D 可视化历史实验](../archive/legacy/native_qwen3_8b/activation_3d_viz/README.md) | `archive/legacy/native_qwen3_8b/activation_3d_viz/README.md` |
| [Qwen3-8B QAT：梯度 DIAG / H4 / RegH 历史实验](../archive/legacy/native_qwen3_8b/diag_gradient/README.md) | `archive/legacy/native_qwen3_8b/diag_gradient/README.md` |
| [HiF4 可学习缩放、H4 与 RegH 层级旋转实验结果汇总](../archive/legacy/native_qwen3_8b/diag_gradient/RESULTS_SUMMARY_2026-08-17.md) | `archive/legacy/native_qwen3_8b/diag_gradient/RESULTS_SUMMARY_2026-08-17.md` |
| [HiF4 4维 Hadamard 块旋转实验计划](../archive/legacy/native_qwen3_8b/h4_block_rotation/PLAN.md) | `archive/legacy/native_qwen3_8b/h4_block_rotation/PLAN.md` |
| [Qwen3-8B QAT：H4 4维 Hadamard 块旋转历史实验](../archive/legacy/native_qwen3_8b/h4_block_rotation/README.md) | `archive/legacy/native_qwen3_8b/h4_block_rotation/README.md` |
| [非 GPU 主线的参考实现](../archive/reference/README.md) | `archive/reference/README.md` |
| [vLLM 0.17.0 Editable 源码编译安装指南](experience/history/environment/vllm_0_17_source_build_guide.md) | `docs/experience/history/environment/vllm_0_17_source_build_guide.md` |
| [vLLM 安装踩坑与备选方案](experience/history/environment/vllm_install_notes.md) | `docs/experience/history/environment/vllm_install_notes.md` |
| [Native NVFP4 → HiF4 Linear Puncture](../fp4_convert/README_QWEN3_8B_QAT_LEGACY.md) | `fp4_convert/README_QWEN3_8B_QAT_LEGACY.md` |
| [NVFP4 → HiF4 下游精度恢复](../fp4_convert/experiments/downstream_accuracy_recovery/PLAN.md) | `fp4_convert/experiments/downstream_accuracy_recovery/PLAN.md` |
| [KL 方向复用实验重启方案](../fp4_convert/experiments/kl_direction_reuse/PLAN_v2.md) | `fp4_convert/experiments/kl_direction_reuse/PLAN_v2.md` |
| [KL 方向指引端到端下游验证计划](../fp4_convert/experiments/kl_direction_reuse_downstream/PLAN.md) | `fp4_convert/experiments/kl_direction_reuse_downstream/PLAN.md` |
| [matrix_norm 高效、高保真转换](../fp4_convert/experiments/matrix_norm_efficiency/PLAN.md) | `fp4_convert/experiments/matrix_norm_efficiency/PLAN.md` |
| [Qwen3-30B-A3B 模块设计消融](../fp4_convert/experiments/module_design_ablation/PLAN.md) | `fp4_convert/experiments/module_design_ablation/PLAN.md` |
| [Qwen3-235B-A22B NVFP4 → HiF4 算法迁移验证](../fp4_convert/experiments/qwen3_235b_transfer/PLAN.md) | `fp4_convert/experiments/qwen3_235b_transfer/PLAN.md` |
| [Qwen3 路由专家：UOS、R16扩展R32与G512组合](../fp4_convert/experiments/qwen3_mxfp4_combinations/PLAN.md) | `fp4_convert/experiments/qwen3_mxfp4_combinations/PLAN.md` |
| [Qwen3 路由专家：G256／G512 二级 scale MXFP4 对照计划](../fp4_convert/experiments/qwen3_mxfp4_dualscale/PLAN.md) | `fp4_convert/experiments/qwen3_mxfp4_dualscale/PLAN.md` |
| [两类校准数据对比与追加 Router 对齐](../fp4_convert/experiments/reasoning_trace_calibration/PLAN.md) | `fp4_convert/experiments/reasoning_trace_calibration/PLAN.md` |
| [原 B 的完整 KL 与轨迹 next-token 硬 CE 对照](../fp4_convert/experiments/reasoning_trace_full_kl_ce/PLAN.md) | `fp4_convert/experiments/reasoning_trace_full_kl_ce/PLAN.md` |
| [B 最后一层与输出端的词表 Top-mass KL 蒸馏](../fp4_convert/experiments/reasoning_trace_last_head/PLAN.md) | `fp4_convert/experiments/reasoning_trace_last_head/PLAN.md` |
| [B 模型追加 BF16 Router 校准](../fp4_convert/experiments/reasoning_trace_router_bf16/PLAN.md) | `fp4_convert/experiments/reasoning_trace_router_bf16/PLAN.md` |
| [残差分支 LoRA 补偿实验大纲](../fp4_convert/experiments/residual_lora_compensation/PLAN.md) | `fp4_convert/experiments/residual_lora_compensation/PLAN.md` |

## 原位运行证据与生成报告（13）

| 文档 | 路径 |
| --- | --- |
| [NVFP4 emulation 与 native_nvfp4_linear 算子差异核查](../NVFP4/reports/operator_flow_audit_20261110T092657Z/REPORT.md) | `NVFP4/reports/operator_flow_audit_20261110T092657Z/REPORT.md` |
| [exit_code.txt](../NVFP4/reports/operator_flow_audit_20261110T092657Z/exit_code.txt) | `NVFP4/reports/operator_flow_audit_20261110T092657Z/exit_code.txt` |
| [native_exit_code.txt](../NVFP4/reports/operator_flow_audit_20261110T092657Z/native_exit_code.txt) | `NVFP4/reports/operator_flow_audit_20261110T092657Z/native_exit_code.txt` |
| [qdq_exit_code.txt](../NVFP4/reports/operator_flow_audit_20261110T092657Z/qdq_exit_code.txt) | `NVFP4/reports/operator_flow_audit_20261110T092657Z/qdq_exit_code.txt` |
| [vLLM v0.27.0 NVFP4 Emulation Backport — Final Acceptance](../NVFP4/reports/vllm_v027_nvfp4_backport/final_acceptance.md) | `NVFP4/reports/vllm_v027_nvfp4_backport/final_acceptance.md` |
| [Qwen3-30B-A3B-NVFP4 MMLU-Pro 300 (Task 12)](../NVFP4/reports/vllm_v027_nvfp4_backport/qwen3_30b_accuracy.md) | `NVFP4/reports/vllm_v027_nvfp4_backport/qwen3_30b_accuracy.md` |
| [Qwen3-30B-A3B-NVFP4 Preflight (Task 9)](../NVFP4/reports/vllm_v027_nvfp4_backport/qwen3_30b_preflight.md) | `NVFP4/reports/vllm_v027_nvfp4_backport/qwen3_30b_preflight.md` |
| [Qwen3-30B-A3B-NVFP4 Puncture (Task 10)](../NVFP4/reports/vllm_v027_nvfp4_backport/qwen3_30b_puncture.md) | `NVFP4/reports/vllm_v027_nvfp4_backport/qwen3_30b_puncture.md` |
| [Qwen3-30B-A3B-NVFP4 Smoke (Task 11)](../NVFP4/reports/vllm_v027_nvfp4_backport/qwen3_30b_smoke.md) | `NVFP4/reports/vllm_v027_nvfp4_backport/qwen3_30b_smoke.md` |
| [vLLM v0.27.0 NVFP4 Emulation Backport Inventory](../NVFP4/reports/vllm_v027_nvfp4_backport/upstream_inventory.md) | `NVFP4/reports/vllm_v027_nvfp4_backport/upstream_inventory.md` |
| [command.txt](../Native_NVFP4_HiF4_Linear_Puncture/results/unpair/c2_q30_20261218/command.txt) | `Native_NVFP4_HiF4_Linear_Puncture/results/unpair/c2_q30_20261218/command.txt` |
| [version.txt](../Native_NVFP4_HiF4_Linear_Puncture/results/unpair/c2_q30_20261218/version.txt) | `Native_NVFP4_HiF4_Linear_Puncture/results/unpair/c2_q30_20261218/version.txt` |
| [q4q_h10_20261218_launch.txt](../Native_NVFP4_HiF4_Linear_Puncture/results/unpair/q4q_h10_20261218_launch.txt) | `Native_NVFP4_HiF4_Linear_Puncture/results/unpair/q4q_h10_20261218_launch.txt` |

## 工具交接记录（0）

| 文档 | 路径 |
| --- | --- |

## 导航与旧路径入口（11）

| 文档 | 路径 |
| --- | --- |
| [Experiment cleanup record — 2026-09-20](EXPERIMENT_CLEANUP_RECORD_20260920.md) | `docs/EXPERIMENT_CLEANUP_RECORD_20260920.md` |
| [HiF4_Sp 文档入口](README.md) | `docs/README.md` |
| [HiF4_Sp 经验库](experience/README.md) | `docs/experience/README.md` |
| [历史与方案入口](experience/history/README.md) | `docs/experience/history/README.md` |
| [实验与维护记录](experience/records/README.md) | `docs/experience/records/README.md` |
| [HiF4 GPU 量化流程说明](hif4_gpu_quant_flow.md) | `docs/hif4_gpu_quant_flow.md` |
| [HiF4 vLLM Fake Activation Quantization Log](hif4_vllm_fake_act_quant_log.md) | `docs/hif4_vllm_fake_act_quant_log.md` |
| [环境安装文档](install.md) | `docs/install.md` |
| [NVFP4 vLLM Fake Activation Quantization Log](nvf4_vllm_fake_act_quant_log.md) | `docs/nvf4_vllm_fake_act_quant_log.md` |
| [vLLM 0.17.0 Editable 源码编译安装指南](vllm_0_17_source_build_guide.md) | `docs/vllm_0_17_source_build_guide.md` |
| [vLLM 安装踩坑与备选方案](vllm_install_notes.md) | `docs/vllm_install_notes.md` |

## 第三方入口

- [vLLM](../3rdparty/vllm/README.md)
- [lighteval](../3rdparty/lighteval/README.md)
- [本地上游示例与参考说明](../archive/reference/README.md)
