"""Summarize the frozen projection comparisons without selecting on S1K."""
import json
from statistics import mean

from .joint_metrics import BOOTSTRAP_SEED, aggregate, paired


STAGES = {"screen": "WikiText-2 策略及 η 初筛", "transfer": "WikiText-2 跨层复核",
          "all": "WikiText-2 全部测量层", "s1k": "S1K 首层复核"}
FORMATS = {"hif4": ("HiF4", "H64", "RegH"), "mxfp4": ("MXFP4", "H32", "MixH")}


def _label(target, method):
    name, eta = method.split("@")
    _, walsh, fixed = FORMATS[target]
    if name in ("walsh", "fixed"):
        label = walsh if name == "walsh" else fixed
    else:
        base = name.removeprefix("matched_")
        label = {"single": "单翻转", "double": "停滞试双翻转", "random": "随机"}[base[:-1]]
        label += f" {base[-1]}g"
        if name.startswith("matched_"):
            label = f"同次数随机（{label}）"
    return f"{label} · {eta}"


def _summarize(methods, decision):
    results, comparisons = {}, {}
    for method, rows in methods.items():
        report = aggregate(rows)
        for key in ("count", "accepted_steps", "flips", "score", "paired_loss", "penalty", "delta_norm"):
            report[key] = mean(r[key] for r in rows)
        report["peak_bytes"] = max(r["peak_bytes"] for r in rows)
        report["reconstruction"] = report["score"] - report["penalty"]
        report["gain"] = report["paired_loss"] - report["score"]
        results[method] = report
        name, eta = method.split("@")
        if name in ("walsh", "fixed"):
            continue
        refs = [f"walsh@{eta}", f"fixed@{eta}"]
        if method == decision["chosen"]:
            refs.extend([decision["walsh"], decision["fixed"]])
        if name.startswith("matched_"):
            refs.append(method.removeprefix("matched_"))
        comparisons[method] = {ref: paired(rows, methods[ref]) for ref in dict.fromkeys(refs)
                               if ref in methods}
    return dict(methods=results, paired=comparisons)


def _verdict(sections, target, decision):
    chosen = decision["chosen"]
    refs = (decision["walsh"], decision["fixed"])
    layers = sections["transfer"][target]["paired"][chosen]
    texts = sections["s1k"][target]["paired"][chosen]
    if any(layers[b]["layers"] != 20 or texts[b]["sequences"] != 32 for b in refs):
        raise ValueError(f"Incomplete transfer or S1K coverage for {target}")
    transfer = all(layers[b]["wins"] >= 11 and layers[b]["delta"] < 0 for b in refs)
    s1k = all(texts[b]["delta"] < 0 for b in refs)
    return dict(transfer=transfer, s1k=s1k, recommend=transfer and s1k,
                s1k_includes_zero=any(texts[b]["low"] <= 0 <= texts[b]["high"] for b in refs),
                exploratory=decision["reused_transfer"])


def _stage_lines(target, stage, result, decision):
    stats = result["methods"]
    chosen = decision["chosen"]
    lines = [f"### {STAGES[stage]}", "",
             "|方法 · η|激活|连续权重|GPTQ FP32|**GPTQ BF16**|Q|K|V|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method, r in stats.items():
        qkv = "|".join(f"{v:.6f}" for v in r["qkv"])
        lines.append(f"|{_label(target, method)}|{r['activation']:.6f}|{r['continuous']:.6f}|"
                     f"{r['gptq']:.6f}|**{r['nmse']:.6f}**|{qkv}|")

    lines += ["", "|方法 · η|对照 · η|差值（百分点）|95% 配对区间|改善层数|",
              "|---|---|---:|---:|---:|"]
    for method, comparisons in result["paired"].items():
        for reference, r in comparisons.items():
            # The screening table compares all strategies with same-eta controls.
            # The frozen method additionally faces each independently tuned baseline.
            if method.startswith("matched_") and reference != method.removeprefix("matched_"):
                continue
            interval = f"[{r['low']:+.6f}, {r['high']:+.6f}]"
            if r["low"] <= 0 <= r["high"]:
                interval += " 含零"
            lines.append(f"|{_label(target, method)}|{_label(target, reference)}|{r['delta']:+.6f}|"
                         f"{interval}|{r['wins']}/{r['layers']}|")
    if stage != "all":
        lines += ["", "|方法 · η|评分次数|接受次数|负号数|搜索秒|拟合秒|GPTQ 秒|峰值 GiB|种子 NMSE 范围|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method, r in stats.items():
            seeds = r["seed_nmse"]
            spread = f"{min(seeds):.6f}–{max(seeds):.6f}" if len(seeds) > 1 else "—"
            lines.append(f"|{_label(target, method)}|{r['count']:.1f}|{r['accepted_steps']:.2f}|"
                         f"{r['flips']:.1f}|{r['search_seconds']:.3f}|{r['fit_seconds']:.3f}|"
                         f"{r['gptq_seconds']:.3f}|{r['peak_bytes'] / 2**30:.2f}|{spread}|")
    if stage == "all":
        methods = [decision["walsh"], decision["fixed"], chosen]
        lines += ["", "|层|" + "|".join(_label(target, key) for key in methods) + "|",
                  "|---:|---:|---:|---:|"]
        for layer in sorted(stats[chosen]["layers"], key=int):
            scores = "|".join(f"{stats[key]['layers'][layer]:.6f}" for key in methods)
            lines.append(f"|{layer}|{scores}|")
    return lines + [""]


def _markdown(summary):
    short = summary["qualification"]
    title = "流程短测" if short else "联合旋转搜索与投影复核"
    lines = [f"# Qwen3-30B-A3B · UnPair {title}", ""]
    if short:
        lines += ["**本次只检验流程。短测的层数、样本及预算仅用于运行验证，不参与算法选型。**", ""]
    else:
        lines += ["## 是否值得进入整网验证", "",
                  "对两个入选固定基线，分别要求跨层复核的合并误差更低且至少 11/20 层改善，"
                  "并要求 S1K 的合并误差更低。该判断只适用于投影实验。", ""]
        for target, verdict in summary["verdicts"].items():
            outcome = "建议进入整网验证" if verdict["recommend"] else "暂缓整网验证"
            search = _label(target, summary["decisions"][target]["chosen"])
            checks = "，".join(name + ("通过" if verdict[key] else "未通过")
                               for key, name in (("transfer", "跨层复核"), ("s1k", "S1K 复核")))
            lines.append(f"- **{FORMATS[target][0]} {outcome}**。{search}，{checks}。")
            if verdict["s1k_includes_zero"]:
                lines[-1] += " S1K 至少一组差值区间含零，改善方向仍有不确定性。"
            if verdict["exploratory"]:
                lines[-1] += " 20 层结果曾触发调参，重测结果仅作探索性复核。"
        lines += ["", "WikiText-2 前 24 段校准，后 8 段开发验证。第 0、7、15、23 层用于选型，"
                  "其余 20 层共享相同文本。全 24 层含初筛层。S1K 冻结策略后在首层用 128 条重新校准，"
                  "32 条留出只用于复核。", ""]
    lines += ["## 读表说明", "",
              "所有方案都做分块 UnPair，GPTQ 使用量化后的激活 A，阻尼固定为 0.01。方法名末尾为补偿系数 η。"
              "搜索从标准 H 开始，g 为组宽，HiF4 取 64，MXFP4 取 32。预算不含初始解。"
              "同次数随机使用对应搜索实际消耗的候选数。", "",
              "各项误差为 NMSE（%），越低越好。按序列对种子误差平方和取均值，再合并层、文本和投影的分子分母。"
              "主指标与 Q、K、V 分项均用 GPTQ 后 BF16 点积。连续权重及 GPTQ FP32 使用 FP32 点积。"
              "耗时和次数取每层每种子平均，显存取峰值。", "",
              f"差值为方法减对照，负值表示改善。固定种子 {BOOTSTRAP_SEED}，按完整序列配对重采样 10,000 次。"
              "区间仅反映文本抽样波动，含零时差异方向不确定。校准分数、重建项、正则项和逐层结果见"
              " [汇总 JSON](summary.json)。", ""]
    for target, decision in summary["decisions"].items():
        controls = "、".join(_label(target, decision[key]) for key in ("walsh", "fixed"))
        mode = "已触发 η 补测" if decision["tuned"] else "沿用默认 η"
        lines += [f"## {FORMATS[target][0]}", "",
                  f"{mode}。复核方案为 {_label(target, decision['chosen'])}，固定对照为 {controls}。", ""]
        for stage, results in summary["sections"].items():
            if target in results:
                lines += _stage_lines(target, stage, results[target], decision)
    return "\n".join(lines)


def write_report(root, sections, decisions, qualification=False):
    """Write a Markdown report and JSON containing all numeric comparisons."""
    results = {stage: {target: _summarize(methods, decisions[target])
                       for target, methods in targets.items()}
               for stage, targets in sections.items()}
    verdicts = {} if qualification else {target: _verdict(results, target, choice)
                                         for target, choice in decisions.items()}
    summary = dict(qualification=qualification, decisions=decisions, sections=results, verdicts=verdicts)
    report = _markdown(summary)
    data = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    with (root / "summary.json").open("x", encoding="utf-8") as output:
        output.write(data + "\n")
    with (root / "REPORT.md").open("x", encoding="utf-8") as output:
        output.write(report)
    return summary
