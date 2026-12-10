import json
from collections import Counter

import pandas as pd

from .config import ROOT
from .logger import history

EXPERIMENTS = ("geometry", "deterministic", "stochastic", "transformer", "ablation")


def matches(status, runner, experiment, spec):
    return (status["experiment"] == experiment and status["profile"] == runner.profile
            and status["device"] == str(runner.device) and status["source_hash"] == runner.hash
            and status["config"] == runner.config and status["environment"] == runner.env
            and status["status"] == "complete"
            and all(status["spec"].get(key) == value for key, value in spec.items()))


def best_selection(runner, experiment, spec):
    for path, state in reversed(runner.records):
        if matches(state, runner, experiment, spec):
            frame = pd.read_csv(path / "selection.csv").dropna(subset=["score"])
            return None if frame.empty else float(frame.loc[frame["score"].idxmin(), "lr"])
    return None


def best_transformer(runner, spec):
    scored = []
    for path, state in runner.records:
        if matches(state, runner, "transformer", {**spec, "candidate": True}):
            loss = float(pd.read_csv(path / "metrics.csv")["tune_loss"].iloc[-1])
            scored.append((loss, state["spec"]["lr"]))
    return min(scored)[1] if scored else None


def read_results(profile, device, mode):
    attempts = [(path, state) for path, state in history()
                if state["profile"] == profile and state["device"] == str(device)
                and state["config"]["mode"] == mode]
    latest = {}
    for path, state in attempts:
        if (state["status"] != "complete" or state["spec"].get("phase") in {"tune", "smoke"}
                or state["spec"].get("standalone")):
            continue
        spec = {key: value for key, value in state["spec"].items() if key != "lr"}
        identity = state["experiment"], json.dumps(spec, sort_keys=True)
        latest[identity] = (path, state)

    # A figure uses one configuration, code version and environment per experiment.
    snapshots = {}
    for _, state in latest.values():
        if state["spec"].get("phase") != "budget":
            snapshots[state["experiment"]] = max(state["started"], snapshots.get(state["experiment"], ""))
    selected = {}
    for _, state in latest.values():
        if state["started"] == snapshots.get(state["experiment"]):
            selected[state["experiment"]] = (state["source_hash"], state["config"], state["environment"])

    frames = {name: [] for name in EXPERIMENTS}
    units = []
    for path, state in latest.values():
        name = state["experiment"]
        spec = state["spec"]
        snapshot = (state["source_hash"], state["config"], state["environment"])
        phase = spec.get("phase", "final")
        if phase != "budget" and selected.get(name) != snapshot:
            continue
        file = path / "metrics.csv"
        if not file.exists() or file.stat().st_size == 0:
            continue
        frame = pd.read_csv(file)
        for key, value in spec.items():
            if key not in frame:
                frame[key] = value
        frame["run_id"] = state["run_id"]
        if "phase" not in frame:
            frame["phase"] = phase
        frames[name].append(frame)
        units.append((state, frame))
    return {name: pd.concat(items, ignore_index=True) if items else pd.DataFrame()
            for name, items in frames.items()}, units, attempts


def summarize(units):
    records = []
    for state, frame in units:
        experiment = state["experiment"]
        phase = state["spec"].get("phase", "final")
        if phase == "budget":
            continue
        spec = dict(state["spec"])
        seed = spec.pop("seed")
        lr = spec.pop("lr", None)
        spec.pop("phase", None)
        if experiment == "geometry":
            groups = frame.groupby(["series", "algorithm", "measured_device", "step"])
        elif experiment == "ablation" and spec["factor"] == "precision":
            groups = frame.groupby(["shape"])
        else:
            groups = [(None, frame)]
        metrics = {
            "geometry": ("gram_error", "normalized_gram_error", "condition", "row_norm_cv",
                         "cosine", "time_seconds", "state_bytes", "numerical_rank", "spectral_norm",
                         "frobenius_norm", "nuclear_norm", "spectral_imbalance"),
            "deterministic": ("gap", "gradient_norm", "best_gradient", "average_gradient", "parameter_error",
                              "elapsed", "direction_dot", "theoretical_bound"),
            "stochastic": ("gap", "gradient_norm", "noisy_gradient_norm", "adaptive_scale", "update_norm"),
            "transformer": ("val_loss", "train_loss", "perplexity", "tokens_per_second",
                            "peak_gpu_memory", "elapsed_wall_time", "optimizer_state_bytes"),
            "ablation": ("gap", "gradient_norm", "time_seconds"),
        }[experiment]
        for _, part in groups:
            last = part.iloc[-1]
            keys = spec.copy()
            if experiment == "geometry":
                keys.update({key: last[key] for key in ("series", "algorithm", "measured_device", "step")})
            if experiment == "ablation" and spec["factor"] == "precision":
                keys["shape"] = last["shape"]
            case = json.dumps(keys, ensure_ascii=False, sort_keys=True, default=lambda value: value.item())
            base = dict(experiment=experiment, phase=phase, case=case, seed=seed, lr=lr,
                        run_id=state["run_id"], **keys)
            for metric in metrics:
                if metric in part:
                    values = part[metric].dropna()
                    if not values.empty:
                        records.append(dict(base, metric=metric, value=float(values.iloc[-1])))
            if experiment == "stochastic":
                tail = part["value"].tail(100)
                for key, value in (("tail_loss_mean", tail.mean()), ("tail_loss_std", tail.std(ddof=0))):
                    records.append(dict(base, metric=key, value=value))
            if "reached" in last:
                reached = last["reached"]
                records.append(dict(base, metric="threshold_steps", value=reached))
    return pd.DataFrame(records)


def escape_tex(value):
    replacements = {"\\": r"\textbackslash{}", "_": r"\_", "&": r"\&", "%": r"\%",
                    "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}"}
    return "".join(replacements.get(char, char) for char in str(value))


def table(frame, name, path):
    targets = {"geometry": "normalized_gram_error", "deterministic": "gap", "stochastic": "gap",
               "transformer": "val_loss", "ablation": "gap"}
    sample = frame[frame["metric"] == targets[name]].copy()
    if name == "geometry":
        sample = sample.query("series == 'orthogonalization' and condition_input == 100")
        sample = sample[sample["step"].isin([0, 5])]
        sample = sample[["shape", "algorithm", "measured_device", "n", "mean", "std"]]
    elif name == "deterministic":
        sample = sample.query("objective == 'quadratic' and phase == 'final'")
        sample = sample[["algorithm", "n", "mean", "std"]]
    elif name == "stochastic":
        sample = sample.query("objective == 'quadratic'")
        sample = sample[sample["noise"].isin([0, 0.5, 1])][["algorithm", "noise", "n", "mean", "std"]]
    elif name == "transformer":
        sample = sample[["algorithm", "n", "mean", "std"]]
    else:
        sample = sample.query("factor in ['ns_steps', 'granularity', 'placement']")
        sample = sample[["factor", "variant", "n", "mean", "std"]]
    rows = [r"\begin{tabular}{" + "l" * (len(sample.columns) - 3) + "rrr}",
            r"\toprule", " & ".join(map(escape_tex, sample.columns)) + r" \\", r"\midrule"]
    for values in sample.itertuples(index=False, name=None):
        rows.append(" & ".join(("--" if pd.isna(value) else f"{value:.4g}") if isinstance(value, float) else escape_tex(value)
                               for value in values) + r" \\")
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_outputs(profile, device, mode, frames, units, attempts, config):
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    independent = summarize(units)
    results = pd.DataFrame()
    if not independent.empty:
        independent.to_csv(output / "independent_runs.csv", index=False)
        independent["numeric"] = pd.to_numeric(independent["value"], errors="coerce")
        identifiers = ["experiment", "phase", "case", "metric"]
        results = independent.groupby(identifiers, as_index=False).agg(
            n=("numeric", "count"), attempts=("seed", "count"), mean=("numeric", "mean"), std=("numeric", "std"))
        cases = pd.json_normalize(results["case"].map(json.loads))
        results = pd.concat([results, cases], axis=1)
        results.to_csv(output / "summary.csv", index=False)
        for name in EXPERIMENTS:
            frame = results[results["experiment"] == name]
            if not frame.empty:
                frame.to_csv(output / f"{name}_summary.csv", index=False)
                tables = ROOT / "paper" / "tables"
                published = tables / profile / f"{device}-{mode}"
                published.mkdir(parents=True, exist_ok=True)
                table(frame, name, tables / f"{name}.tex")
                table(frame, name, published / f"{name}.tex")

    seconds = 0.0
    budget = []
    estimates = frames["transformer"]
    if not estimates.empty:
        estimates = estimates.query("phase == 'budget'").drop_duplicates(["algorithm", "step"], keep="last")
        gpt = config["gpt"]
        steps = len(config["seeds"]) * gpt["max_steps"] + len(gpt["lrs"]) * gpt["tune_steps"]
        for name, group in estimates.groupby("algorithm"):
            tail = group.tail(8)
            per_step = tail["step_time"].median()
            last = group.iloc[-1]
            evaluation_cost = max(0, last["elapsed_wall_time"] - last["elapsed_train_time"])
            eval_count = len(config["seeds"]) * ((gpt["max_steps"] + gpt["eval_interval"] - 1)
                                                 // gpt["eval_interval"])
            eval_count += len(gpt["lrs"]) * ((gpt["tune_steps"] + gpt["eval_interval"] - 1)
                                             // gpt["eval_interval"])
            hours = (per_step * steps + evaluation_cost * eval_count) / 3600
            seconds += hours * 3600
            budget.append(dict(algorithm=name, steps=steps, median_step_s=per_step,
                               peak_mib=last["peak_gpu_memory"] / 2**20, estimated_hours=hours))
        if budget:
            pd.DataFrame(budget).to_csv(output / f"{profile}_transformer_budget.csv", index=False)
            print(f"Estimated {profile} transformer budget: {seconds / 3600:.2f} hours")

    lines = ["# 实验报告", "", f"配置 **{profile}** · 后端 **{device}** · 模式 **{mode}**", ""]
    env = attempts[-1][1]["environment"] if attempts else None
    if env:
        lines.extend([f"Python {env['python']}，PyTorch {env['packages']['torch']}，CUDA {env['cuda_version']}。"
                      f"GPU {env['gpu']}，物理显存 {(env['gpu_bytes'] or 0) / 2**20:.0f} MiB。", ""])
    for profile_name in ("debug", "standard", "extended"):
        completed = {(s["experiment"], s["device"], json.dumps(s["spec"], sort_keys=True))
                     for _, s in history() if s["profile"] == profile_name and s["status"] == "complete"
                     and s["spec"].get("phase", "final") in {"final", "bound"} and not s["spec"].get("standalone")}
        complete = Counter(name for name, _, _ in completed)
        overview = "，".join(f"{name} {complete[name]} 项" if complete[name] else f"{name} 未运行"
                            for name in EXPERIMENTS)
        lines.append(f"- **{profile_name}** 已完成的对照（含已运行后端及理论界）为 {overview}。")
    lines.extend(["", "## 结果", ""])
    references = {"geometry": "normalized_gram_error", "deterministic": "gap", "stochastic": "gap",
                  "transformer": "val_loss", "ablation": "gap"}
    for name in EXPERIMENTS:
        subset = results[results["experiment"] == name] if not results.empty else results
        if subset.empty:
            lines.append(f"- **{name}** 未运行。")
            continue
        subset = subset[subset["metric"] == references[name]].dropna(subset=["mean"])
        if name in {"deterministic", "stochastic"}:
            subset = subset.query("objective == 'quadratic' and phase == 'final'")
        if name == "stochastic":
            subset = subset.query("noise == 0.5")
        if name == "geometry":
            subset = subset.query("series == 'orthogonalization' and condition_input == 100 and step == 5")
        if name == "ablation":
            subset = subset.query("factor == 'ns_steps'")
        if not subset.empty:
            sample = subset.iloc[0]
            detail = ", ".join(f"{key}={value}" for key, value in json.loads(sample["case"]).items())
            spread = f"样本标准差 {sample['std']:.4g}" if sample["n"] > 1 else "单次观测"
            lines.append(f"- **{name}** 的示例设置为 {detail}。{references[name]} 均值 "
                         f"{sample['mean']:.6g}，{spread}，有效重复 {int(sample['n'])}。完整对照见汇总 CSV。")
    if budget:
        lines.extend(["", "## GPT 标准配置预算", "",
                      f"12 步实测外推为约 {seconds / 3600:.2f} 小时，包含学习率搜索、"
                      "最终训练及评估估计。短测后的稳态步时用于外推，保存检查点和启动的开销未单独估计。", ""])
    saved_budget = output / "standard_transformer_budget.csv"
    if not budget and saved_budget.exists():
        estimate = pd.read_csv(saved_budget)
        lines.extend(["", "## GPT 标准配置预算", "",
                      f"标准配置每种优化器已实测 12 步。总预算约 {estimate['estimated_hours'].sum():.2f} 小时，"
                      f"最大实测 PyTorch 分配显存 {estimate['peak_mib'].max():.1f} MiB。"
                      "明细见 results/standard_transformer_budget.csv。", ""])
    failures = [(s["run_id"], s["status"], s.get("error", "")) for _, s in attempts if s["status"] != "complete"]
    lines.extend(["", "## 运行状态", ""])
    if failures:
        lines.extend(f"- {run_id} · {status} · {message}" for run_id, status, message in failures)
    else:
        lines.append("所选配置与后端没有记录到失败的运行。")
    lines.extend(["", "## 实验范围", "",
                  "调试配置用于端到端核验，少量种子不足以支持稳健的算法排序。"
                  "字符级小模型结果限于给定数据、模型规模与训练预算。"
                  "理论曲线只对应精确 SVD、无动量且无权重衰减的确定性实验。", ""])
    (ROOT / "docs" / "experiment_report.md").write_text("\n".join(lines), encoding="utf-8")
