import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ROOT
from .statistics import EXPERIMENTS

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#486212", "#332288", "#AA4499", "#8A5000", "#558A99")
STYLES = ("-", "--", "-.", ":")
ORDER = ("sgd", "adamw", "muon", "muon-svd", "muon-ns", "normuon", "adamuon", "namo", "muon2")


class Figures:
    def __init__(self, profile, device, mode):
        self.path = ROOT / "figures" / profile / f"{device}-{mode}"
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                             "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.35})

    def save(self, figure, name):
        self.path.mkdir(parents=True, exist_ok=True)
        figure.savefig(self.path / f"{name}.pdf", bbox_inches="tight")
        figure.savefig(self.path / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(figure)

    def algorithm_bars(self, name, data, value, ylabel):
        if data.empty:
            return
        stat = data.groupby("algorithm")[value].agg(["mean", "std"])
        algorithms = [algorithm for algorithm in ORDER if algorithm in stat.index]
        stat = stat.loc[algorithms]
        colors = [COLORS[ORDER.index(algorithm)] for algorithm in algorithms]
        figure, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
        errors = stat["std"] if stat["std"].notna().any() else None
        ax.bar(algorithms, stat["mean"], color=colors, yerr=errors, capsize=3, width=0.65)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        self.save(figure, name)

    def lines(self, name, data, x, y, group, xlabel, ylabel, *, logx=False, logy=False,
              panel=None, categorical=False):
        if data.empty or y not in data:
            return
        data = data.dropna(subset=[x, y])
        if data.empty:
            return
        data = data.copy()
        groups = list(dict.fromkeys(data[group]))
        sections = [(None, data)] if panel is None else list(data.groupby(panel))
        columns = min(3, len(sections))
        rows = (len(sections) + columns - 1) // columns
        figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(4.5 * columns, 3.15 * rows),
                                    layout="constrained")
        figure.set_facecolor("white")
        for ax, (label, subset) in zip(axes.flat, sections):
            if logx:
                ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.2)
            categories = sorted(subset[x].unique()) if categorical else None
            for key, part in subset.groupby(group):
                index = ORDER.index(key) if key in ORDER else groups.index(key)
                color, style = COLORS[index % len(COLORS)], STYLES[index % len(STYLES)]
                stat = part.groupby(x)[y].agg(["mean", "std"]).reset_index()
                xx = stat[x].map({key: i for i, key in enumerate(categories)}).to_numpy() if categorical else stat[x].to_numpy()
                mean = stat["mean"].to_numpy()
                std = stat["std"].fillna(0).to_numpy()
                mean = np.where(mean > 0, mean, np.nan) if logy else mean
                if logx:
                    xx = np.where(xx > 0, xx, np.nan)
                low = mean - std
                if logy:
                    low = np.where(low > 0, low, np.nan)
                marker = "o" if len(stat) <= 14 else None
                ax.plot(xx, mean, color=color, linestyle=style, marker=marker, markersize=3, label=str(key))
                if std.any() and not categorical:
                    ax.fill_between(xx, low, mean + std, color=color, alpha=0.13, linewidth=0)
                if std.any() and categorical:
                    ax.errorbar(xx, mean, yerr=std, color=color, linestyle="none", capsize=3, linewidth=0.8)
            if categorical:
                ax.set_xticks(range(len(categories)), categories, rotation=30, ha="right")
            if label is not None:
                ax.set_title(str(label))
            ax.legend(fontsize=7, frameon=False, ncols=2 if len(groups) > 4 else 1)
        for ax in list(axes.flat)[len(sections):]:
            ax.set_visible(False)
        self.save(figure, name)


def geometry(plots, data):
    orth = data.query("series == 'orthogonalization'")
    preferred = "cuda" if "cuda" in set(orth["measured_device"]) else "cpu"
    sample = orth[(orth["measured_device"] == preferred) & (orth["condition_input"] == 100)]
    iterations = sample.query("algorithm in ['cubic', 'quintic']")
    plots.lines("fig01_ns_convergence", iterations, "step", "gram_error", "algorithm",
                "NS iterations", "Gram error", logy=True, panel="shape")
    spectrum = sample[(sample["step"].isin([0, 5]))].copy()
    spectrum["singular_value"] = spectrum["singular_values"].map(json.loads)
    spectrum["index"] = spectrum["singular_value"].map(lambda values: list(range(1, len(values) + 1)))
    spectrum = spectrum.explode(["index", "singular_value"]).astype({"index": int, "singular_value": float})
    plots.lines("fig02_singular_values", spectrum, "index", "singular_value", "algorithm",
                "Singular value index", "Singular value", logy=True, panel="shape")
    sequences = data.query("condition_input == 100 and series != 'orthogonalization'")
    shape = sequences["shape"].iloc[0]
    sequences = sequences[sequences["shape"] == shape]
    for stem, field, label in [
        ("fig03_spectral_condition", "condition", "Numerical condition"),
        ("fig04_neuron_norm_cv", "row_norm_cv", "Row norm CV"),
        ("fig05_direction_alignment", "cosine", "Gradient/update cosine"),
    ]:
        plots.lines(stem, sequences, "step", field, "algorithm", "Optimizer step", label,
                    logy=field == "condition", panel="series")
    runtime = orth[(orth["condition_input"] == 100) & ((orth["step"] == 5) | (orth["algorithm"] == "svd"))].copy()
    runtime["kernel"] = runtime["algorithm"] + " / " + runtime["measured_device"]
    plots.lines("fig06_orthogonalization_runtime", runtime, "shape", "time_seconds", "kernel",
                "Matrix shape", "Seconds per call", logy=True, categorical=True)


def deterministic(plots, data):
    final = data.query("phase == 'final'")
    for stem, subset in (
        ("fig07_quadratic_convergence", final.query("objective == 'quadratic'")),
        ("fig08_ill_conditioned_convergence", final[final["objective"].str.startswith("ill_conditioned")]),
        ("fig09_nonconvex_convergence", final.query("objective == 'nonconvex'")),
        ("fig10_matrix_factorization", final.query("objective == 'matrix_factorization'")),
    ):
        plots.lines(stem, subset, "step", "gap", "algorithm", "Step", "Objective gap", logy=True,
                    panel="objective" if subset["objective"].nunique() > 1 else None)
    plots.lines("fig11_gradient_norm", final.query("objective == 'quadratic' or objective == 'nonconvex'"),
                "step", "gradient_norm", "algorithm", "Step", "Gradient Frobenius norm", logy=True, panel="objective")
    bound = data.query("phase == 'bound' and step == horizon")
    if not bound.empty:
        fields = ["best_gradient", "average_gradient", "theoretical_bound"]
        bound = bound.melt(id_vars=["horizon"], value_vars=fields, var_name="quantity", value_name="norm")
        bound["quantity"] = bound["quantity"].map(dict(best_gradient="Minimum", average_gradient="Average",
                                                      theoretical_bound="Analytic upper bound"))
        plots.lines("fig12_theoretical_bound", bound, "horizon", "norm", "quantity",
                    "Horizon T", "Gradient Frobenius norm", logx=True, logy=True)


def stochastic(plots, data):
    data = data.query("phase == 'final' and objective == 'quadratic'")
    sample = data.query("noise == 0.5")
    plots.lines("fig13_stochastic_convergence", sample, "step", "gap", "algorithm", "Step", "Objective gap", logy=True)
    finals = data.sort_values("step").groupby("run_id").tail(1)
    plots.lines("fig14_noise_sensitivity", finals, "noise", "gap", "algorithm", "Noise scale", "Final gap", logy=True)
    plots.lines("fig15_namo_adaptive_stepsize", data.query("algorithm == 'namo'"), "step", "adaptive_scale",
                "noise", "Step", "NAMO adaptive multiplier")
    stability = data.sort_values("step").groupby("run_id").tail(100).groupby(
        ["run_id", "algorithm", "noise"], as_index=False)["value"].std(ddof=0)
    plots.lines("fig16_stability_comparison", stability, "noise", "value", "algorithm",
                "Noise scale", "Within-run tail loss SD")


def transformer(plots, data):
    final = data.query("phase == 'final'")
    for name, x, y, xlabel, ylabel in (
        ("fig17_transformer_train_loss", "step", "train_loss", "Step", "Training loss"),
        ("fig18_transformer_val_loss", "step", "val_loss", "Step", "Validation loss"),
        ("fig19_loss_vs_tokens", "tokens_seen", "val_loss", "Tokens", "Validation loss"),
        ("fig20_loss_vs_time", "elapsed_wall_time", "val_loss", "Wall time (s)", "Validation loss"),
    ):
        if x == "elapsed_wall_time" and not final.empty:
            # Align repeated runs by the shared evaluation step before aggregating their times.
            selection = final.dropna(subset=["val_loss"]).copy()
            selection[x] = selection.groupby(["algorithm", "step"])[x].transform("mean")
        else:
            selection = final
        plots.lines(name, selection, x, y, "algorithm", xlabel, ylabel)
    if final.empty:
        return
    last = final.sort_values("step").groupby("run_id").tail(1).copy()
    last["memory_mib"] = last["peak_gpu_memory"] / 2**20
    if last["memory_mib"].gt(0).any():
        plots.algorithm_bars("fig21_gpu_memory", last, "memory_mib", "Peak allocated CUDA memory (MiB)")
    throughput = final[final["step"] > 2].groupby(["run_id", "algorithm"], as_index=False)["tokens_per_second"].median()
    plots.algorithm_bars("fig22_training_throughput", throughput, "tokens_per_second", "Tokens per second")


def ablation(plots, data):
    for name, factor in (
        ("fig23_ns_steps_ablation", "ns_steps"),
        ("fig24_adaptive_granularity", "granularity"),
        ("fig25_pre_post_conditioning", "placement"),
        ("fig26_momentum_ablation", "momentum"),
        ("fig28_adamuon_sign_ablation", "sign"),
    ):
        plots.lines(name, data[data["factor"] == factor], "step", "gap", "variant",
                    "Step", "Objective gap", logy=True)
    plots.lines("fig27_precision_efficiency", data.query("factor == 'precision'"), "shape", "time_seconds",
                "variant", "Matrix shape", "Seconds per call", categorical=True)


def render(frames, profile, device, mode):
    plots = Figures(profile, device, mode)
    for name in EXPERIMENTS:
        data = frames[name]
        if not data.empty:
            globals()[name](plots, data)
