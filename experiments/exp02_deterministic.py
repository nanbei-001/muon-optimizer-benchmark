import math
from time import perf_counter

import torch

from objectives import PROBLEMS, problem
from optimizers.registry import MATH_OPTIMIZERS, build_optimizer
from utils.metrics import combined_norm
from utils.seed import generator
from utils.timing import synchronize


def trajectory(device, cfg, name, algorithm, seed, lr, steps, log, *,
               mode="paper", phase="final", noise=0.0, settings=None, bound_constant=None, optimizer_factory=build_optimizer):
    objective, initial, optimum = problem(name, cfg["size"], seed, device)
    weights = [torch.nn.Parameter(value.clone()) for value in initial]
    optimizer = optimizer_factory(algorithm, weights, lr, mode=mode, **(settings or {}))
    noise_rng = generator(seed + 100_003)
    best, total, elapsed, reached = math.inf, 0.0, 0.0, None
    first_value = objective(*initial)[0].item()
    bound = ((first_value - optimum) / (steps * lr) + 0.5 * lr * min(initial[0].shape)
             if bound_constant is not None else math.nan)
    for step in range(steps + 1):
        with torch.no_grad():
            value, gradients, error = objective(*weights)
            value, error = value.item(), error.item()
            norm = combined_norm(gradients)
            gap = value - optimum
            if not math.isfinite(value) or not math.isfinite(norm):
                log(dict(phase=phase, step=step, lr=lr, value=value, optimum=optimum,
                         optimum_kind="known_global_minimum", gap=gap, gradient_norm=norm,
                         best_gradient=best, average_gradient=math.nan, parameter_error=error,
                         error_kind="reconstruction" if name == "matrix_factorization" else "parameter_distance",
                         step_time=math.nan, elapsed=elapsed, reached="not reached" if reached is None else reached,
                         direction_dot=math.nan, noisy_gradient_norm=math.nan, update_norm=math.nan,
                         adaptive_scale=math.nan, theoretical_bound=bound, horizon=steps))
                raise FloatingPointError(f"Non-finite objective or gradient at step {step}")
            if step < steps:
                best = min(best, norm)
                total += norm
            if gap <= cfg["target_gap"] and reached is None:
                reached = step

            noisy = []
            for grad in gradients:
                if noise and step < steps:
                    perturbation = torch.randn(grad.shape, generator=noise_rng).to(device)
                    grad = grad + noise * perturbation / math.sqrt(grad.numel())
                noisy.append(grad)
            noisy_norm = combined_norm(noisy) if step < steps else math.nan
            duration = dot = update_norm = scale = math.nan
            if step < steps:
                previous = [weight.detach().clone() for weight in weights]
                for weight, estimated in zip(weights, noisy):
                    weight.grad = estimated.clone()
                synchronize(device)
                start = perf_counter()
                optimizer.step()
                synchronize(device)
                duration = perf_counter() - start
                elapsed += duration
                updates = [old - new for old, new in zip(previous, weights)]
                update_norm = combined_norm(updates)
                dot = sum((grad * update).sum().item() / lr for grad, update in zip(gradients, updates))
                if algorithm == "namo":
                    scale = sum(optimizer.state[w]["adaptive_scale"].item() for w in weights) / len(weights)

            log(dict(phase=phase, step=step, lr=lr, value=value, optimum=optimum,
                     optimum_kind="known_global_minimum", gap=gap, gradient_norm=norm,
                     best_gradient=best, average_gradient=total / min(step + 1, steps), parameter_error=error,
                     error_kind="reconstruction" if name == "matrix_factorization" else "parameter_distance",
                     step_time=duration, elapsed=elapsed, reached="not reached" if reached is None else reached,
                     direction_dot=dot, noisy_gradient_norm=noisy_norm, update_norm=update_norm,
                     adaptive_scale=scale, theoretical_bound=bound, horizon=steps))
    return gap


def select_lr(runner, experiment, name, algorithm, noise=0.0):
    cfg = runner.config["math"]
    mode = runner.config["mode"]
    spec = dict(objective=name, algorithm=algorithm, noise=noise, seed=314159, phase="tune")

    def execute(log, path, previous):
        for lr in cfg["lrs"]:
            try:
                score = trajectory(runner.device, cfg, name, algorithm, spec["seed"], lr,
                                   cfg["tune_steps"], log, mode=mode, phase="tune", noise=noise)
            except FloatingPointError as error:
                print(f"lr={lr}: {error}")
                score = None
            with (path / "selection.csv").open("a", encoding="utf-8") as stream:
                if stream.tell() == 0:
                    stream.write("lr,score,status\n")
                stream.write(f"{lr},{'' if score is None else score},{'failed' if score is None else 'complete'}\n")

    if not runner.run(experiment, spec, execute):
        return None
    from utils.statistics import best_selection
    return best_selection(runner, experiment, spec)


def run(runner):
    cfg = runner.config["math"]
    mode = runner.config["mode"]
    for name in PROBLEMS:
        for algorithm in MATH_OPTIMIZERS:
            lr = select_lr(runner, "deterministic", name, algorithm)
            if lr is None:
                runner.failures.append(f"deterministic/{name}/{algorithm}: no finite tuning result")
                continue
            for seed in runner.config["seeds"]:
                spec = dict(objective=name, algorithm=algorithm, seed=seed, lr=lr, phase="final")
                runner.run("deterministic", spec, lambda log, path, prior: trajectory(
                    runner.device, cfg, name, algorithm, seed, lr, cfg["steps"], log, mode=mode))
    for count in cfg["horizons"]:
        for seed in runner.config["seeds"]:
            lr = 0.25 / math.sqrt(count)
            spec = dict(objective="quadratic", algorithm="muon-svd", seed=seed, lr=lr,
                        phase="bound", horizon=count)
            runner.run("deterministic", spec, lambda log, path, prior: trajectory(
                runner.device, cfg, "quadratic", "muon-svd", seed, lr, count, log,
                mode="controlled", settings={"beta1": 0.0}, phase="bound", bound_constant=0.25))
