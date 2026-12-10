from optimizers.registry import TRAIN_OPTIMIZERS
from .exp02_deterministic import select_lr, trajectory


def run(runner):
    cfg = runner.config["math"]
    for name in cfg["noise_objectives"]:
        for noise in cfg["noise"]:
            for algorithm in TRAIN_OPTIMIZERS:
                lr = select_lr(runner, "stochastic", name, algorithm, noise)
                if lr is None:
                    runner.failures.append(f"stochastic/{name}/{algorithm}/{noise}: no finite tuning result")
                    continue
                for seed in runner.config["noise_seeds"]:
                    spec = dict(objective=name, algorithm=algorithm, noise=noise,
                                seed=seed, lr=lr, phase="final")
                    runner.run("stochastic", spec, lambda log, path, prior: trajectory(
                        runner.device, cfg, name, algorithm, seed, lr, cfg["steps"], log,
                        mode=runner.config["mode"], noise=noise))
