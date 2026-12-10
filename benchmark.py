import argparse

import torch

from experiments import exp01_geometry, exp02_deterministic, exp03_stochastic, exp04_transformer, exp05_ablation
from utils.config import PROFILES, load_config, resolve_device
from utils.logger import Runner
from utils.plotting import render
from utils.seed import seed_everything
from utils.statistics import read_results, write_outputs

EXPERIMENTS = dict(geometry=exp01_geometry, deterministic=exp02_deterministic, stochastic=exp03_stochastic,
                   transformer=exp04_transformer, ablation=exp05_ablation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("all", *EXPERIMENTS), default="all")
    parser.add_argument("--config", choices=PROFILES, default="debug")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mode", choices=("paper", "controlled"))
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--budget-only", action="store_true")
    args = parser.parse_args()
    if args.budget_only and args.experiment != "transformer":
        parser.error("--budget-only requires --experiment transformer")
    config = load_config(args.config)
    if args.mode:
        config["mode"] = args.mode
    device = resolve_device(args.device)
    runner = Runner(args.config, config, device, args.resume)
    if not args.plot_only:
        seed_everything(config["seeds"][0], config["cpu_threads"])
        names = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
        for name in names:
            try:
                if name == "transformer":
                    EXPERIMENTS[name].run(runner, args.budget_only)
                else:
                    EXPERIMENTS[name].run(runner)
            except Exception as error:
                runner.failures.append(f"{name}: {error}")
                print(f"{name}: {type(error).__name__}: {error}", flush=True)
                if device.type == "cuda" and isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
    frames, units, attempts = read_results(args.config, device, config["mode"])
    write_outputs(args.config, device, config["mode"], frames, units, attempts, config)
    render(frames, args.config, device, config["mode"])
    return 1 if runner.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
