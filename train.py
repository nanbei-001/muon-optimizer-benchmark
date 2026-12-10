import argparse

from experiments.exp04_transformer import corpus, execute
from optimizers.registry import TRAIN_OPTIMIZERS
from utils.config import PROFILES, load_config, resolve_device
from utils.logger import Runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=TRAIN_OPTIMIZERS, required=True)
    parser.add_argument("--config", default="debug", choices=PROFILES)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.precision:
        config["gpt"]["precision"] = args.precision
    steps = args.steps if args.steps is not None else config["gpt"]["max_steps"]
    if steps < 1 or (args.lr is not None and args.lr <= 0):
        parser.error("Expected positive steps and learning rate")
    device = resolve_device(args.device)
    runner = Runner(args.config, config, device, args.resume)
    lr = args.lr if args.lr is not None else config["gpt"]["adamw_lr"] if args.optimizer == "adamw" else 0.002
    phase = "final" if args.steps is None else "smoke"
    spec = dict(algorithm=args.optimizer, seed=args.seed, steps=steps, phase=phase, lr=lr, standalone=True)
    return 0 if execute(runner, corpus(), spec) else 1


if __name__ == "__main__":
    raise SystemExit(main())
