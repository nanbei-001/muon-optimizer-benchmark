import math
from time import perf_counter

import torch

from models.gpt import GPT
from optimizers.registry import TRAIN_OPTIMIZERS, model_optimizers
from prepare_data import prepare
from utils.metrics import optimizer_bytes
from utils.seed import generator, seed_everything
from utils.timing import synchronize


def corpus():
    text, metadata = prepare()
    vocabulary = {char: index for index, char in enumerate(metadata["vocabulary"])}
    tokens = torch.tensor([vocabulary[char] for char in text], dtype=torch.int16)
    return {split: tokens[a:b] for split, (a, b) in metadata["splits"].items()}, len(vocabulary)


def batches(tokens, cfg, rng, device):
    length = cfg["block_size"]
    start = torch.randint(tokens.numel() - length, (cfg["batch_size"], 1), generator=rng)
    window = start + torch.arange(length + 1)
    return (tokens[window[:, :-1]].to(device=device, dtype=torch.long),
            tokens[window[:, 1:]].to(device=device, dtype=torch.long))


def lr_multiplier(step, steps, warmup):
    if step <= warmup:
        return step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def train(device, cfg, data, spec, mode, cpu_threads, log, directory, prior):
    tokens, vocabulary = data
    seed, steps = spec["seed"], spec["steps"]
    is_tune = spec["phase"] != "final"
    split = "tune" if is_tune else "validation"
    seed_everything(seed, cpu_threads)
    model = GPT(vocabulary, **{key: cfg[key] for key in (
        "n_layer", "n_head", "n_embd", "block_size")}).to(device)
    use_bf16 = cfg["precision"] == "bf16" or (
        cfg["precision"] == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if use_bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is unavailable")
    adam_lr = cfg["adamw_lr"]
    optimizers = model_optimizers(model, spec["algorithm"], spec["lr"], adam_lr, cfg["weight_decay"],
                                 mode=mode, precision="bf16" if use_bf16 else "fp32")
    base_lrs = [[group["lr"] for group in opt.param_groups] for opt in optimizers]
    training_rng = generator(seed + 5100)
    tokens_per_step = cfg["batch_size"] * cfg["block_size"] * cfg["accumulation"]
    rows, first, elapsed, prior_wall, peak = [], 1, 0.0, 0.0, 0

    def forward(x, y):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            return model(x, y)[1]

    @torch.no_grad()
    def evaluate():
        model.eval()
        rng = generator(seed + 5200)
        losses = [forward(*batches(tokens[split], cfg, rng, device))
                  for _ in range(cfg["eval_batches"])]
        model.train()
        return torch.stack(losses).mean().item()

    if prior:
        checkpoint = torch.load(prior / "checkpoints" / "latest.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        for optimizer, state in zip(optimizers, checkpoint["optimizers"]):
            optimizer.load_state_dict(state)
        training_rng.set_state(checkpoint["training_rng"])
        rows = checkpoint["rows"]
        for row in rows:
            log(row)
        first = len(rows) + 1
        if rows:
            elapsed = rows[-1]["elapsed_train_time"]
            prior_wall = rows[-1]["elapsed_wall_time"]
            peak = rows[-1]["peak_gpu_memory"]
    else:
        warm_rng = generator(seed + 5300)
        for _ in range(2):
            forward(*batches(tokens["train"], cfg, warm_rng, device)).backward()
            model.zero_grad(set_to_none=True)
        synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    wall_start = perf_counter()
    interval = min(cfg["eval_interval"], steps)
    warmup = min(cfg["warmup"], max(1, steps // 5))
    for step in range(first, steps + 1):
        synchronize(device)
        start = perf_counter()
        model.zero_grad(set_to_none=True)
        losses = []
        for _ in range(cfg["accumulation"]):
            loss = forward(*batches(tokens["train"], cfg, training_rng, device))
            losses.append(loss.detach())
            (loss / cfg["accumulation"]).backward()
        factor = lr_multiplier(step, steps, warmup)
        gradient_norm = torch.linalg.vector_norm(torch.stack([
            param.grad.float().norm() for param in model.parameters() if param.grad is not None
        ])).item()
        loss = torch.stack(losses).mean().item()
        if not math.isfinite(loss) or not math.isfinite(gradient_norm):
            raise FloatingPointError(f"Non-finite training loss or gradient at step {step}: {loss}, {gradient_norm}")
        for optimizer, rates in zip(optimizers, base_lrs):
            for group, rate in zip(optimizer.param_groups, rates):
                group["lr"] = rate * factor
            optimizer.step()
        synchronize(device)
        duration = perf_counter() - start
        elapsed += duration

        should_evaluate = step % interval == 0 or step == steps
        validation = evaluate() if should_evaluate else math.nan
        if should_evaluate and not math.isfinite(validation):
            raise FloatingPointError(f"Non-finite evaluation loss at step {step}: {validation}")
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        row = dict(step=step, train_loss=loss, val_loss=validation if not is_tune else math.nan,
                   tune_loss=validation if is_tune else math.nan,
                   perplexity=math.exp(validation) if math.isfinite(validation) and validation < 709 else math.nan,
                   gradient_norm=gradient_norm, learning_rate=spec["lr"] * factor,
                   auxiliary_learning_rate=adam_lr * factor,
                   tokens_seen=step * tokens_per_step, tokens_per_second=tokens_per_step / duration,
                   step_time=duration, elapsed_train_time=elapsed, elapsed_wall_time=prior_wall + perf_counter() - wall_start,
                   peak_gpu_memory=peak, optimizer_state_bytes=optimizer_bytes(optimizers), evaluation_split=split,
                   precision="bf16" if use_bf16 else "fp32")
        rows.append(row)
        log(row)
        if step % interval == 0 or step == steps:
            print(f"step={step} train={loss:.5f} {split}={validation:.5f} peak_bytes={peak}", flush=True)
        if spec["phase"] in {"final", "smoke"} and (step % cfg["checkpoint_interval"] == 0 or step == steps):
            checkpoint_path = directory / "checkpoints"
            checkpoint_path.mkdir(exist_ok=True)
            temporary = checkpoint_path / "latest.tmp"
            torch.save(dict(model=model.state_dict(), optimizers=[opt.state_dict() for opt in optimizers],
                            training_rng=training_rng.get_state(), rows=rows), temporary)
            temporary.replace(checkpoint_path / "latest.pt")
    return rows[-1]["tune_loss"] if is_tune else rows[-1]["val_loss"]


def execute(runner, data, spec):
    cfg = runner.config["gpt"]
    return runner.run("transformer", spec, lambda log, path, prior: train(
        runner.device, cfg, data, spec, runner.config["mode"], runner.config["cpu_threads"], log, path, prior))


def run(runner, budget_only=False):
    data = corpus()
    cfg = runner.config["gpt"]
    candidates = cfg["lrs"]
    base_lr = cfg["adamw_lr"]
    reference_matrix_lr = 0.002
    for name in TRAIN_OPTIMIZERS:
        if budget_only:
            execute(runner, data, dict(algorithm=name, seed=42, steps=12, phase="budget",
                                       lr=base_lr if name == "adamw" else reference_matrix_lr))
            continue
        tuning_spec = dict(algorithm=name, seed=314159, steps=cfg["tune_steps"], phase="tune")
        # Use a common multiplicative budget around each group's base rate.
        for candidate in candidates:
            factor = candidate / reference_matrix_lr
            lr = base_lr * factor if name == "adamw" else candidate
            execute(runner, data, dict(tuning_spec, lr=lr, candidate=True))
        from utils.statistics import best_transformer
        lr = best_transformer(runner, tuning_spec)
        if lr is None:
            runner.failures.append(f"transformer/{name}: no finite tuning result")
            continue
        for seed in runner.config["seeds"]:
            execute(runner, data, dict(algorithm=name, seed=seed, steps=cfg["max_steps"],
                                       phase="final", lr=lr))
