import torch

from objectives import spectrum_matrix
from optimizers.orthogonalization import orthogonalize
from optimizers.registry import TRAIN_OPTIMIZERS, build_optimizer
from utils.metrics import optimizer_bytes, spectral_metrics
from utils.seed import generator
from utils.timing import measure


def compare(runner, shape, condition, seed, log):
    cfg = runner.config["geometry"]
    rng = generator(seed)
    matrix = spectrum_matrix(shape, condition, rng, runner.device)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    def record(series, algorithm, step, direction, grad, device, duration=None, memory=None):
        log(dict(series=series, algorithm=algorithm, step=step, measured_device=str(device),
                 time_seconds=duration, state_bytes=memory, **spectral_metrics(direction, grad)))

    record("orthogonalization", "original", 0, matrix, matrix, runner.device)
    for method in ("svd", "cubic", "quintic"):
        for steps in ([0] if method == "svd" else cfg["ns_steps"]):
            for device in devices:
                value = matrix.to(device)
                operation = lambda: orthogonalize(value, method, steps)
                duration = measure(device, operation, repeats=5)
                record("orthogonalization", method, steps, operation(), value, device, duration)

    count = cfg["sequence_steps"]
    perturbations = [torch.randn(shape, generator=rng).to(matrix.device) for _ in range(count)]
    pivot = spectrum_matrix(shape, condition, rng, runner.device)
    sequences = {
        "fixed": [matrix] * count,
        "time_varying": [(1 - fraction) * matrix + fraction * pivot for fraction in torch.linspace(0, 1, count)],
        "noisy": [matrix + 0.25 * matrix.norm() * change / matrix.numel() ** 0.5 for change in perturbations],
    }
    lr = 0.02
    for series, gradients in sequences.items():
        for algorithm in TRAIN_OPTIMIZERS:
            weight = torch.nn.Parameter(torch.zeros_like(matrix))
            optimizer = build_optimizer(algorithm, [weight], lr, mode=runner.config["mode"])
            for step, grad in enumerate(gradients, 1):
                before = weight.detach().clone()
                weight.grad = grad.clone()
                optimizer.step()
                direction = (before - weight.detach()) / lr
                record(series, algorithm, step, direction, grad, runner.device,
                       memory=optimizer_bytes([optimizer]))


def run(runner):
    cfg = runner.config["geometry"]
    for shape in cfg["shapes"]:
        for condition in cfg["conditions"]:
            for seed in runner.config["seeds"]:
                spec = dict(shape="x".join(map(str, shape)), condition_input=condition, seed=seed)
                runner.run("geometry", spec,
                           lambda log, path, prior: compare(runner, shape, condition, seed, log))
