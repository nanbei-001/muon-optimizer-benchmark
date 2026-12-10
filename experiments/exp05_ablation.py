import torch

from objectives import spectrum_matrix
from optimizers.base import MatrixOptimizer
from optimizers.orthogonalization import orthogonalize
from optimizers.registry import build_optimizer
from utils.timing import measure
from .exp02_deterministic import trajectory


class AblationOptimizer(MatrixOptimizer):
    def direction(self, grad, state, group):
        momentum = self.momentum(grad, state, group)
        granularity = group["granularity"]
        pre = group["placement"] == "pre"
        if granularity == "none":
            direction = self.polar(momentum, group)
        else:
            direction = momentum if pre else self.polar(momentum, group)
            squared = (grad if pre else direction).square()
            if granularity == "scalar":
                squared = squared.mean()
            elif granularity == "row":
                squared = squared.mean(dim=1, keepdim=True)
            second = self.second(squared, state, group)
            direction = direction / (second.sqrt() + group["eps"])
            if pre:
                direction = self.polar(direction, group)
        return direction * self.controlled_scale(direction, group), group["lr"]


def variants(extended):
    yield from (("ns_steps", str(k), {"ns_steps": k}) for k in (1, 3, 5, 10))
    yield from (("granularity", name, {"granularity": name})
                for name in ("none", "scalar", "row", "element"))
    yield from (("placement", name, {"granularity": "element", "placement": name}) for name in ("pre", "post"))
    if extended:
        yield from (("momentum", str(beta), {"beta1": beta}) for beta in (0.0, 0.5, 0.9, 0.95))
        yield from (("sign", name, {"sign_transform": name == "on"}) for name in ("on", "off"))


def run(runner):
    cfg = runner.config["math"]
    ablation = runner.config["ablation"]
    for seed in runner.config["seeds"]:
        for factor, variant, settings in variants(ablation["extended"]):
            spec = dict(factor=factor, variant=variant, seed=seed, algorithm="ablation variant")
            constructor = build_optimizer if factor == "sign" else None
            custom = dict(granularity="none", placement="post")
            if constructor is None:
                custom.update(settings)

                def constructor(name, params, lr, **kwargs):
                    return AblationOptimizer(params, lr=lr, **custom, **kwargs)

            runner.run("ablation", spec, lambda log, path, prior: trajectory(
                runner.device, cfg, "quadratic", "adamuon" if factor == "sign" else "ablation", seed,
                0.015, cfg["steps"], log, mode="controlled", settings=settings if factor == "sign" else None,
                optimizer_factory=constructor))
        if ablation["extended"]:
            for precision in ("fp32", "bf16"):
                if precision == "bf16" and runner.device.type == "cuda" and not torch.cuda.is_bf16_supported():
                    continue
                spec = dict(factor="precision", variant=precision, seed=seed, algorithm="ablation variant")

                def timing(log, path, prior):
                    for shape in runner.config["geometry"]["shapes"]:
                        matrix = spectrum_matrix(shape, 100, torch.Generator().manual_seed(seed), runner.device)
                        duration = measure(runner.device, lambda: orthogonalize(matrix, precision=precision),
                                           repeats=ablation["repeats"])
                        log(dict(shape="x".join(map(str, shape)), time_seconds=duration))

                runner.run("ablation", spec, timing)
