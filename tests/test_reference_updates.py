import importlib.util
import math
import os
import sys
import types
from pathlib import Path

import pytest
import torch

from optimizers.orthogonalization import orthogonalize
from optimizers.registry import MATRIX_OPTIMIZERS, build_optimizer

SOURCES = Path(os.environ.get("MUON_REFERENCE_ROOT", Path(__file__).resolve().parents[2] / ".source-check"))


@pytest.mark.parametrize("algorithm", MATRIX_OPTIMIZERS)
def test_paper_equations(algorithm):
    rng = torch.Generator().manual_seed(1729)
    parameter = torch.nn.Parameter(torch.randn(6, 4, generator=rng))
    expected = parameter.detach().clone()
    beta1, beta2, lr, eps = 0.85, 0.9, 0.03, 1e-8
    optimizer = build_optimizer(algorithm, [parameter], lr, beta1=beta1, beta2=beta2, eps=eps)
    momentum = torch.zeros_like(expected)
    variance = 0
    for step in range(1, 5):
        gradient = torch.randn(expected.shape, generator=rng)
        momentum = beta1 * momentum + (gradient if algorithm == "adamuon" else (1 - beta1) * gradient)
        argument = momentum
        if algorithm == "muon":
            argument = (1 - beta1) * gradient + beta1 * momentum
        if algorithm == "adamuon":
            argument = momentum.sign()
        if algorithm == "muon2":
            variance = beta2 * variance + (1 - beta2) * gradient.square()
            argument = momentum / (variance.sqrt() + eps)
        direction = orthogonalize(argument)
        if algorithm in {"normuon", "adamuon"}:
            squared = direction.square()
            beta = beta2 if algorithm == "normuon" else beta1
            if algorithm == "normuon":
                squared = squared.mean(1, keepdim=True)
            variance = beta * variance + (1 - beta) * squared
            direction = direction / (variance.sqrt() + eps)
            direction = direction * (0.2 * math.sqrt(direction.numel()) / (direction.norm() + eps))
        if algorithm == "namo":
            variance = beta2 * variance + (1 - beta2) * gradient.norm().square()
            direction = direction * (math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step)
                                     * momentum.norm() / (variance.sqrt() + eps))
        if algorithm in {"muon", "muon2"}:
            direction = direction * math.sqrt(6 / 4)
        expected.add_(direction, alpha=-lr)
        parameter.grad = gradient.clone()
        optimizer.step()
        torch.testing.assert_close(parameter, expected, atol=1e-6, rtol=1e-6)
        if isinstance(variance, torch.Tensor):
            torch.testing.assert_close(optimizer.state[parameter]["second_moment"], variance)


def load_module(name, relative):
    path = SOURCES / relative
    if not path.is_file():
        pytest.skip(f"Reference checkout unavailable: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", MATRIX_OPTIMIZERS)
def test_upstream_updates(name, monkeypatch):
    rng = torch.Generator().manual_seed(987)
    device = "cuda" if name == "adamuon" else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Upstream AdaMuon requires CUDA")
    initial = torch.randn(7, 4, generator=rng).to(device)
    actual = torch.nn.Parameter(initial.clone())
    reference = torch.nn.Parameter(initial.clone())
    lr, decay = 0.013, 0.07
    ours = build_optimizer(name, [actual], lr, decay, source="upstream", precision="bf16")
    if name == "muon":
        module = load_module("official_muon", "muon/muon.py")
        official = module.SingleDeviceMuon([reference], lr=lr, weight_decay=decay)
    elif name == "normuon":
        module = load_module("official_normuon", "normuon/normuon.py")
        official = module.SingleDeviceNorMuon([reference], lr=lr, weight_decay=decay)
    elif name == "namo":
        module = load_module("official_namo", "namo/src/namo.py")
        kernel = module.zeropower_via_newtonschulz5
        module.zeropower_via_newtonschulz5 = getattr(kernel, "_torchdynamo_orig_callable", kernel)
        official = module.NAMO(lr=lr, wd=decay, muon_params=[reference])
    elif name == "muon2":
        package = types.ModuleType("muon2_reference")
        package.__path__ = []
        monkeypatch.setitem(sys.modules, package.__name__, package)
        polar = load_module("muon2_reference.polar", "muon2/utils/optim/polar.py")
        polar.newton_schulz = getattr(polar.newton_schulz, "_torchdynamo_orig_callable", polar.newton_schulz)
        monkeypatch.setitem(sys.modules, "muon2_reference.polar", polar)
        module = load_module("muon2_reference.optimizer", "muon2/utils/optim/muon2.py")
        official = module.Muon2([("hidden.weight", reference)], lr=lr, weight_decay=decay)
    else:
        module = load_module("official_adamuon", "adamuon/adamuon.py")

        def gather(output, value, async_op):
            output.copy_(value.reshape_as(output))
            return types.SimpleNamespace(wait=lambda: None)

        monkeypatch.setattr(module.dist, "all_gather_into_tensor", gather)
        official = module.AdaMuon([reference], lr=lr, weight_decay=decay, rank=0, world_size=1)

    for _ in range(4):
        gradient = torch.randn(initial.shape, generator=rng).to(device)
        actual.grad = gradient.clone()
        reference.grad = gradient.clone()
        ours.step()
        official.step()
        torch.testing.assert_close(actual, reference, atol=4e-4, rtol=4e-4)
