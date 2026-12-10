import math

import torch

from utils.seed import generator
from .matrix_factorization import matrix_factorization
from .nonconvex import nonconvex, optimum
from .quadratic import ill_conditioned, quadratic

PROBLEMS = ("quadratic", "ill_conditioned_1", "ill_conditioned_10", "ill_conditioned_100",
            "nonconvex", "matrix_factorization")


def spectrum_matrix(shape, condition, rng, device):
    rows, cols = shape
    rank = min(shape)
    left = torch.linalg.qr(torch.randn(rows, rank, generator=rng)).Q
    right = torch.linalg.qr(torch.randn(cols, rank, generator=rng)).Q
    singular = torch.logspace(0, -math.log10(condition), rank)
    return ((left * singular) @ right.T).to(device)


def problem(name, size, seed, device):
    rng = generator(seed)

    def random(*shape):
        return torch.randn(shape, generator=rng).to(device)

    initial = (random(size, size) * 0.25,)
    optimum_value = 0.0
    if name == "quadratic":
        objective = quadratic(random(size, size) * 0.25)
    elif name.startswith("ill_conditioned_"):
        condition = int(name.rsplit("_", 1)[1])
        objective = ill_conditioned(spectrum_matrix((size, size), condition, rng, device),
                                    random(size, size) * 0.25)
    elif name == "nonconvex":
        objective = nonconvex
        optimum_value = optimum(size * size)
    elif name == "matrix_factorization":
        rank = max(1, size // 4)
        objective = matrix_factorization(random(size, rank) @ random(size, rank).T / rank)
        initial = (random(size, rank) * 0.25, random(size, rank) * 0.25)
    else:
        raise ValueError(f"Unknown objective: {name}")
    return objective, initial, optimum_value
