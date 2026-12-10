import torch


def quadratic(target):
    def evaluate(weight):
        residual = weight - target
        return 0.5 * residual.square().sum(), (residual,), residual.norm()
    return evaluate


def ill_conditioned(matrix, target):
    rhs = matrix @ target

    def evaluate(weight):
        residual = matrix @ weight - rhs
        return 0.5 * residual.square().sum(), (matrix.T @ residual,), (weight - target).norm()
    return evaluate
