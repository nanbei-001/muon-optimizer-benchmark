import math

from .base import MatrixOptimizer


class Muon2(MatrixOptimizer):
    def direction(self, grad, state, group):
        momentum = self.momentum(grad, state, group)
        variance = self.second(grad.square(), state, group)
        direction = self.polar(momentum / (variance.sqrt() + group["eps"]), group)
        rows, cols = grad.shape
        scale = math.sqrt(rows / cols) if group["mode"] == "paper" else self.controlled_scale(direction, group)
        return direction * scale, group["lr"]
