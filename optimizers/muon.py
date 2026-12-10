import math

from .base import MatrixOptimizer


class Muon(MatrixOptimizer):
    def direction(self, grad, state, group):
        momentum = self.momentum(grad, state, group, nesterov=group["mode"] == "paper")
        direction = self.polar(momentum, group)
        rows, cols = grad.shape
        return direction * math.sqrt(max(1, rows / cols)), group["lr"]
