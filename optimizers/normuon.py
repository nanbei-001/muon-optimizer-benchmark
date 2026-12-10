import math

from .base import MatrixOptimizer


class NorMuon(MatrixOptimizer):
    defaults_eps = 1e-10

    def direction(self, grad, state, group):
        upstream = group["mode"] == "paper" and group["source"] == "upstream"
        momentum = self.momentum(grad, state, group, nesterov=upstream)
        polar = self.polar(momentum, group)
        variance = self.second(polar.square().mean(dim=1, keepdim=True), state, group)
        direction = polar / (variance.sqrt() + group["eps"])
        if upstream:
            rows, cols = grad.shape
            direction *= polar.norm() / (direction.norm() + group["eps"])
            direction *= math.sqrt(max(1, rows / cols))
        elif group["mode"] == "paper":
            direction = self.rms_align(direction, group["eps"])
        else:
            direction *= self.controlled_scale(direction, group)
        return direction, group["lr"]
