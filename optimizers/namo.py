import math

from .base import MatrixOptimizer


class NAMO(MatrixOptimizer):
    defaults_beta2 = 0.99

    def direction(self, grad, state, group):
        upstream = group["mode"] == "paper" and group["source"] == "upstream"
        momentum = self.momentum(grad, state, group, nesterov=upstream)
        variance = self.second(grad.norm().square(), state, group)
        step = state["step"]
        correction = math.sqrt(1 - group["beta2"] ** step) / (1 - group["beta1"] ** step)
        scale = correction * momentum.norm() / (variance.sqrt() + group["eps"])
        state["adaptive_scale"] = scale
        direction = self.polar(momentum, group)
        lr = group["lr"]
        if upstream:
            effective_lr = lr * scale
            actual_lr = (effective_lr * (0.2 * math.sqrt(max(grad.shape)))).clamp(max=1)
            if group["method"] != "svd" and group["precision"] == "bf16":
                direction = (direction.bfloat16() * actual_lr.bfloat16()).float()
            else:
                direction *= actual_lr
            return direction / lr if lr else direction, effective_lr.clamp(max=1)
        return direction * scale * self.controlled_scale(direction, group), lr
