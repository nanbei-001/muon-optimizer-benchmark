import torch

from .base import MatrixOptimizer


class AdaMuon(MatrixOptimizer):
    def direction(self, grad, state, group):
        paper = group["mode"] == "paper"
        upstream = paper and group["source"] == "upstream"
        momentum = self.momentum(grad, state, group, raw=paper, nesterov=upstream)
        value = momentum.sign() if group["sign_transform"] else momentum
        polar = self.polar(value, group)
        if upstream and group["precision"] == "bf16":
            polar = polar.bfloat16()
            if "second_moment" not in state:
                state["second_moment"] = torch.zeros_like(polar, dtype=torch.float32)
            previous = state["second_moment"].bfloat16()
            previous.mul_(group["beta1"]).addcmul_(polar, polar, value=1 - group["beta1"])
            state["second_moment"] = previous.float()
            direction = polar / (previous.sqrt() + group["eps"])
            return self.rms_align(direction, group["eps"]).float(), group["lr"]

        variance = self.second(polar.square(), state, group, beta=group["beta1"] if paper else None)
        direction = polar / (variance.sqrt() + group["eps"])
        if paper:
            direction = self.rms_align(direction, group["eps"])
        else:
            direction *= self.controlled_scale(direction, group)
        return direction, group["lr"]
