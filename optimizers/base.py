import math

import torch

from .orthogonalization import orthogonalize


class MatrixOptimizer(torch.optim.Optimizer):
    defaults_beta2 = 0.95
    defaults_eps = 1e-8

    def __init__(self, params, lr=0.02, weight_decay=0.0, beta1=0.95, beta2=None,
                 eps=None, mode="paper", method="quintic", ns_steps=5, precision="fp32",
                 nesterov=None, sign_transform=True, source="paper", **variant):
        if mode not in {"paper", "controlled"} or source not in {"paper", "upstream"}:
            raise ValueError("Invalid optimizer mode or source")
        beta2 = self.defaults_beta2 if beta2 is None else beta2
        eps = self.defaults_eps if eps is None else eps
        if lr < 0 or weight_decay < 0 or eps <= 0 or not all(0 <= b < 1 for b in (beta1, beta2)):
            raise ValueError("Invalid optimizer hyperparameters")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, beta1=beta1,
                                     beta2=beta2, eps=eps, mode=mode, method=method,
                                     ns_steps=ns_steps, precision=precision, source=source,
                                     nesterov=nesterov, sign_transform=sign_transform, **variant))

    def add_param_group(self, group):
        params = group["params"]
        group["params"] = [params] if isinstance(params, torch.Tensor) else list(params)
        if any(p.ndim != 2 or not p.is_floating_point() or not p.numel() for p in group["params"]):
            raise ValueError("Matrix optimizers expect non-empty floating-point matrices")
        super().add_param_group(group)

    @staticmethod
    def momentum(grad, state, group, *, raw=False, nesterov=False):
        beta = group["beta1"]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(grad)
        buffer = state["momentum_buffer"]
        if raw:
            buffer.mul_(beta).add_(grad)
        else:
            buffer.lerp_(grad, 1 - beta)
        if group["nesterov"] is not None:
            nesterov = group["nesterov"]
        if not nesterov:
            return buffer
        return grad.add(buffer, alpha=beta) if raw else grad.lerp(buffer, beta)

    @staticmethod
    def second(sample, state, group, beta=None):
        if "second_moment" not in state:
            state["second_moment"] = torch.zeros_like(sample)
        beta = group["beta2"] if beta is None else beta
        return state["second_moment"].lerp_(sample, 1 - beta)

    @staticmethod
    def polar(matrix, group):
        result = orthogonalize(matrix, group["method"], group["ns_steps"], group["precision"])
        return result.float()

    @staticmethod
    def controlled_scale(direction, group):
        rows, cols = direction.shape
        return math.sqrt(max(1, rows / cols)) if group["mode"] == "controlled" else 1.0

    @staticmethod
    def rms_align(direction, eps):
        return direction * (0.2 * math.sqrt(direction.numel()) / (direction.norm() + eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise ValueError("Sparse gradients are unsupported")
                state = self.state[parameter]
                state["step"] = state.get("step", 0) + 1
                direction, decay_lr = self.direction(parameter.grad.float(), state, group)
                parameter.mul_(1 - decay_lr * group["weight_decay"])
                parameter.add_(direction, alpha=-group["lr"])
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for stored, group in zip(state_dict["param_groups"], self.param_groups):
            for index, parameter in zip(stored["params"], group["params"]):
                for key, value in state_dict["state"].get(index, {}).items():
                    if isinstance(value, torch.Tensor):
                        self.state[parameter][key] = value.to(device=parameter.device, dtype=torch.float32)
