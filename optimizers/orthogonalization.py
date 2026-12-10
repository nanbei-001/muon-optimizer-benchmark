import torch


def orthogonalize(matrix, method="quintic", steps=5, precision="fp32", eps=1e-7):
    if matrix.ndim != 2 or not matrix.numel():
        raise ValueError("Expected a non-empty two-dimensional matrix")
    if steps < 0 or precision not in {"fp32", "bf16"}:
        raise ValueError("Invalid orthogonalization settings")

    with torch.autocast(matrix.device.type, enabled=False):
        value = matrix.float()
        if method == "svd":
            left, sigma, right = torch.linalg.svd(value, full_matrices=False)
            tolerance = sigma[0] * max(value.shape) * torch.finfo(value.dtype).eps
            return (left * (sigma > tolerance)) @ right

        if method not in {"cubic", "quintic"}:
            raise ValueError(f"Unknown orthogonalization method: {method}")
        if precision == "bf16":
            value = value.bfloat16()
        transposed = value.shape[0] > value.shape[1]
        if transposed:
            value = value.mT
        value = value / (value.norm() + eps)
        for _ in range(steps):
            gram = value @ value.mT
            if method == "cubic":
                value = 1.5 * value - 0.5 * (gram @ value)
            else:
                polynomial = -4.7750 * gram + (2.0315 * gram) @ gram
                value = 3.4445 * value + polynomial @ value
        return value.mT if transposed else value
