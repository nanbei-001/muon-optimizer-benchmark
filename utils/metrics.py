import math

import torch


def combined_norm(values):
    return math.sqrt(sum(value.float().norm().item() ** 2 for value in values))


def optimizer_bytes(optimizers):
    return sum(value.numel() * value.element_size()
               for optimizer in optimizers for state in optimizer.state.values()
               for value in state.values() if isinstance(value, torch.Tensor))


def spectral_metrics(matrix, gradient=None):
    matrix = matrix.float()
    singular = torch.linalg.svdvals(matrix)
    spectral = singular[0].item()
    tolerance = spectral * max(matrix.shape) * torch.finfo(matrix.dtype).eps
    rank = int((singular > tolerance).sum().item())
    fro = matrix.norm().item()
    rows = matrix.norm(dim=1)
    gradient = matrix if gradient is None else gradient
    denominator = fro * gradient.norm().item()
    target = torch.zeros_like(singular)
    target[:rank] = 1
    # The smaller Gram's eigenvalues are squared singular values.
    normalized = singular * (math.sqrt(rank) / fro) if fro else singular
    return dict(singular_values=singular.tolist(), numerical_rank=rank,
                condition=spectral / singular[rank - 1].item() if rank else math.nan,
                spectral_norm=spectral, frobenius_norm=fro, nuclear_norm=singular.sum().item(),
                row_norms=rows.tolist(), row_norm_cv=(rows.std(unbiased=False) / rows.mean()).item()
                if fro else math.nan,
                cosine=(matrix * gradient).sum().item() / denominator if denominator else math.nan,
                spectral_imbalance=(normalized - target).norm().item() / math.sqrt(rank) if rank else 0,
                gram_error=(singular.square() - target).norm().item(),
                normalized_gram_error=(normalized.square() - target).norm().item())
