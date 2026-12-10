import pytest
import torch

from optimizers.orthogonalization import orthogonalize


@pytest.mark.parametrize("shape", [(5, 5), (9, 4), (4, 9)])
def test_polar(shape):
    matrix = torch.randn(shape, generator=torch.Generator().manual_seed(42))
    polar = orthogonalize(matrix, "svd")
    oriented = polar if shape[0] <= shape[1] else polar.T
    torch.testing.assert_close(oriented @ oriented.T, torch.eye(min(shape)), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(orthogonalize(matrix, "cubic", 45), polar, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("method", ["svd", "cubic", "quintic"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_degenerate(method, device):
    zero = torch.zeros(5, 3, device=device)
    assert torch.count_nonzero(orthogonalize(zero, method)) == 0
    rank_one = zero.clone()
    rank_one[0, 0] = 1e-25
    out = orthogonalize(rank_one, method, 5)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[1:]) == 0
    assert torch.count_nonzero(out[:, 1:]) == 0
