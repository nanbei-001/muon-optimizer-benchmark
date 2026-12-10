import pytest
import torch

from objectives import PROBLEMS, problem, spectrum_matrix
from utils.seed import generator


@pytest.mark.parametrize("name", PROBLEMS)
def test_analytic_gradient(name):
    objective, inputs, minimum = problem(name, 8, 42, torch.device("cpu"))
    weights = [value.requires_grad_(True) for value in inputs]
    value, gradients, error = objective(*weights)
    expected = torch.autograd.grad(value, weights)
    assert value.item() >= minimum - 1e-5
    assert error >= 0
    for actual, reference in zip(gradients, expected):
        torch.testing.assert_close(actual, reference)


def test_condition():
    values = torch.linalg.svdvals(spectrum_matrix((12, 9), 100, generator(42), "cpu"))
    torch.testing.assert_close(values[0], torch.tensor(1.0))
    torch.testing.assert_close(values[0] / values[-1], torch.tensor(100.0))
