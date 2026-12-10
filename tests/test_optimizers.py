import copy

import pytest
import torch

from optimizers.registry import MATRIX_OPTIMIZERS, build_optimizer


@pytest.mark.parametrize("name", MATRIX_OPTIMIZERS)
@pytest.mark.parametrize("shape", [(4, 4), (7, 3), (3, 7)])
def test_steps_decay_schedule_state(name, shape):
    rng = torch.Generator().manual_seed(42)
    parameter = torch.nn.Parameter(torch.ones(shape))
    optimizer = build_optimizer(name, [{"params": [parameter], "lr": 0.05}], 0.1,
                                weight_decay=0.2, mode="controlled")
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
    parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    torch.testing.assert_close(parameter, torch.full_like(parameter, 0.99))
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.025)

    gradient = torch.randn(shape, generator=rng)
    parameter.grad = gradient
    optimizer.step()
    state = optimizer.state[parameter]
    torch.testing.assert_close(state["momentum_buffer"], gradient * 0.05)
    if name == "namo":
        torch.testing.assert_close(state["second_moment"], 0.01 * gradient.norm().square())
    if name == "muon2":
        torch.testing.assert_close(state["second_moment"], 0.05 * gradient.square())
    if name == "normuon":
        assert state["second_moment"].shape == (shape[0], 1)
    if name == "adamuon":
        assert state["second_moment"].shape == shape
    restored_param = torch.nn.Parameter(parameter.detach().clone())
    restored = build_optimizer(name, [restored_param], 0.5)
    restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for _ in range(3):
        next_gradient = torch.randn(shape, generator=rng)
        parameter.grad = next_gradient.clone()
        restored_param.grad = next_gradient.clone()
        optimizer.step()
        restored.step()
        torch.testing.assert_close(parameter, restored_param)
        assert parameter.isfinite().all()


@pytest.mark.parametrize("name", MATRIX_OPTIMIZERS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_bfloat16(name):
    parameter = torch.nn.Parameter(torch.randn(9, 5, device="cuda"))
    optimizer = build_optimizer(name, [parameter], 0.002, precision="bf16")
    for _ in range(4):
        parameter.grad = torch.randn_like(parameter)
        optimizer.step()
    assert torch.isfinite(parameter).all()
