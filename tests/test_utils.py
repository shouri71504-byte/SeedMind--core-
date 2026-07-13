import torch
import pytest

from seedmind.utils import (
    frobenius_project,
    is_within_contractivity_bound,
    spectral_radius_power_iteration,
    scale_to_spectral_radius,
    project_gradients,
    count_parameters,
)


def test_frobenius_project_shrinks_large_tensor():
    torch.manual_seed(0)
    x = torch.randn(64, 64) * 10  # large norm
    gamma = 1.0
    out = frobenius_project(x, gamma)
    assert torch.norm(out, p='fro').item() <= gamma + 1e-5


def test_frobenius_project_leaves_small_tensor_unchanged():
    torch.manual_seed(0)
    x = torch.randn(8, 8) * 0.001  # tiny norm
    gamma = 1.0
    out = frobenius_project(x, gamma)
    assert torch.allclose(out, x)


def test_frobenius_project_in_place():
    torch.manual_seed(0)
    x = torch.randn(16, 16) * 10
    original_id = id(x)
    frobenius_project(x, gamma=1.0, in_place=True)
    assert id(x) == original_id
    assert torch.norm(x, p='fro').item() <= 1.0 + 1e-5


def test_is_within_contractivity_bound():
    x = torch.eye(4) * 0.5  # norm = 1.0
    assert is_within_contractivity_bound(x, gamma=1.0)
    assert not is_within_contractivity_bound(x, gamma=0.5)


def test_spectral_radius_power_iteration_identity():
    # Identity matrix has spectral radius 1
    I = torch.eye(32)
    rho = spectral_radius_power_iteration(I, num_iters=50)
    assert abs(rho - 1.0) < 1e-3


def test_spectral_radius_power_iteration_diagonal():
    # Diagonal matrix with known max eigenvalue
    d = torch.zeros(10, 10)
    d[0, 0] = 5.0
    for i in range(1, 10):
        d[i, i] = 1.0
    rho = spectral_radius_power_iteration(d, num_iters=100)
    assert abs(rho - 5.0) < 1e-2


def test_scale_to_spectral_radius():
    torch.manual_seed(0)
    M = torch.randn(32, 32)
    target = 0.9
    scaled = scale_to_spectral_radius(M, target_rho=target, num_iters=100)
    rho = spectral_radius_power_iteration(scaled, num_iters=100)
    assert abs(rho - target) < 0.05


def test_project_gradients_clips_norm():
    torch.manual_seed(0)
    param = torch.nn.Parameter(torch.randn(16, 16))
    loss = (param ** 2).sum() * 100  # large gradient
    loss.backward()

    total_norm_before = torch.norm(param.grad, p='fro').item()
    assert total_norm_before > 1.0  # sanity check it's actually large

    project_gradients([param], max_norm=1.0)
    total_norm_after = torch.norm(param.grad, p='fro').item()
    assert total_norm_after <= 1.0 + 1e-4


def test_count_parameters():
    model = torch.nn.Linear(10, 5)  # 10*5 + 5 = 55 params
    assert count_parameters(model) == 55


def test_count_parameters_trainable_only():
    model = torch.nn.Linear(10, 5)
    for p in model.parameters():
        p.requires_grad = False
    assert count_parameters(model, trainable_only=True) == 0
    assert count_parameters(model, trainable_only=False) == 55