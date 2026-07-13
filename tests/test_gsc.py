import torch
import numpy as np
import pytest

from seedmind.gsc import GeneticSeedCore


def test_gsc_initialization_shape():
    ds = 64
    gsc = GeneticSeedCore(ds=ds, alpha=0.7, gamma=0.95)
    assert gsc.S.shape == (ds, ds)


def test_gsc_initialization_bound():
    ds = 128
    alpha = 0.7
    gsc = GeneticSeedCore(ds=ds, alpha=alpha, gamma=0.95)
    bound = alpha / (ds ** 0.5)
    assert torch.all(gsc.S <= bound + 1e-6)
    assert torch.all(gsc.S >= -bound - 1e-6)


def test_gsc_projection_enforces_gamma():
    ds, gamma, alpha = 128, 0.95, 0.7
    gsc = GeneticSeedCore(ds=ds, alpha=alpha, gamma=gamma)

    raw_norm = gsc.get_frobenius_norm().item()
    # With these defaults, raw norm should exceed gamma pre-projection
    assert raw_norm > 0

    gsc.project()
    proj_norm = gsc.get_frobenius_norm().item()
    assert proj_norm <= gamma + 1e-6


def test_gsc_projection_noop_when_under_gamma():
    ds = 32
    gsc = GeneticSeedCore(ds=ds, alpha=0.01, gamma=0.95)  # tiny alpha -> small raw norm
    pre_norm = gsc.get_frobenius_norm().item()
    gsc.project()
    post_norm = gsc.get_frobenius_norm().item()
    assert pytest.approx(pre_norm, rel=1e-5) == post_norm


def test_gsc_project_returns_self():
    gsc = GeneticSeedCore(ds=16)
    result = gsc.project()
    assert result is gsc