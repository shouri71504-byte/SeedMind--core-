import torch
import pytest

from seedmind.gsc import GeneticSeedCore
from seedmind.fee import FractalExpansionEngine


def test_fee_chaos_matrix_shape():
    ds = 64
    fee = FractalExpansionEngine(ds=ds)
    assert fee.C.shape == (ds, ds)


def test_fee_chaos_matrix_orthogonal():
    ds = 64
    fee = FractalExpansionEngine(ds=ds)
    ortho_error = fee.check_orthogonality()
    assert ortho_error < 1e-4


def test_fee_bias_shape():
    ds = 64
    fee = FractalExpansionEngine(ds=ds, use_bias=True, bias_scale=0.01)
    assert fee.b.shape == (ds,)


def test_fee_bias_disabled_is_zero():
    ds = 32
    fee = FractalExpansionEngine(ds=ds, use_bias=False)
    assert torch.all(fee.b == 0)


def test_fee_T_output_shape():
    ds = 32
    fee = FractalExpansionEngine(ds=ds)
    M = torch.randn(ds, ds)
    out = fee.T(M)
    assert out.shape == (ds, ds)


def test_fee_expand_returns_correct_number_of_norms():
    ds, iterations = 32, 4
    gsc = GeneticSeedCore(ds=ds, alpha=0.7, gamma=0.95).project()
    fee = FractalExpansionEngine(ds=ds)

    _, norms = fee.expand(gsc.get_seed(), num_iterations=iterations)
    assert len(norms) == iterations + 1  # includes iteration 0 (pre-expansion)


def test_fee_expand_no_nans():
    ds = 32
    gsc = GeneticSeedCore(ds=ds, alpha=0.7, gamma=0.95).project()
    fee = FractalExpansionEngine(ds=ds)

    M_final, norms = fee.expand(gsc.get_seed(), num_iterations=4)
    assert not torch.isnan(M_final).any()
    assert all(not (n != n) for n in norms)  # NaN check without numpy