import numpy as np
import pytest

from seedmind.esm import EchoStateMemory, SeedMindESMModule


@pytest.fixture
def small_esm():
    # Small dims so tests run fast; not the full 4096/512 spec
    return EchoStateMemory(
        reservoir_size=256,
        input_dim=32,
        output_dim=32,
        spectral_radius=0.95,
        sparsity=0.05,
        leak_rate=0.01,
        fee_seed_dim=8,
        seed=42,
    )


def test_esm_reservoir_shape(small_esm):
    assert small_esm.W_r.shape == (256, 256)


def test_esm_input_matrix_shape(small_esm):
    assert small_esm.W_in.shape == (256, 32)


def test_esm_readout_shape(small_esm):
    assert small_esm.W_out.shape == (32, 256)


def test_esm_spectral_radius_close_to_target(small_esm):
    rho = small_esm.compute_spectral_radius()
    assert abs(rho - 0.95) < 0.05


def test_esm_step_output_shape(small_esm):
    x_t = np.random.default_rng(0).standard_normal(32).astype(np.float32)
    c_t = small_esm.step(x_t)
    assert c_t.shape == (32,)


def test_esm_step_no_nans(small_esm):
    x_t = np.random.default_rng(0).standard_normal(32).astype(np.float32)
    c_t = small_esm.step(x_t)
    assert not np.isnan(c_t).any()


def test_esm_reset_state(small_esm):
    x_t = np.random.default_rng(0).standard_normal(32).astype(np.float32)
    small_esm.step(x_t)
    assert np.linalg.norm(small_esm.h) > 0
    small_esm.reset_state()
    assert np.linalg.norm(small_esm.h) == 0


def test_esm_forward_alias_matches_step(small_esm):
    x_t = np.random.default_rng(1).standard_normal(32).astype(np.float32)
    small_esm2 = EchoStateMemory(
        reservoir_size=256, input_dim=32, output_dim=32, seed=42
    )
    out_step = small_esm.step(x_t)
    out_fwd = small_esm2.forward(x_t)
    np.testing.assert_allclose(out_step, out_fwd, rtol=1e-5)


def test_seedmind_esm_module_wrapper(small_esm):
    module = SeedMindESMModule(small_esm)
    x_t = np.random.default_rng(2).standard_normal(32).astype(np.float32)
    out = module.forward(x_t)
    assert out.shape == (32,)
    assert module.step_count == 1


def test_seedmind_esm_module_reset(small_esm):
    module = SeedMindESMModule(small_esm)
    x_t = np.random.default_rng(3).standard_normal(32).astype(np.float32)
    module.forward(x_t)
    module.reset()
    assert module.step_count == 0
    assert np.linalg.norm(module.get_state()) == 0