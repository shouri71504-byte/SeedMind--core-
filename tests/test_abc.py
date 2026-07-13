import torch
import pytest

from seedmind.abc import AdaptiveBitCompression, FEEWithABC


@pytest.fixture
def sample_weight():
    torch.manual_seed(42)
    return torch.randn(256, 256)


def test_abc_output_shape(sample_weight):
    abc = AdaptiveBitCompression(use_ema=True)
    out = abc(sample_weight)
    assert out.shape == sample_weight.shape


def test_abc_output_no_nans(sample_weight):
    abc = AdaptiveBitCompression(use_ema=True)
    out = abc(sample_weight)
    assert not torch.isnan(out).any()


def test_abc_invalid_percentiles_raise():
    with pytest.raises(ValueError):
        AdaptiveBitCompression(top_pct=0.6, mid_pct=0.5)  # sums >= 1


def test_abc_compression_stats_percentages_sum_to_100(sample_weight):
    abc = AdaptiveBitCompression(use_ema=True)
    abc.train()
    abc(sample_weight)  # populate EMA
    stats = abc.compression_stats(sample_weight)
    total_pct = stats["pct_8bit"] + stats["pct_4bit"] + stats["pct_2bit"]
    assert pytest.approx(total_pct, rel=1e-3) == 100.0


def test_abc_compression_ratio_greater_than_one(sample_weight):
    abc = AdaptiveBitCompression(use_ema=True)
    abc.train()
    abc(sample_weight)
    stats = abc.compression_stats(sample_weight)
    assert stats["compression_ratio"] > 1.0  # should compress vs fp32


def test_abc_ema_updates_after_forward(sample_weight):
    abc = AdaptiveBitCompression(use_ema=True)
    abc.train()
    assert not abc._ema_initialised
    abc(sample_weight)
    assert abc._ema_initialised
    assert not torch.isnan(abc.ema_high)
    assert not torch.isnan(abc.ema_mid)


def test_abc_eval_mode_uses_ema(sample_weight):
    abc = AdaptiveBitCompression(use_ema=True)
    abc.train()
    abc(sample_weight)  # populate EMA
    abc.eval()
    out = abc(sample_weight)  # should use EMA thresholds, not crash
    assert out.shape == sample_weight.shape


def test_abc_large_tensor_uses_safe_sampling():
    # Exceeds torch.quantile's 16M element limit
    torch.manual_seed(0)
    big_weight = torch.randn(5000, 5000)  # 25M elements
    abc = AdaptiveBitCompression(use_ema=False)
    out = abc(big_weight)
    assert out.shape == big_weight.shape
    assert not torch.isnan(out).any()


def test_fee_with_abc_wraps_tensor_output():
    class DummyFEE(torch.nn.Module):
        def forward(self, x):
            return torch.randn(64, 64)

    wrapped = FEEWithABC(DummyFEE())
    out = wrapped(torch.zeros(1))
    assert out.shape == (64, 64)


def test_fee_with_abc_wraps_dict_output():
    class DummyFEEDict(torch.nn.Module):
        def forward(self, x):
            return {"w1": torch.randn(32, 32), "w2": torch.randn(16, 16)}

    wrapped = FEEWithABC(DummyFEEDict())
    out = wrapped(torch.zeros(1))
    assert set(out.keys()) == {"w1", "w2"}
    assert out["w1"].shape == (32, 32)
    assert out["w2"].shape == (16, 16)