import torch
import pytest

from seedmind.rsa import ResonantSparseAttention, MultiHeadRSA


def test_rsa_output_shape():
    torch.manual_seed(0)
    rsa = ResonantSparseAttention(d_k=64, min_bsize=64)
    Q = torch.randn(2, 128, 64)
    K = torch.randn(2, 128, 64)
    V = torch.randn(2, 128, 64)

    out = rsa(Q, K, V)
    assert out.shape == Q.shape


def test_rsa_no_nans():
    torch.manual_seed(0)
    rsa = ResonantSparseAttention(d_k=64, min_bsize=64)
    Q = torch.randn(2, 128, 64)
    K = torch.randn(2, 128, 64)
    V = torch.randn(2, 128, 64)

    out = rsa(Q, K, V)
    assert not torch.isnan(out).any()


def test_rsa_multiple_sequence_lengths():
    torch.manual_seed(0)
    rsa = ResonantSparseAttention(d_k=32, min_bsize=32)
    for n in [64, 256, 1000]:  # 1000 is not a clean multiple of min_bsize -> tests padding logic
        Q = torch.randn(1, n, 32)
        K = torch.randn(1, n, 32)
        V = torch.randn(1, n, 32)
        out = rsa(Q, K, V)
        assert out.shape == (1, n, 32)
        assert not torch.isnan(out).any()


def test_rsa_multi_hash_averaging():
    torch.manual_seed(0)
    rsa = ResonantSparseAttention(d_k=32, min_bsize=32, n_hashes=3)
    Q = torch.randn(1, 128, 32)
    K = torch.randn(1, 128, 32)
    V = torch.randn(1, 128, 32)
    out = rsa(Q, K, V)
    assert out.shape == Q.shape
    assert not torch.isnan(out).any()


def test_n_buckets_for_reasonable():
    rsa = ResonantSparseAttention(d_k=64, min_bsize=64)
    n_buckets = rsa._n_buckets_for(512)
    assert n_buckets >= 1


def test_multihead_rsa_output_shape():
    torch.manual_seed(0)
    mh = MultiHeadRSA(d_e=512, n_heads=8, min_bsize=64)
    Q = torch.randn(2, 128, 512)
    K = torch.randn(2, 128, 512)
    V = torch.randn(2, 128, 512)

    out = mh(Q, K, V)
    assert out.shape == Q.shape


def test_multihead_rsa_no_nans():
    torch.manual_seed(0)
    mh = MultiHeadRSA(d_e=512, n_heads=8, min_bsize=64)
    Q = torch.randn(2, 128, 512)
    out = mh(Q, Q, Q)
    assert not torch.isnan(out).any()


def test_multihead_rsa_requires_divisible_dims():
    with pytest.raises(AssertionError):
        MultiHeadRSA(d_e=513, n_heads=8)  # 513 not divisible by 8