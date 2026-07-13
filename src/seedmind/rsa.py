"""
Resonant Sparse Attention (RSA)

LSH-bucketed sparse attention using FFT-magnitude projections to assign
tokens to buckets, then performing dense scaled-dot-product-attention
within each bucket.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Hyper-parameters ─────────────────────────────────────────────────────────
_EPS = 0.001        # kept for API compatibility; not used internally
_N_HASHES = 1        # >1 hurts speedup without accuracy gain in practice
_FFT_DIM = 32        # d_freq: dimension of FFT-magnitude projection
_MIN_BSIZE = 64      # tokens per bucket  (key tuning knob)


class ResonantSparseAttention(nn.Module):

    def __init__(
        self,
        d_k: int = 64,
        eps: float = _EPS,
        n_hashes: int = _N_HASHES,
        d_freq: int = _FFT_DIM,
        min_bsize: int = _MIN_BSIZE,
    ):
        super().__init__()
        self.d_k = d_k
        self.eps = eps
        self.n_hashes = n_hashes
        self.d_freq = d_freq
        self.min_bsize = min_bsize

        fft_in = d_k // 2 + 1           # rfft output length along d_k
        self.freq_proj = nn.Linear(fft_in, d_freq, bias=False)

    # ── Helpers ───────────────────────────────────────────────────────────
    def _n_buckets_for(self, N: int) -> int:
        b_size = max(self.min_bsize, N // max(1, N // self.min_bsize))
        return max(1, N // b_size)

    @staticmethod
    def _fft_magnitude(x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        mag = torch.fft.rfft(x.float(), dim=-1).abs()   # (B, N, d_k//2+1)
        return mag.to(orig_dtype)

    def _freq_features(self, Q: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
        mag = 0.5 * (self._fft_magnitude(Q) + self._fft_magnitude(K))  # (B,N,fft_in)
        return self.freq_proj(mag)                                      # (B,N,d_freq)

    def _lsh_buckets(
        self,
        freq_feats: torch.Tensor,   # (B, N, d_freq)
        seed: int = 0,
        n_buckets: int = 64,
    ) -> torch.Tensor:              # (B, N)  int64 in [0, n_buckets)
        B, N, D = freq_feats.shape
        half = max(1, n_buckets // 2)

        gen = torch.Generator(device=freq_feats.device).manual_seed(seed)
        R = torch.randn(
            D, half,
            device=freq_feats.device,
            dtype=freq_feats.dtype,
            generator=gen,
        )

        proj = freq_feats @ R                            # (B, N, half)
        bits = (proj > 0).long()
        pows = (2 ** torch.arange(half, device=freq_feats.device)
                ).unsqueeze(0).unsqueeze(0)
        return (bits * pows).sum(-1) % n_buckets

    def _attend_in_buckets(
        self,
        Q: torch.Tensor,   # (B, N, D)
        K: torch.Tensor,
        V: torch.Tensor,
        bucket_ids: torch.Tensor,   # (B, N) int64
    ) -> torch.Tensor:              # (B, N, D)
        B, N, D = Q.shape
        n_b = int(bucket_ids.max().item()) + 1
        b_size = max(self.min_bsize, N // max(1, n_b))

        # 1. Sort tokens by bucket id
        sorted_ids = torch.argsort(bucket_ids, dim=-1)           # (B, N)
        idx_D = sorted_ids.unsqueeze(-1).expand(B, N, D)
        Qs = torch.gather(Q, 1, idx_D)
        Ks = torch.gather(K, 1, idx_D)
        Vs = torch.gather(V, 1, idx_D)

        # 2. Pad to multiple of b_size
        pad = (b_size - N % b_size) % b_size
        if pad > 0:
            Qs = F.pad(Qs, (0, 0, 0, pad))
            Ks = F.pad(Ks, (0, 0, 0, pad))
            Vs = F.pad(Vs, (0, 0, 0, pad))
        N_pad = N + pad
        n_chunks = N_pad // b_size

        # 3. Dense SDPA within each chunk (one fused kernel call)
        Qs_flat = Qs.reshape(B * n_chunks, b_size, D)
        Ks_flat = Ks.reshape(B * n_chunks, b_size, D)
        Vs_flat = Vs.reshape(B * n_chunks, b_size, D)
        out_flat = F.scaled_dot_product_attention(Qs_flat, Ks_flat, Vs_flat)
        out_sorted = out_flat.reshape(B, N_pad, D)[:, :N, :]     # trim padding

        # 4. Un-sort via scatter (avoids second argsort)
        out = torch.empty_like(out_sorted)
        out.scatter_(1, idx_D, out_sorted)
        return out

    # ── Forward ───────────────────────────────────────────────────────────
    def forward(
        self,
        Q: torch.Tensor,   # (B, N, d_k)
        K: torch.Tensor,
        V: torch.Tensor,
    ) -> torch.Tensor:     # (B, N, d_k)
        n_buckets = self._n_buckets_for(Q.shape[1])
        freq_feats = self._freq_features(Q, K)

        if self.n_hashes == 1:
            ids = self._lsh_buckets(freq_feats, seed=0, n_buckets=n_buckets)
            return self._attend_in_buckets(Q, K, V, ids)

        outputs = [
            self._attend_in_buckets(
                Q, K, V,
                self._lsh_buckets(freq_feats, seed=h, n_buckets=n_buckets)
            )
            for h in range(self.n_hashes)
        ]
        return torch.stack(outputs).mean(0)


class MultiHeadRSA(nn.Module):

    def __init__(
        self,
        d_e: int = 512,
        n_heads: int = 8,
        n_hashes: int = 1,
        d_freq: int = _FFT_DIM,
        min_bsize: int = _MIN_BSIZE,
    ):
        super().__init__()
        assert d_e % n_heads == 0, "d_e must be divisible by n_heads"
        self.n_heads = n_heads
        d_k = d_e // n_heads
        self.heads = nn.ModuleList([
            ResonantSparseAttention(
                d_k=d_k, n_hashes=n_hashes,
                d_freq=d_freq, min_bsize=min_bsize,
            )
            for _ in range(n_heads)
        ])

    def forward(
        self,
        Q: torch.Tensor,   # (B, N, d_e)
        K: torch.Tensor,
        V: torch.Tensor,
    ) -> torch.Tensor:     # (B, N, d_e)
        B, N, d_e = Q.shape
        d_k = d_e // self.n_heads

        def split(x):
            return x.reshape(B, N, self.n_heads, d_k).transpose(1, 2)

        Qs, Ks, Vs = split(Q), split(K), split(V)

        outs = [
            head(Qs[:, h], Ks[:, h], Vs[:, h])   # each: (B, N, d_k)
            for h, head in enumerate(self.heads)
        ]
        return torch.stack(outs, dim=2).reshape(B, N, d_e)


# ── Backward-compat alias ─────────────────────────────────────────────────
ResonantSparseAttentionSparse = ResonantSparseAttention
