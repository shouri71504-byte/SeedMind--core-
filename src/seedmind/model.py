"""
Full SeedMind model assembly (Micro, Small, Base, Large).

Wires together:
- GSC (seed) + FEE (IFS expansion) + ABC (compression) -> generates the
  weight matrix used inside each block's feed-forward layer.
- RSA (multi-head) -> sequence mixing / attention replacement.
- ESM -> a fixed, non-trainable memory signal added to the residual stream
  (see caveats below).

IMPORTANT DESIGN NOTES / KNOWN CAVEATS
---------------------------------------
1. ESM is NumPy-based (see esm.py), not PyTorch, so it is NOT differentiable.
   Its contribution is treated as a fixed memory signal: we detach before
   feeding into ESM, run it, then pass the (non-differentiable) context
   vectors through a trainable `out_proj` so the model can still learn how
   much to use the memory signal, even though gradients don't flow into the
   reservoir or W_out themselves. This matches standard reservoir-computing
   practice (the reservoir is usually not trained via backprop).

2. ESM always runs on CPU via NumPy regardless of the model's device. If you
   move the model to GPU, the memory adapter will still round-trip through
   CPU/NumPy each forward pass. Fine for now; a performance concern later.

3. ABC's `_fake_quantise` uses `.round()`, which has ~zero gradient almost
   everywhere in PyTorch. This means gradients flowing back through the
   FEE-generated FFN weight into the GSC seed are largely blocked by the
   ABC step as currently implemented (no straight-through estimator). Not
   fixed here — flagged for the team, since it affects whether GSC seeds
   actually learn anything via this path.

4. GSC seed projection (`gsc.project()`, enforcing ||S||_F <= gamma) is NOT
   called automatically during forward/backward. Call
   `model.project_seeds()` after each optimizer.step() in trainer.py, so
   contractivity is enforced at the right point in the training loop
   (matches the org doc's description of trainer.py owning "gradient
   projection").
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from seedmind.gsc import GeneticSeedCore
from seedmind.fee import FractalExpansionEngine
from seedmind.rsa import MultiHeadRSA
from seedmind.abc import AdaptiveBitCompression
from seedmind.esm import EchoStateMemory


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class SeedMindConfig:
    # model
    d_e: int = 128
    vocab_size: int = 1000
    n_layers: int = 2
    n_heads: int = 4

    # gsc
    d_s: int = 128
    gsc_alpha: float = 0.7
    gsc_gamma: float = 0.95

    # fee
    fee_K: int = 4
    fee_use_bias: bool = True
    fee_bias_scale: float = 0.01

    # rsa
    rsa_d_freq: int = 32
    rsa_min_bsize: int = 32
    rsa_n_hashes: int = 1

    # esm
    esm_reservoir_size: int = 256
    esm_input_dim: int = 128
    esm_output_dim: int = 128
    esm_leak_rate: float = 0.01
    esm_spectral_radius: float = 0.95
    esm_sparsity: float = 0.05
    esm_fee_seed_dim: int = 8

    # abc
    abc_use_ema: bool = True
    abc_ema_momentum: float = 0.99
    abc_top_pct: float = 0.05
    abc_mid_pct: float = 0.25

    seed: Optional[int] = 42

    @classmethod
    def from_yaml(cls, path: str) -> "SeedMindConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        return cls(
            d_e=raw["model"]["d_e"],
            vocab_size=raw["model"]["vocab_size"],
            n_layers=raw["model"]["n_layers"],
            n_heads=raw["model"]["n_heads"],
            d_s=raw["gsc"]["d_s"],
            gsc_alpha=raw["gsc"]["alpha"],
            gsc_gamma=raw["gsc"]["gamma"],
            fee_K=raw["fee"]["K"],
            fee_use_bias=raw["fee"]["use_bias"],
            fee_bias_scale=raw["fee"]["bias_scale"],
            rsa_d_freq=raw["rsa"]["d_freq"],
            rsa_min_bsize=raw["rsa"]["min_bsize"],
            rsa_n_hashes=raw["rsa"]["n_hashes"],
            esm_reservoir_size=raw["esm"]["reservoir_size"],
            esm_input_dim=raw["esm"]["input_dim"],
            esm_output_dim=raw["esm"]["output_dim"],
            esm_leak_rate=raw["esm"]["leak_rate"],
            esm_spectral_radius=raw["esm"]["spectral_radius"],
            esm_sparsity=raw["esm"]["sparsity"],
            esm_fee_seed_dim=raw["esm"]["fee_seed_dim"],
            abc_use_ema=raw["abc"]["use_ema"],
            abc_ema_momentum=raw["abc"]["ema_momentum"],
            abc_top_pct=raw["abc"]["top_pct"],
            abc_mid_pct=raw["abc"]["mid_pct"],
        )


# ---------------------------------------------------------------------------
# FEE-generated feed-forward layer
# ---------------------------------------------------------------------------

class FEEGeneratedFFN(nn.Module):
    """
    Feed-forward layer whose (d_s x d_s) weight matrix is generated fresh
    each forward pass by: GSC seed -> FEE IFS expansion -> ABC compression.
    """

    def __init__(self, config: SeedMindConfig):
        super().__init__()
        self.gsc = GeneticSeedCore(ds=config.d_s, alpha=config.gsc_alpha, gamma=config.gsc_gamma)
        self.gsc.project()  # enforce contractivity once at init

        self.fee = FractalExpansionEngine(
            ds=config.d_s, use_bias=config.fee_use_bias, bias_scale=config.fee_bias_scale
        )
        self.K = config.fee_K

        self.abc = AdaptiveBitCompression(
            use_ema=config.abc_use_ema,
            ema_momentum=config.abc_ema_momentum,
            top_pct=config.abc_top_pct,
            mid_pct=config.abc_mid_pct,
        )

        self.in_proj = nn.Linear(config.d_e, config.d_s)
        self.out_proj = nn.Linear(config.d_s, config.d_e)

    def generate_weight(self) -> torch.Tensor:
        seed = self.gsc.get_seed()
        M, _ = self.fee.expand(seed, num_iterations=self.K)
        W = self.abc(M)
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)                    # (B, N, d_s)
        W = self.generate_weight()              # (d_s, d_s)
        h = torch.matmul(h, W)                   # (B, N, d_s)
        h = F.gelu(h)
        return self.out_proj(h)                    # (B, N, d_e)


# ---------------------------------------------------------------------------
# SeedMind transformer-style block
# ---------------------------------------------------------------------------

class SeedMindBlock(nn.Module):
    def __init__(self, config: SeedMindConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_e)
        self.rsa = MultiHeadRSA(
            d_e=config.d_e,
            n_heads=config.n_heads,
            n_hashes=config.rsa_n_hashes,
            d_freq=config.rsa_d_freq,
            min_bsize=config.rsa_min_bsize,
        )
        self.ln2 = nn.LayerNorm(config.d_e)
        self.ffn = FEEGeneratedFFN(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.rsa(h, h, h)
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# ESM memory adapter (non-differentiable memory signal)
# ---------------------------------------------------------------------------

class ESMMemoryAdapter(nn.Module):
    """
    Wraps EchoStateMemory (NumPy, non-differentiable) and feeds its context
    vectors through a trainable projection back into the model's residual
    stream. See module-level docstring caveat #1.
    """

    def __init__(self, config: SeedMindConfig):
        super().__init__()
        assert config.esm_input_dim == config.d_e, (
            "esm_input_dim must equal d_e so no extra projection is needed "
            "before feeding tokens into the reservoir."
        )
        self.esm = EchoStateMemory(
            reservoir_size=config.esm_reservoir_size,
            input_dim=config.esm_input_dim,
            output_dim=config.esm_output_dim,
            spectral_radius=config.esm_spectral_radius,
            sparsity=config.esm_sparsity,
            leak_rate=config.esm_leak_rate,
            fee_seed_dim=config.esm_fee_seed_dim,
            seed=config.seed,
        )
        self.out_proj = nn.Linear(config.esm_output_dim, config.d_e)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, d_e) torch tensor (will be detached internally — see caveat).
        Returns: (B, N, d_e) torch tensor, trainable via out_proj only.
        """
        B, N, _ = x.shape
        x_np = x.detach().cpu().numpy()

        contexts = torch.zeros(B, N, self.esm.D_out, dtype=x.dtype)
        for b in range(B):
            self.esm.reset_state()
            for t in range(N):
                c_t = self.esm.step(x_np[b, t])
                contexts[b, t] = torch.from_numpy(c_t)

        contexts = contexts.to(x.device)
        return self.out_proj(contexts)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class SeedMindModel(nn.Module):
    def __init__(self, config: SeedMindConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_e)
        self.memory_adapter = ESMMemoryAdapter(config)
        self.blocks = nn.ModuleList([SeedMindBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_e)
        self.lm_head = nn.Linear(config.d_e, config.vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: (B, N) long tensor
        Returns logits: (B, N, vocab_size)
        """
        x = self.token_embedding(token_ids)          # (B, N, d_e)
        x = x + self.memory_adapter(x)                  # add fixed memory signal
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)

    def project_seeds(self) -> None:
        """
        Enforce GSC contractivity on every block's seed. Call this after
        each optimizer.step() in trainer.py — NOT during forward/backward.
        """
        for block in self.blocks:
            block.ffn.gsc.project()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_model_from_yaml(path: str) -> SeedMindModel:
    config = SeedMindConfig.from_yaml(path)
    return SeedMindModel(config)
