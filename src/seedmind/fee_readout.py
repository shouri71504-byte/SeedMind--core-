"""
FEE -> ESM Readout Bridge
===========================
TODO (unresolved design question): connect this to the REAL FractalExpansionEngine
in fee.py (torch, operates on a d_s x d_s seed via IFS: T(M) = M*M + tanh(M@C+b)).

Currently this is a STUB. It does NOT call the real FEE — it generates a random
matrix, matching the placeholder behavior in the original ESM draft. The real
FEE produces a d_s x d_s tensor; ESM needs an arbitrary rows x cols matrix
(default 512 x 4096). Someone needs to decide: tile the IFS output, project it,
or reshape/pad a d_s x d_s expansion into the target shape.

Do not treat "W_out_source: FEE" in any report as literally true until this
stub is replaced with a real bridge to fee.FractalExpansionEngine.
"""
import numpy as np


def generate_readout_matrix(
    rows: int,
    cols: int,
    seed_dim: int = 8,
    seed: int = 42,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    STUB implementation. Returns a random matrix of shape (rows, cols).
    Replace with a real call into fee.FractalExpansionEngine once the
    dimension-bridging design is finalized.
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(rows, cols)).astype(dtype)
