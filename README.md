# seedmind-core

PyTorch implementation of the SeedMind architecture. Contains all core modules (GSC, FEE, RSA, ESM, ABC), model classes, and the training harness.

## Structure

```
seedmind-core/
├── src/seedmind/       # Core modules: gsc, fee, rsa, esm, abc, model, trainer, utils
├── configs/            # YAML configs per model size (micro, small, base, large)
├── tests/              # Unit + integration tests (pytest)
└── scripts/            # Data download & training entry points
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

## Running tests

```bash
pytest tests/ -v
```

## Modules

| Module | Description |
|---|---|
| `gsc.py` | Genetic Seed Core — bounded-norm seed matrix with contractivity projection |
| `fee.py` | Fractal Expansion Engine — IFS-based seed expansion via a fixed orthogonal chaos matrix |
| `rsa.py` | Resonant Sparse Attention — LSH-bucketed sparse attention on FFT-magnitude features |
| `esm.py` | Echo State Memory — leaky-integrator reservoir computing module |
| `abc.py` | Adaptive Bit Compression — magnitude-tiered weight quantization (8/4/2-bit) |
| `model.py` | Full SeedMind model assembly (Micro/Small/Base/Large) |
| `trainer.py` | Training loop, optimizer setup, gradient projection |
| `utils.py` | Shared helpers: contractivity projection, spectral radius scaling |

See `configs/*.yaml` for per-size hyperparameters.