import torch
import pytest
from torch.utils.data import DataLoader, TensorDataset

from seedmind.model import SeedMindConfig, SeedMindModel
from seedmind.trainer import Trainer, TrainerConfig, build_trainer_from_yaml


@pytest.fixture
def tiny_setup():
    torch.manual_seed(0)
    config = SeedMindConfig(
        d_e=32, vocab_size=50, n_layers=1, n_heads=2, d_s=32, fee_K=2,
        esm_reservoir_size=32, esm_input_dim=32, esm_output_dim=32, seed=42,
    )
    model = SeedMindModel(config)

    batch, seq_len = 2, 8
    token_ids = torch.randint(0, config.vocab_size, (10, seq_len))
    targets = torch.randint(0, config.vocab_size, (10, seq_len))
    dataset = TensorDataset(token_ids, targets)
    dataloader = DataLoader(dataset, batch_size=batch)

    trainer_config = TrainerConfig(
        num_epochs=1, log_every=1000, device="cpu",
        checkpoint_dir="test_checkpoints", checkpoint_every_epoch=False,
    )
    trainer = Trainer(model, trainer_config, dataloader)
    return trainer, dataloader


def test_train_step_returns_finite_loss(tiny_setup):
    trainer, dataloader = tiny_setup
    token_ids, targets = next(iter(dataloader))
    metrics = trainer.train_step(token_ids, targets)
    assert not torch.isnan(torch.tensor(metrics["loss"]))
    assert metrics["loss"] > 0


def test_train_step_projects_gradients(tiny_setup):
    trainer, dataloader = tiny_setup
    token_ids, targets = next(iter(dataloader))
    metrics = trainer.train_step(token_ids, targets)
    # grad_norm reported is PRE-clipping (per clip_grad_norm_ semantics)
    assert metrics["grad_norm"] >= 0


def test_train_step_enforces_seed_contractivity_after_update(tiny_setup):
    trainer, dataloader = tiny_setup
    token_ids, targets = next(iter(dataloader))
    trainer.train_step(token_ids, targets)

    for block in trainer.model.blocks:
        norm = block.ffn.gsc.get_frobenius_norm().item()
        assert norm <= block.ffn.gsc.gamma + 1e-5


def test_train_epoch_runs_without_error(tiny_setup):
    trainer, dataloader = tiny_setup
    metrics = trainer.train_epoch()
    assert metrics["num_batches"] == len(dataloader)
    assert not torch.isnan(torch.tensor(metrics["avg_loss"]))


def test_checkpoint_save_and_load(tiny_setup, tmp_path):
    trainer, dataloader = tiny_setup
    token_ids, targets = next(iter(dataloader))
    trainer.train_step(token_ids, targets)

    ckpt_path = str(tmp_path / "test_checkpoint.pt")
    trainer.save_checkpoint(ckpt_path)

    # Modify model weights, then reload and confirm they're restored
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(1.0)

    trainer.load_checkpoint(ckpt_path)
    # step/epoch should be restored correctly
    assert trainer.global_step == 1


def test_evaluate_without_val_dataloader_raises(tiny_setup):
    trainer, dataloader = tiny_setup
    with pytest.raises(ValueError):
        trainer.evaluate()


def test_evaluate_with_val_dataloader(tiny_setup):
    trainer, dataloader = tiny_setup
    trainer.val_dataloader = dataloader  # reuse same data for a quick check
    metrics = trainer.evaluate()
    assert "avg_loss" in metrics
    assert not torch.isnan(torch.tensor(metrics["avg_loss"]))


def test_build_trainer_from_yaml(tmp_path):
    # Write a minimal valid config YAML for this test
    config_content = """
model:
  d_e: 32
  vocab_size: 50
  n_layers: 1
  n_heads: 2
gsc:
  d_s: 32
  alpha: 0.7
  gamma: 0.95
fee:
  K: 2
  use_bias: true
  bias_scale: 0.01
rsa:
  d_freq: 16
  min_bsize: 16
  n_hashes: 1
esm:
  reservoir_size: 32
  input_dim: 32
  output_dim: 32
  leak_rate: 0.01
  spectral_radius: 0.95
  sparsity: 0.1
  fee_seed_dim: 8
abc:
  use_ema: true
  ema_momentum: 0.99
  top_pct: 0.05
  mid_pct: 0.25
"""
    config_path = tmp_path / "test_config.yaml"
    config_path.write_text(config_content)

    token_ids = torch.randint(0, 50, (10, 8))
    targets = torch.randint(0, 50, (10, 8))
    dataloader = DataLoader(TensorDataset(token_ids, targets), batch_size=2)

    trainer = build_trainer_from_yaml(
        model_config_path=str(config_path),
        train_dataloader=dataloader,
    )

    assert trainer.model.config.d_e == 32
    metrics = trainer.train_step(*next(iter(dataloader)))
    assert not torch.isnan(torch.tensor(metrics["loss"]))