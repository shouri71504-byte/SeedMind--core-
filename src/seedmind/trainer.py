"""
Training loop, optimizer setup, and gradient projection for SeedMind models.

Per-step order (matters):
    1. forward pass -> loss
    2. loss.backward()
    3. gradient projection (clip grad norm) via utils.project_gradients
    4. optimizer.step()
    5. model.project_seeds() -- enforce GSC contractivity AFTER the weight
       update, since the optimizer step is what can push seeds outside the
       gamma ball. This must run after step(), not before.
    6. optimizer.zero_grad()
"""

import os
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from seedmind.model import SeedMindModel, SeedMindConfig
from seedmind.utils import project_gradients, count_parameters


@dataclass
class TrainerConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_epochs: int = 1
    log_every: int = 50
    checkpoint_dir: str = "checkpoints"
    checkpoint_every_epoch: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class Trainer:
    """
    Minimal training loop for SeedMindModel.

    Parameters
    ----------
    model : SeedMindModel
    config : TrainerConfig
    train_dataloader : DataLoader
        Expected to yield (token_ids, targets) batches of shape (B, N) each.
    val_dataloader : DataLoader, optional
    loss_fn : callable, optional
        Defaults to token-level cross-entropy over the vocab dimension.
    """

    def __init__(
        self,
        model: SeedMindModel,
        config: TrainerConfig,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        loss_fn: Optional[Callable] = None,
    ):
        self.model = model.to(config.device)
        self.config = config
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.loss_fn = loss_fn or self._default_loss_fn

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.global_step = 0
        self.epoch = 0

        os.makedirs(config.checkpoint_dir, exist_ok=True)

    @staticmethod
    def _default_loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        vocab_size = logits.shape[-1]
        return nn.functional.cross_entropy(
            logits.reshape(-1, vocab_size), targets.reshape(-1)
        )

    # ------------------------------------------------------------------
    # Core step
    # ------------------------------------------------------------------

    def train_step(self, token_ids: torch.Tensor, targets: torch.Tensor) -> dict:
        """
        Run a single training step. Returns a dict of metrics.
        """
        self.model.train()
        token_ids = token_ids.to(self.config.device)
        targets = targets.to(self.config.device)

        logits = self.model(token_ids)
        loss = self.loss_fn(logits, targets)

        self.optimizer.zero_grad()
        loss.backward()

        grad_norm = project_gradients(
            self.model.parameters(), max_norm=self.config.max_grad_norm
        )

        self.optimizer.step()

        # Enforce GSC contractivity AFTER the weight update.
        self.model.project_seeds()

        self.global_step += 1

        return {
            "loss": loss.item(),
            "grad_norm": grad_norm,
            "step": self.global_step,
        }

    # ------------------------------------------------------------------
    # Epoch / full training loop
    # ------------------------------------------------------------------

    def train_epoch(self) -> dict:
        total_loss = 0.0
        num_batches = 0

        for batch_idx, (token_ids, targets) in enumerate(self.train_dataloader):
            metrics = self.train_step(token_ids, targets)
            total_loss += metrics["loss"]
            num_batches += 1

            if self.global_step % self.config.log_every == 0:
                print(
                    f"  epoch {self.epoch} | step {self.global_step} | "
                    f"loss {metrics['loss']:.4f} | grad_norm {metrics['grad_norm']:.4f}"
                )

        avg_loss = total_loss / max(1, num_batches)
        return {"avg_loss": avg_loss, "num_batches": num_batches}

    def fit(self) -> None:
        n_params = count_parameters(self.model)
        print(f"Training SeedMindModel ({n_params:,} trainable params) "
              f"on device={self.config.device}")

        for epoch in range(self.config.num_epochs):
            self.epoch = epoch
            epoch_metrics = self.train_epoch()
            print(f"Epoch {epoch} complete | avg_loss={epoch_metrics['avg_loss']:.4f}")

            if self.val_dataloader is not None:
                val_metrics = self.evaluate()
                print(f"  val_loss={val_metrics['avg_loss']:.4f}")

            if self.config.checkpoint_every_epoch:
                self.save_checkpoint(
                    os.path.join(self.config.checkpoint_dir, f"epoch_{epoch}.pt")
                )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict:
        if self.val_dataloader is None:
            raise ValueError("No val_dataloader provided to Trainer.")

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for token_ids, targets in self.val_dataloader:
            token_ids = token_ids.to(self.config.device)
            targets = targets.to(self.config.device)
            logits = self.model(token_ids)
            loss = self.loss_fn(logits, targets)
            total_loss += loss.item()
            num_batches += 1

        return {"avg_loss": total_loss / max(1, num_batches)}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "config": self.model.config,
        }, path)
        print(f"  Checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> None:
        # weights_only=False is required because our checkpoint stores a
        # SeedMindConfig object (a custom class), not just tensors.
        # Safe here because we only ever load checkpoints WE saved
        # ourselves via save_checkpoint() -- never from an untrusted source.
        checkpoint = torch.load(path, map_location=self.config.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.epoch = checkpoint["epoch"]


# ---------------------------------------------------------------------------
# Config-driven construction
# ---------------------------------------------------------------------------

def build_trainer_from_yaml(
    model_config_path: str,
    trainer_config: Optional[TrainerConfig] = None,
    train_dataloader: DataLoader = None,
    val_dataloader: Optional[DataLoader] = None,
) -> "Trainer":
    """
    Build a Trainer directly from a model config YAML file (e.g.
    configs/micro.yaml). This is the entry point scripts/run_micro_train.sh
    and run_small_train.sh are expected to use.

    Parameters
    ----------
    model_config_path : str
        Path to a YAML file like configs/micro.yaml, parsed via
        SeedMindConfig.from_yaml and used to build the SeedMindModel.
    trainer_config : TrainerConfig, optional
        Training hyperparameters (lr, epochs, etc). Defaults used if None.
    train_dataloader : DataLoader
        Required -- training data.
    val_dataloader : DataLoader, optional
    """
    model_config = SeedMindConfig.from_yaml(model_config_path)
    model = SeedMindModel(model_config)

    if trainer_config is None:
        trainer_config = TrainerConfig()

    return Trainer(
        model=model,
        config=trainer_config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
    )
