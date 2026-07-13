import torch
import pytest

from seedmind.model import SeedMindConfig, SeedMindModel


@pytest.fixture(scope="module")
def micro_config():
    # Matches team spec: d_s=128, K=4, d_e=128, vocab_size=1000
    return SeedMindConfig(
        d_e=128,
        vocab_size=1000,
        n_layers=2,
        n_heads=4,
        d_s=128,
        fee_K=4,
        esm_reservoir_size=64,   # smaller than yaml default, keeps tests fast
        esm_input_dim=128,
        esm_output_dim=128,
        seed=42,
    )


def test_model_forward_shape(micro_config):
    torch.manual_seed(0)
    model = SeedMindModel(micro_config)
    batch, seq_len = 4, 16  # smaller than full 32/64 spec for a quick shape test
    token_ids = torch.randint(0, micro_config.vocab_size, (batch, seq_len))

    logits = model(token_ids)
    assert logits.shape == (batch, seq_len, micro_config.vocab_size)


def test_model_forward_full_spec_shape(micro_config):
    """Exact shapes agreed with the team: batch=32, seq_len=64."""
    torch.manual_seed(0)
    model = SeedMindModel(micro_config)
    batch, seq_len = 32, 64
    token_ids = torch.randint(0, micro_config.vocab_size, (batch, seq_len))

    logits = model(token_ids)
    assert logits.shape == (batch, seq_len, micro_config.vocab_size)
    assert not torch.isnan(logits).any()


def test_model_backward_pass_no_errors(micro_config):
    torch.manual_seed(0)
    model = SeedMindModel(micro_config)
    batch, seq_len = 4, 16
    token_ids = torch.randint(0, micro_config.vocab_size, (batch, seq_len))
    targets = torch.randint(0, micro_config.vocab_size, (batch, seq_len))

    logits = model(token_ids)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, micro_config.vocab_size), targets.reshape(-1)
    )
    loss.backward()

    # Gradients should reach the embedding and lm_head at minimum
    assert model.token_embedding.weight.grad is not None
    assert not torch.isnan(model.token_embedding.weight.grad).any()
    assert model.lm_head.weight.grad is not None
    assert not torch.isnan(model.lm_head.weight.grad).any()


def test_model_project_seeds_enforces_contractivity(micro_config):
    torch.manual_seed(0)
    model = SeedMindModel(micro_config)

    # Force a seed out of bounds artificially
    with torch.no_grad():
        model.blocks[0].ffn.gsc.S.mul_(100.0)

    norm_before = model.blocks[0].ffn.gsc.get_frobenius_norm().item()
    assert norm_before > micro_config.gsc_gamma

    model.project_seeds()

    norm_after = model.blocks[0].ffn.gsc.get_frobenius_norm().item()
    assert norm_after <= micro_config.gsc_gamma + 1e-5


def test_model_memory_adapter_esm_is_cpu_numpy(micro_config):
    """Sanity check that the ESM memory adapter runs without crashing on a
    tiny sequence, confirming the torch<->numpy bridge works end to end."""
    torch.manual_seed(0)
    model = SeedMindModel(micro_config)
    x = torch.randn(2, 5, micro_config.d_e)
    out = model.memory_adapter(x)
    assert out.shape == (2, 5, micro_config.d_e)
    assert not torch.isnan(out).any()