import copy
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config

from lif_cot.models.hybrid import HybridReasoner
from lif_cot.models.implicit import Emulator
from lif_cot.runtime import read_checkpoint, restore_checkpoint, save_checkpoint


@pytest.mark.parametrize('mixture_size', [1, 17])
def test_emulator_states_match_official_v1_code(mixture_size):
    legacy_source = Path(__file__).resolve().parents[1] / 'third_party/implicit-cot-v1/src'
    if not (legacy_source / 'models/modeling_gpt2_implicit.py').is_file():
        pytest.skip('Optional upstream reference: run python scripts/fetch_references.py')
    sys.path.insert(0, str(legacy_source))
    from models.modeling_gpt2_implicit import GPT2ImplicitModel
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=16, n_positions=32, vocab_size=40,
                      resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    emulator = Emulator(cfg.to_dict(), mixture_size=mixture_size)
    legacy = GPT2ImplicitModel(cfg).eval()
    legacy.load_state_dict(emulator.base_model.transformer.state_dict(), strict=True)
    emulator.eval()
    ids = torch.tensor([[3, 4, 5], [6, 7, 8]])
    positions = torch.tensor([2, 2])
    actual, _, _ = emulator(positions, input_ids=ids)
    reference = legacy(
        input_ids=ids, mode='forward_emulator', positions_to_take=positions,
        softmax_temperature=emulator.temperature, rnn=emulator.rnn, mlps=emulator.mlps,
        mixture_components=emulator.mixture_components, key_proj=emulator.key_proj,
        query_proj=emulator.query_proj, out_proj=emulator.out_proj, requires_backward=True,
    ).f_h_cs
    for first, second in zip(actual, reference, strict=True):
        torch.testing.assert_close(first, second)


def test_resumed_adam_update_exactly_matches_uninterrupted_training(tmp_path):
    torch.manual_seed(1234)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    def update(current, current_optimizer):
        current_optimizer.zero_grad()
        for _ in range(3):
            value = torch.randn(2, 4)
            (current(value).square().mean() / 3).backward()
        current_optimizer.step()

    update(model, optimizer)
    save_checkpoint(tmp_path / 'checkpoint.pt', model, {}, optimizer, {'update': 1})
    update(model, optimizer)
    expected = copy.deepcopy(model.state_dict())
    restored = copy.deepcopy(model)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.001)
    restore_checkpoint(read_checkpoint(tmp_path / 'checkpoint.pt'), restored, restored_optimizer)
    update(restored, restored_optimizer)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


def test_plain_coconut_matches_official_continuous_feedback():
    source = Path(__file__).resolve().parents[1] / 'lif_cot/_vendor/coconut.py'
    spec = importlib.util.spec_from_file_location('official_coconut_reference', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=16, n_positions=32, vocab_size=40,
                      resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    ours = HybridReasoner(cfg.to_dict(), mode='coconut').eval()
    original = module.Coconut(copy.deepcopy(ours.base_model), 39, 38, 37, 36)
    original.eval()
    ids = torch.tensor([[1, 2, 38, 39, 39, 37, 7, 8]])
    labels = ids.clone()
    labels[:, :6] = -100
    mask = torch.ones_like(ids)
    reference = original(ids, mask, labels, torch.arange(ids.shape[1])[None])
    actual = ours(ids, mask, torch.tensor([2]), [torch.tensor([3]), torch.tensor([4])], labels)
    torch.testing.assert_close(actual.logits, reference.logits)
    torch.testing.assert_close(actual.loss, reference.loss)
