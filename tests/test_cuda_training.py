import os

import pytest
import torch
from transformers import GPT2Config

from lif_cot.models.hybrid import HybridReasoner

pytestmark = pytest.mark.skipif(os.environ.get('HYBRID_CUDA_TESTS') != '1' or not torch.cuda.is_available(),
                                reason='Opt-in CUDA mechanism checks')


@pytest.mark.parametrize('strategy', ['A', 'B', 'C'])
def test_bf16_six_latent_backward(strategy):
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, n_positions=32, vocab_size=64,
                      resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    model = HybridReasoner(cfg.to_dict(), mixture_size=64).cuda()
    model.set_strategy(strategy)
    model.gradient_checkpointing = True
    model.train()
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]], device='cuda')
    labels = ids.clone()
    labels[:, :9] = -100
    with torch.autocast('cuda', dtype=torch.bfloat16):
        result = model(ids, torch.ones_like(ids), torch.tensor([2], device='cuda'),
                        [torch.tensor([position], device='cuda') for position in range(3, 9)],
                        labels=labels, retain_thought_grad=True)
    result.loss.backward()
    assert torch.isfinite(result.loss)
    assert result.thoughts[0].grad is not None and result.thoughts[0].grad.abs().sum() > 0
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
               if parameter.grad is not None)
    if strategy == 'A':
        assert all(parameter.grad is None for parameter in model.emulator.parameters())
    if strategy == 'B':
        assert all(parameter.grad is None for parameter in model.student.parameters())
