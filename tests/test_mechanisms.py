import copy

import pytest
import torch
from transformers import GPT2Config, GPT2Model

from lif_cot.models.backbone import run_backbone
from lif_cot.models.hybrid import HybridReasoner
from lif_cot.models.implicit import Emulator, Teacher
from lif_cot.runtime import example_indices, read_checkpoint, restore_checkpoint, save_checkpoint


def tiny_config():
    return GPT2Config(n_layer=2, n_head=2, n_embd=16, n_positions=64, vocab_size=40,
                      resid_pdrop=0, embd_pdrop=0, attn_pdrop=0).to_dict()


def example():
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]])
    return ids, torch.ones_like(ids), torch.tensor([2]), [torch.tensor([3]), torch.tensor([4])]


def test_backbone_matches_transformers():
    model = GPT2Model(GPT2Config.from_dict(tiny_config())).eval()
    ids = torch.tensor([[3, 4, 5, 6], [3, 4, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    reference = model(ids, attention_mask=mask).last_hidden_state
    actual = run_backbone(model, model.wte(ids), mask).hidden
    torch.testing.assert_close(actual, reference)


def test_injection_is_at_layer_input_and_has_gradient():
    model = GPT2Model(GPT2Config.from_dict(tiny_config())).eval()
    ids = torch.tensor([[3, 4, 5, 6]])
    values = [torch.randn(1, 16, requires_grad=True) for _ in range(2)]
    actual = run_backbone(model, model.wte(ids), injections=[(torch.tensor([1]), values)]).hidden
    handles = []
    for layer, block in enumerate(model.h):
        def inject(module, args, selected=layer):
            hidden = args[0].clone()
            hidden[:, 1] = values[selected]
            return (hidden, *args[1:])
        handles.append(block.register_forward_pre_hook(inject))
    expected = model(ids).last_hidden_state
    for handle in handles:
        handle.remove()
    torch.testing.assert_close(actual, expected)
    actual[:, -1].square().sum().backward()
    assert all(value.grad is not None and value.grad.abs().sum() > 0 for value in values)


@pytest.mark.parametrize('strategy', ['A', 'B', 'C'])
def test_frozen_parameters_and_cross_iteration_gradients(strategy):
    model = HybridReasoner(tiny_config(), mixture_size=1)
    model.set_strategy(strategy)
    model.train()
    ids, mask, seed, latent = example()
    labels = ids.clone()
    labels[:, :6] = -100
    result = model(ids, mask, seed, latent, labels=labels, retain_thought_grad=True)
    result.loss.backward()
    assert result.thoughts[0].grad is not None and result.thoughts[0].grad.abs().sum() > 0
    for name, module in [('student', model.student), ('emulator', model.emulator)]:
        trainable = (name == 'student' and strategy in ('A', 'C')) or (
            name == 'emulator' and strategy in ('B', 'C'))
        gradients = [parameter.grad for parameter in module.parameters()]
        assert any(gradient is not None and gradient.abs().sum() > 0 for gradient in gradients) == trainable
        if not trainable:
            assert all(gradient is None for gradient in gradients)


def test_latent_states_do_not_see_future_answers():
    model = HybridReasoner(tiny_config(), mixture_size=1).eval()
    ids, mask, seed, latent = example()
    changed = ids.clone()
    changed[:, 5:] = 22
    left = model(ids, mask, seed, latent)
    right = model(changed, mask, seed, latent)
    for first, second in zip(left.thoughts, right.thoughts, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_zero_latent_reduces_to_implicit_for_same_prompt():
    model = HybridReasoner(tiny_config(), mixture_size=1).eval()
    ids, mask, seed, _ = example()
    result = model(ids, mask, seed).logits
    model.mode = 'implicit'
    torch.testing.assert_close(model(ids, mask, seed).logits, result, rtol=0, atol=0)


def test_checkpointing_matches_full_graph():
    first = HybridReasoner(tiny_config(), mixture_size=1).eval()
    second = copy.deepcopy(first)
    second.gradient_checkpointing = True
    ids, mask, seed, latent = example()
    labels = ids.clone()
    a = first(ids, mask, seed, latent, labels).loss
    b = second(ids, mask, seed, latent, labels).loss
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b)
    for p, q in zip(first.parameters(), second.parameters(), strict=True):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad)


def test_cache_and_uncached_generation_match():
    model = HybridReasoner(tiny_config(), mixture_size=1).eval()
    ids, mask, seed, latent = example()
    kwargs = dict(seed_positions=seed, latent_positions=latent, max_new_tokens=5, eos_token_id=-1)
    cached = model.generate(ids[:, :5], mask[:, :5], **kwargs)
    reference = model.generate(ids[:, :5], mask[:, :5], use_cache=False, **kwargs)
    assert cached == reference


def test_generation_respects_backbone_context_limit():
    model = HybridReasoner(tiny_config(), mode='no_cot').eval()
    ids = torch.tensor([[3, 4, 5, 6]])
    generated = model.generate(ids, torch.ones_like(ids), max_new_tokens=100, eos_token_id=-1)
    assert len(generated) == 60


def test_teacher_extraction_normalization_and_no_answer_leak():
    teacher = Teacher(tiny_config()).eval()
    ids, mask, seed, _ = example()
    first = teacher.extract(ids, seed, torch.tensor([5]), delta=2, attention_mask=mask)
    ids[:, 6:] = 32
    second = teacher.extract(ids, seed, torch.tensor([5]), delta=2, attention_mask=mask)
    for a, b in zip(first[0], second[0], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a.mean(-1), torch.zeros(1), atol=1e-5, rtol=0)
    assert first[1].tolist() == [[5, 7]]


def test_lexical_distillation_supervises_components():
    model = Emulator(tiny_config(), mixture_size=40)
    ids, mask, seed, _ = example()
    target = torch.tensor([[3, 4]])
    predicted, _, categorical = model(seed, input_ids=ids[:, :3], attention_mask=mask[:, :3],
                                       component_targets=target)
    loss, parts = model.distillation_loss(predicted, [torch.zeros_like(v) for v in predicted],
                                         categorical, target)
    loss.backward()
    assert parts['lexical_ce'] > 0 and model.mixture_components.weight.grad.abs().sum() > 0


def test_checkpoint_restores_optimizer_rng_and_sampler(tmp_path):
    torch.manual_seed(20)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    save_checkpoint(tmp_path / 'checkpoint.pt', model, {}, optimizer, {'update': 3})
    expected = torch.rand(3)
    reference = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        model.weight.zero_()
    restored = restore_checkpoint(read_checkpoint(tmp_path / 'checkpoint.pt'), model, optimizer)
    assert restored['update'] == 3
    torch.testing.assert_close(torch.rand(3), expected)
    torch.testing.assert_close(model.weight, reference['weight'])
    assert example_indices(3, 1, 2, 4, 7, 123) == example_indices(3, 1, 2, 4, 7, 123)
