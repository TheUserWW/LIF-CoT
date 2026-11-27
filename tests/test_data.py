import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from lif_cot.data import collate, encode_curriculum, encode_implicit


@pytest.fixture(scope='module')
def tokenizer():
    result = AutoTokenizer.from_pretrained('gpt2', local_files_only=True)
    result.add_special_tokens({'additional_special_tokens':
                               ['<|start-latent|>', '<|end-latent|>', '<|latent|>']})
    return result


def row():
    return {'question': 'There are 12 apples and 5 are sold. How many remain?',
            'steps': ['<<12-5=7>>', '<<7*1=7>>', '<<7+0=7>>', '<<7/1=7>>'], 'answer': '7'}


@pytest.mark.parametrize('stage,latents,remaining', [(0, 0, 4), (1, 2, 3), (3, 6, 1), (4, 6, 0)])
def test_curriculum_allocation_and_loss_mask(tokenizer, stage, latents, remaining):
    example = encode_curriculum(row(), tokenizer, stage, 3, 2)
    assert len(example['latent_positions']) == latents
    end = example['seed_position'] + latents + 1
    assert all(value == -100 for value in example['labels'][:end + 1])
    assert all(value >= 0 for value in example['labels'][end + 1:])
    text = tokenizer.decode(example['input_ids'][end + 1:])
    assert text.count('<<') == remaining
    assert text.endswith('### 7' + tokenizer.eos_token)


def test_padding_preserves_per_example_positions(tokenizer):
    first, second = row(), {**row(), 'question': 'How many?'}
    batch = collate([encode_curriculum(record, tokenizer, 1, 3, 2) for record in (first, second)],
                    tokenizer.eos_token_id)
    assert batch['seed_positions'][0] > batch['seed_positions'][1]
    assert (batch['labels'][batch['attention_mask'] == 0] == -100).all()


def test_phase1_encoding_matches_untouched_upstream_loader(tokenizer, tmp_path):
    legacy = Path(__file__).resolve().parents[1] / 'third_party/implicit-cot-v1/src'
    if not (legacy / 'data.py').is_file():
        pytest.skip('Optional upstream reference: run python scripts/fetch_references.py')
    sys.path.insert(0, str(legacy))
    from data import CoTDataset
    record = row()
    path = tmp_path / 'record.txt'
    path.write_text(record['question'] + '||' + ' '.join(record['steps']) + ' #### ' + record['answer'] + '\n')
    original = CoTDataset(tokenizer, str(path), 1024)[0]
    full = encode_implicit(record, tokenizer)
    answer = encode_implicit(record, tokenizer, answer_only=True)
    assert full['input_ids'] == original[10].tolist()
    assert full['labels'] == original[11].tolist()
    assert answer['input_ids'] == original[1].tolist()
    assert answer['labels'] == original[4].tolist()


def test_new_token_checkpoint_shapes_roundtrip(tokenizer, tmp_path):
    from transformers import GPT2Config

    from lif_cot.models.hybrid import HybridReasoner
    from lif_cot.runtime import read_checkpoint, save_checkpoint
    cfg = GPT2Config(n_layer=1, n_head=1, n_embd=8, n_positions=32, vocab_size=50257).to_dict()
    model = HybridReasoner(cfg, mixture_size=1)
    model.resize_tokens(tokenizer, 50257)
    architecture = {'backbone': model.lm.config.to_dict(), 'mixture_size': 1}
    save_checkpoint(tmp_path / 'model.pt', model, architecture)
    payload = read_checkpoint(tmp_path / 'model.pt')
    restored = HybridReasoner(payload['architecture']['backbone'], mixture_size=1)
    restored.load_state_dict(payload['model'], strict=True)
    torch.testing.assert_close(restored.lm.transformer.wte.weight, model.lm.transformer.wte.weight)
