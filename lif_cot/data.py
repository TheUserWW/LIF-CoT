"""One canonical question/steps/answer dataset for all six experiments."""
import hashlib
import json
import random
import re
from pathlib import Path

import torch


def read_records(path):
    with Path(path).open(encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]


def normalized_question(question):
    return re.sub(r'\s+', ' ', question).strip().casefold()


def parse_official(path):
    with Path(path).open(encoding='utf-8') as source:
        for line_number, line in enumerate(source):
            if '||' not in line or '####' not in line:
                continue
            question, solution = line.rstrip().split('||', 1)
            cot, answer = solution.rsplit('####', 1)
            yield {'question': question.strip(), 'steps': cot.strip().split(),
                   'answer': answer.strip(), 'source_line': line_number}


def prepare_dataset(config, tokenizer, root):
    data_config = config['dataset']
    if data_config.get('source_mode') == 'original_full':
        # Never fall back to the 384k augmented pool for the original-data study.
        if not (root / data_config['prepared'] / 'manifest.json').exists():
            raise FileNotFoundError('Run python scripts/prepare_gsm8k_research.py first.')
        return validate_prepared(config, root)
    source = (root / data_config['source']).resolve()
    target = root / data_config['prepared']
    target.mkdir(parents=True, exist_ok=True)
    validation_all = list(parse_official(source / 'valid.txt'))
    test_all = list(parse_official(source / 'test.txt'))
    forbidden = {normalized_question(row['question']) for row in validation_all + test_all}
    rng = random.Random(config['seed'])
    manifest = {'source': str(source), 'seed': config['seed'], 'splits': {},
                'selection_config': data_config,
                'step_definition': 'one whitespace-separated equation from the official v1 dataset'}
    candidates = []
    limit = data_config.get('candidate_pool', 8192)
    for record in parse_official(source / 'train.txt'):
        if normalized_question(record['question']) not in forbidden:
            candidates.append(record)
        if limit and len(candidates) >= limit:
            break
    seen = set()
    for name, rows in [('train', candidates), ('valid', validation_all), ('test', test_all)]:
        rng.shuffle(rows)
        selected = []
        for row in rows:
            key = normalized_question(row['question'])
            if key in seen:
                continue
            if not row['steps'] or len(row['steps']) > data_config.get('max_steps', 12):
                continue
            encoded = encode_implicit(row, tokenizer)
            if len(encoded['input_ids']) > data_config['max_tokens']:
                continue
            selected.append(row)
            seen.add(key)
            if len(selected) == data_config[f'{name}_size']:
                break
        expected = data_config[f'{name}_size']
        if expected and len(selected) != expected:
            raise ValueError(f'Only {len(selected)} eligible {name} rows; expected {expected}.')
        path = target / f'{name}.jsonl'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected), encoding='utf-8')
        manifest['splits'][name] = {'count': len(selected), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    for filename in ('train.txt', 'valid.txt', 'test.txt'):
        with (source / filename).open('rb') as data:
            manifest.setdefault('source_sha256', {})[filename] = hashlib.file_digest(data, 'sha256').hexdigest()
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def validate_prepared(config, root):
    directory = root / config['dataset']['prepared']
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest.get('seed') != config['seed'] or manifest.get('selection_config') != config['dataset']:
        raise ValueError('Prepared data settings differ. Run prepare explicitly or choose a new prepared directory.')
    for split, info in manifest['splits'].items():
        actual = hashlib.sha256((directory / f'{split}.jsonl').read_bytes()).hexdigest()
        if actual != info['sha256']:
            raise ValueError(f'Prepared {split} data changed after its manifest was written.')
    return manifest


def encode_implicit(record, tokenizer, answer_only=False):
    """Exactly preserve upstream v1's spaces, separators, and answer label mask."""
    eos = tokenizer.eos_token
    prefix = f" {record['question']} {eos} "
    cot = ' '.join(record['steps'])
    answer = '#### ' + record['answer']
    text = prefix + ('' if answer_only else cot + f' {eos} ') + answer + f' {eos}'
    ids = tokenizer.encode(text, add_special_tokens=True)
    separators = [index for index, value in enumerate(ids) if value == tokenizer.eos_token_id]
    labels = [-100] * (separators[0] + 1) + ids[separators[0] + 1:]
    return {'input_ids': ids, 'labels': labels, 'first_position': separators[0],
            'second_position': separators[1], 'latent_positions': []}


def encode_curriculum(record, tokenizer, stage, max_latent_stage, c_thought, mode='hybrid'):
    question = tokenizer.encode(record['question'] + '\n', add_special_tokens=True)
    if mode in ('cot', 'no_cot'):
        skipped = len(record['steps']) if mode == 'no_cot' else 0
        latent_count = 0
        prefix = question
        seed = None
    else:
        skipped = len(record['steps']) if stage > max_latent_stage else stage
        latent_count = min(stage, max_latent_stage) * c_thought
        seed = len(question)
        prefix = question + [tokenizer.convert_tokens_to_ids('<|start-latent|>')]
        prefix += [tokenizer.convert_tokens_to_ids('<|latent|>')] * latent_count
        prefix += [tokenizer.convert_tokens_to_ids('<|end-latent|>')]
    text = []
    for step in record['steps'][skipped:]:
        text += tokenizer.encode(step + '\n', add_special_tokens=False)
    text += tokenizer.encode('### ' + record['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
    return {'input_ids': prefix + text, 'labels': [-100] * len(prefix) + text,
            'seed_position': seed, 'latent_positions': [] if seed is None else
            list(range(seed + 1, seed + 1 + latent_count))}


def collate(examples, pad_token_id, device='cpu'):
    length = max(len(row['input_ids']) for row in examples)
    ids = torch.full((len(examples), length), pad_token_id, dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for index, row in enumerate(examples):
        size = len(row['input_ids'])
        ids[index, :size] = torch.tensor(row['input_ids'], device=device)
        labels[index, :size] = torch.tensor(row['labels'], device=device)
        mask[index, :size] = 1
    batch = {'input_ids': ids, 'attention_mask': mask, 'labels': labels}
    for name in ('first_position', 'second_position', 'seed_position'):
        if examples[0].get(name) is not None:
            batch[name.replace('_position', '_positions')] = torch.tensor(
                [row[name] for row in examples], device=device)
    count = len(examples[0]['latent_positions'])
    if not all(len(row['latent_positions']) == count for row in examples):
        raise ValueError('A curriculum batch must have the same latent allocation.')
    batch['latent_positions'] = [torch.tensor([row['latent_positions'][index] for row in examples], device=device)
                                 for index in range(count)]
    return batch
