"""Exact-answer accuracy, synchronized latency, memory, and analytical compute estimates."""
import hashlib
import json
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .cost import CURRENT_COST, CostMeter
from .data import read_records
from .runtime import ROOT, autocast_context, tokenizer_for
from .training.phase2 import load_reasoner


def normalize_answer(value):
    text = value.strip().replace(',', '')
    try:
        return str(Decimal(text).normalize())
    except InvalidOperation:
        return text


def extract_answer(text):
    matches = re.findall(r'#{3,4}\s*([-+]?\d[\d,]*(?:\.\d+)?)', text)
    if matches:
        return normalize_answer(matches[-1])
    if re.fullmatch(r'\s*[-+]?\d[\d,]*(?:\.\d+)?\s*', text):
        return normalize_answer(text)
    return None


def inference_prompt(record, tokenizer, mode, latent_steps):
    if mode == 'implicit':
        # Inference must depend only on the question, never reference steps/answer.
        ids = tokenizer.encode(f" {record['question']} {tokenizer.eos_token}", add_special_tokens=True)
        seed = len(ids) - 1
        latent = []
    else:
        ids = tokenizer.encode(record['question'] + '\n', add_special_tokens=True)
        seed, latent = None, []
        if mode in ('hybrid', 'coconut'):
            seed = len(ids)
            ids += [tokenizer.convert_tokens_to_ids('<|start-latent|>')]
            ids += [tokenizer.convert_tokens_to_ids('<|latent|>')] * latent_steps
            ids += [tokenizer.convert_tokens_to_ids('<|end-latent|>')]
            latent = list(range(seed + 1, seed + latent_steps + 1))
    values = torch.tensor([ids], device='cuda')
    return {'input_ids': values, 'attention_mask': torch.ones_like(values),
            'seed_positions': None if seed is None else torch.tensor([seed], device='cuda'),
            'latent_positions': [torch.tensor([position], device='cuda') for position in latent]}


@torch.no_grad()
def evaluate_checkpoint(config, checkpoint, output, split='test', phase1=False, limit=None):
    model, architecture = load_reasoner(checkpoint)
    model.cuda().eval()
    tokenizer_dir = Path(checkpoint).parent / 'tokenizer'
    tokenizer = (AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True) if tokenizer_dir.exists()
                 else tokenizer_for(config, special=model.mode not in ('implicit', 'cot', 'no_cot')))
    rows = read_records(ROOT / config['dataset']['prepared'] / f'{split}.jsonl')
    if limit is not None:
        rows = rows[:limit]
    budgets = [0] if model.mode in ('implicit', 'cot', 'no_cot') else config['evaluation']['latent_steps']
    report = {'status': 'PASS', 'scope': config.get('scope', 'small_subset_demonstration_not_paper_reproduction'),
              'mode': model.mode, 'split': split, 'examples': len(rows), 'checkpoint': str(checkpoint),
              'parameter_count': sum(p.numel() for p in model.parameters()), 'budgets': {},
              'flops_method': 'analytical dense and attention forward estimate; excludes elementwise/optimizer ops',
              'phase1_independent': phase1, 'architecture': architecture}
    with Path(checkpoint).open('rb') as weights_file:
        report['checkpoint_sha256'] = hashlib.file_digest(weights_file, 'sha256').hexdigest()
    prediction_path = Path(output).with_suffix('.predictions.jsonl')
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    with prediction_path.open('w', encoding='utf-8') as predictions:
        for budget in budgets:
            for row in rows[:config['evaluation'].get('warmup_examples', 0)]:
                with autocast_context(config):
                    model.generate(**inference_prompt(row, tokenizer, model.mode, budget),
                                   max_new_tokens=2, eos_token_id=tokenizer.eos_token_id)
            torch.cuda.reset_peak_memory_stats()
            correct, elapsed, tokens, flops, calls = 0, 0.0, 0, 0, 0
            buckets = {}
            for index, row in enumerate(rows):
                prompt = inference_prompt(row, tokenizer, model.mode, budget)
                meter = CostMeter()
                context_token = CURRENT_COST.set(meter)
                torch.cuda.synchronize()
                started = time.perf_counter()
                try:
                    with autocast_context(config):
                        generated = model.generate(**prompt, max_new_tokens=config['evaluation']['max_new_tokens'],
                                                   eos_token_id=tokenizer.eos_token_id)
                    torch.cuda.synchronize()
                finally:
                    CURRENT_COST.reset(context_token)
                latency = time.perf_counter() - started
                text = tokenizer.decode(generated, skip_special_tokens=True)
                predicted = extract_answer(text)
                matched = predicted == normalize_answer(row['answer'])
                correct += matched
                elapsed += latency
                tokens += len(generated)
                flops += meter.flops
                calls += meter.backbone_calls
                length = len(row['steps'])
                bucket = buckets.setdefault(str(length), {'correct': 0, 'count': 0})
                bucket['correct'] += matched
                bucket['count'] += 1
                predictions.write(json.dumps({'example': index, 'latent_steps': budget, 'question': row['question'],
                                               'expected': row['answer'], 'predicted': predicted, 'text': text,
                                               'correct': matched, 'latency_seconds': latency,
                                               'estimated_forward_flops': meter.flops}, ensure_ascii=False) + '\n')
            metrics = {'answer_accuracy': correct / len(rows), 'correct': correct, 'count': len(rows),
                       'mean_latency_seconds': elapsed / len(rows), 'generated_tokens': tokens,
                       'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30,
                       'mean_estimated_forward_flops': flops / len(rows),
                       'mean_backbone_calls': calls / len(rows), 'reasoning_length_buckets': buckets}
            report['budgets'][str(budget)] = metrics
            print(json.dumps({'event': 'evaluation_budget', 'latent_steps': budget, **metrics}), flush=True)
    Path(output).write_text(json.dumps(report, indent=2) + '\n')
    return report


@torch.no_grad()
def infer(config, checkpoint, question, latent_steps=6, max_new_tokens=64):
    model, _ = load_reasoner(checkpoint)
    model.cuda().eval()
    directory = Path(checkpoint).parent / 'tokenizer'
    tokenizer = (AutoTokenizer.from_pretrained(directory, local_files_only=True) if directory.exists()
                 else tokenizer_for(config, special=model.mode == 'hybrid'))
    with autocast_context(config):
        tokens = model.generate(**inference_prompt({'question': question}, tokenizer, model.mode, latent_steps),
                                max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    return {'question': question, 'latent_steps': latent_steps, 'text': text, 'answer': extract_answer(text)}
