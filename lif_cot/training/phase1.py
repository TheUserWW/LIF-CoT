"""Teacher -> mind-reading Student -> Emulator -> coupled system, then independent evaluation."""
import json
from pathlib import Path

import torch
from transformers import GPT2Config

from ..data import collate, encode_implicit, read_records
from ..models.hybrid import HybridReasoner
from ..models.implicit import Emulator, Student, Teacher
from ..runtime import ROOT, read_checkpoint, seed_everything, tokenizer_for
from .engine import train_updates


def architecture_for(config):
    cfg = GPT2Config.from_pretrained(config['backbone'], local_files_only=True).to_dict()
    return {'backbone': cfg, 'mixture_size': cfg['vocab_size'] if config['phase1']['mixture'] == 'lexical' else 1,
            'temperature': config['phase1']['temperature']}


def load_component(run_dir, stage, cls, architecture):
    directory = Path(run_dir) / stage
    payload = read_checkpoint(directory / ('best-model.pt' if (directory / 'best-model.pt').exists()
                                            else 'checkpoint.pt'))
    kwargs = ({'mixture_size': architecture['mixture_size'], 'temperature': architecture['temperature']}
              if cls is Emulator else {})
    model = cls(architecture['backbone'], **kwargs)
    model.load_state_dict(payload['model'], strict=True)
    del payload
    return model


def train_phase1_stage(config, run_dir, stage, resume=False):
    seed_everything(config['seed'])
    tokenizer = tokenizer_for(config)
    architecture = architecture_for(config)
    data_dir = ROOT / config['dataset']['prepared']
    rows, validation = read_records(data_dir / 'train.jsonl'), read_records(data_dir / 'valid.jsonl')
    teacher = None
    if stage == 'teacher':
        model = Teacher(architecture['backbone'], config['backbone'])
    elif stage in ('student', 'emulator'):
        teacher = load_component(run_dir, 'teacher', Teacher, architecture).cuda().eval()
        teacher.requires_grad_(False)
        if stage == 'student':
            model = Student(architecture['backbone'], config['backbone'])
        else:
            model = Emulator(architecture['backbone'], architecture['mixture_size'],
                             architecture['temperature'], config['backbone'])
    elif stage == 'coupled':
        model = HybridReasoner(architecture['backbone'], architecture['mixture_size'], mode='implicit',
                               temperature=architecture['temperature'])
        model.student = load_component(run_dir, 'student', Student, architecture)
        model.emulator = load_component(run_dir, 'emulator', Emulator, architecture)
        model.set_strategy(config['phase1']['coupled_strategy'])
    else:
        raise ValueError(stage)
    model.cuda()

    def make_batch(records):
        teacher_batch = collate([encode_implicit(row, tokenizer) for row in records], tokenizer.eos_token_id, 'cuda')
        student_batch = collate([encode_implicit(row, tokenizer, answer_only=True) for row in records],
                                tokenizer.eos_token_id, 'cuda')
        return teacher_batch, student_batch

    def compute_loss(batches):
        full, answer = batches
        checkpointing = config['gradient_checkpointing']
        if stage == 'teacher':
            _, loss = model(full['input_ids'], full['attention_mask'], full['labels'], checkpointing)
            return loss, {}
        if stage == 'coupled':
            model.gradient_checkpointing = checkpointing
            output = model(answer['input_ids'], answer['attention_mask'], answer['first_positions'],
                            labels=answer['labels'])
            return output.loss, {}
        targets, components = teacher.extract(full['input_ids'], full['first_positions'], full['second_positions'],
                                              config['phase1']['delta'], full['attention_mask'])
        if stage == 'student':
            _, _, loss = model(input_ids=answer['input_ids'], attention_mask=answer['attention_mask'],
                                events=[(answer['first_positions'], model.project(targets))],
                                labels=answer['labels'], gradient_checkpointing=checkpointing)
            return loss, {}
        end = int(answer['first_positions'].max()) + 1
        mask = answer['attention_mask'][:, :end].bool() & (
            torch.arange(end, device='cuda')[None] <= answer['first_positions'][:, None])
        lexical_targets = components if architecture['mixture_size'] > 1 else None
        predicted, _, categorical = model(answer['first_positions'], input_ids=answer['input_ids'][:, :end],
                                           attention_mask=mask, component_targets=lexical_targets,
                                           gradient_checkpointing=checkpointing)
        return model.distillation_loss(predicted, targets, categorical, lexical_targets)

    updates = config['phase1'].get(f'{stage}_updates')
    if updates is None:
        import math
        effective_batch = config['training']['batch_size'] * config['training']['gradient_accumulation']
        updates = math.ceil(len(rows) / effective_batch) * config['phase1'][f'{stage}_epochs']
    report = train_updates(model, {**architecture, 'kind': stage}, config, run_dir, stage,
                            updates, rows, validation, make_batch,
                            compute_loss, train_mode=stage == 'teacher', resume=resume,
                            lr=config['phase1'].get(f'{stage}_lr'))
    (Path(run_dir) / stage / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
