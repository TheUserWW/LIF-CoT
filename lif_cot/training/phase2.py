"""Coconut curriculum initialized strictly from the completed coupled Phase 1 system."""
import hashlib
import json
import math
from pathlib import Path

from ..data import collate, encode_curriculum, read_records
from ..models.hybrid import HybridReasoner
from ..runtime import ROOT, read_checkpoint, save_checkpoint, seed_everything, tokenizer_for
from .engine import train_updates
from .phase1 import architecture_for


def load_reasoner(path):
    payload = read_checkpoint(path)
    architecture = payload['architecture']
    reasoner_cls = HybridReasoner
    if architecture.get('implementation') == 'official_coconut':
        from ..models.official_coconut import OfficialCoconutReasoner
        reasoner_cls = OfficialCoconutReasoner
    model = reasoner_cls(architecture['backbone'], architecture['mixture_size'],
                           mode=architecture.get('mode', 'implicit'),
                           temperature=architecture['temperature'])
    model.load_state_dict(payload['model'], strict=True)
    if architecture.get('implementation') == 'official_coconut':
        model.configure_token_ids(architecture)
    del payload
    return model, architecture


def train_phase2(config, run_dir, resume=False, mode='hybrid', skip_distillation=False):
    seed_everything(config['seed'])
    settings = config['phase2']
    if not settings.get('reset_optimizer', True):
        raise ValueError('The original Coconut curriculum requires reset_optimizer=true at stage transitions.')
    if mode == 'hybrid' and not skip_distillation:
        gate = Path(run_dir) / 'phase1-evaluation.json'
        if not gate.exists():
            raise RuntimeError('Independent Phase 1 evaluation must finish before hybrid training.')
        directory = Path(run_dir) / 'coupled'
        source_checkpoint = directory / ('best-model.pt' if (directory / 'best-model.pt').exists()
                                         else 'checkpoint.pt')
        evaluation = json.loads(gate.read_text())
        with source_checkpoint.open('rb') as source:
            checksum = hashlib.file_digest(source, 'sha256').hexdigest()
        if evaluation.get('status') != 'PASS' or evaluation.get('checkpoint_sha256') != checksum:
            raise RuntimeError('Phase 1 evaluation does not match the selected coupled checkpoint. Reevaluate it.')
        model, architecture = load_reasoner(source_checkpoint)
        model.mode = 'hybrid'
    else:
        architecture = architecture_for(config)
        reasoner_cls = HybridReasoner
        if mode == 'coconut' and settings.get('implementation') == 'official_coconut':
            from ..models.official_coconut import OfficialCoconutReasoner
            reasoner_cls = OfficialCoconutReasoner
        model = reasoner_cls(architecture['backbone'], architecture['mixture_size'], mode=mode,
                               temperature=architecture['temperature'], pretrained=config['backbone'])
        if mode == 'coconut' and settings.get('initial_cot_checkpoint'):
            source_model, _ = load_reasoner(settings['initial_cot_checkpoint'])
            model.lm.load_state_dict(source_model.lm.state_dict(), strict=True)
            del source_model
    tokenizer = tokenizer_for(config, special=mode not in ('cot', 'no_cot'))
    original_vocabulary = architecture['backbone']['vocab_size']
    model.resize_tokens(tokenizer, original_vocabulary)
    architecture = {**architecture, 'backbone': model.lm.config.to_dict(), 'mode': mode,
                    'initialized_from_phase1': mode == 'hybrid' and not skip_distillation,
                    'strategy': settings['strategy'], 'kind': 'phase2',
                    'base_vocabulary': original_vocabulary}
    if settings.get('implementation') == 'official_coconut' and mode == 'coconut':
        architecture.update(implementation='official_coconut',
                            special_token_ids=[tokenizer.convert_tokens_to_ids(token) for token in
                                               ['<|start-latent|>','<|end-latent|>','<|latent|>']],
                            eos_token_id=tokenizer.eos_token_id)
    model.set_strategy(settings['strategy'])
    model.gradient_checkpointing = config['gradient_checkpointing']
    model.cuda()
    def frozen_digest():
        digest = hashlib.sha256()
        count = 0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                digest.update(name.encode())
                digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
                count += parameter.numel()
        return {'sha256': digest.hexdigest(), 'parameter_count': count}

    frozen_before = frozen_digest()
    data_dir = ROOT / config['dataset']['prepared']
    rows, validation = read_records(data_dir / 'train.jsonl'), read_records(data_dir / 'valid.jsonl')
    stages = list(range(settings['max_latent_stage'] + 1 + int(settings['terminal_stage'])))
    if mode in ('cot', 'no_cot'):
        stages = [0]
    elif mode == 'coconut' and settings.get('initial_cot_checkpoint'):
        stages = [stage for stage in stages if stage > 0]
    reports = []
    # Optional adaptation is separate, preserving all original Phase 1 checkpoints.
    schedule = ([('adaptation', 0, settings['adapt_updates'])] if settings.get('adapt_updates', 0) else [])
    updates = settings.get('updates_per_stage', 0)
    if mode in ('cot', 'no_cot') and 'epochs' not in settings:
        # Match total Phase 2 optimizer updates of the latent curriculum.
        updates *= settings['max_latent_stage'] + 1 + int(settings['terminal_stage'])
    per_epoch = math.ceil(len(rows) / (config['training']['batch_size'] * config['training']['gradient_accumulation']))
    for stage in stages:
        count = updates
        if mode in ('cot', 'no_cot') and 'epochs' in settings:
            count = per_epoch * settings['epochs']
        elif 'stage_epochs' in settings:
            count = per_epoch * settings['stage_epochs'][stage]
        schedule.append((f'curriculum-{stage}', stage, count))
    if settings.get('only_stages') is not None:
        schedule = [item for item in schedule if item[1] in settings['only_stages']]
    for name, stage, updates in schedule:
        def make_batch(records, current_stage=stage):
            return collate([encode_curriculum(row, tokenizer, current_stage, settings['max_latent_stage'],
                                              settings['c_thought'], mode) for row in records],
                            tokenizer.eos_token_id, 'cuda')

        def compute_loss(batch):
            output = model(batch['input_ids'], batch['attention_mask'], batch.get('seed_positions'),
                            batch['latent_positions'], batch['labels'])
            return output.loss, {}

        report = train_updates(model, architecture, config, run_dir, name, updates, rows, validation,
                                make_batch, compute_loss, resume=resume, lr=settings['lr'])
        reports.append(report)
    export = Path(run_dir) / 'export'
    frozen_after = frozen_digest()
    if frozen_after != frozen_before:
        raise RuntimeError('Frozen parameters changed during Phase 2.')
    (Path(run_dir) / 'frozen-parameters.json').write_text(json.dumps(
        {'status': 'PASS', 'before': frozen_before, 'after': frozen_after}, indent=2) + '\n')
    save_checkpoint(export / 'model.pt', model, architecture, extra={'config': config, 'reports': reports})
    tokenizer.save_pretrained(export / 'tokenizer')
    (Path(run_dir) / 'phase2-report.json').write_text(json.dumps(reports, indent=2) + '\n')
    return reports
