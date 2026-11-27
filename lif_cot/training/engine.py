import time
from pathlib import Path

import torch

from ..runtime import (
    autocast_context,
    example_indices,
    log_event,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)


def train_updates(model, architecture, config, run_dir, stage, updates, rows, validation,
                  make_batch, compute_loss, train_mode=True, resume=False, lr=None):
    """One update includes configurable microbatches; checkpoints include all RNG/optimizer state."""
    settings = config['training']
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr or settings['lr'], weight_decay=settings['weight_decay'])
    checkpoint = Path(run_dir) / stage / 'checkpoint.pt'
    start = 0
    if resume and checkpoint.exists():
        payload = read_checkpoint(checkpoint)
        progress = restore_checkpoint(payload, model, optimizer)
        if payload['architecture'] != architecture:
            raise ValueError('Checkpoint architecture differs from the requested stage.')
        start = progress['update']
        del payload
    log_path = Path(run_dir) / 'metrics.jsonl'
    model.train(train_mode)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()

    @torch.no_grad()
    def validation_loss():
        model.eval()
        values = []
        limit = settings.get('validation_examples', 4)
        for row in (validation if limit == 0 else validation[:limit]):
            with autocast_context(config):
                loss, _ = compute_loss(make_batch([row]))
            values.append(float(loss))
        model.train(train_mode)
        return sum(values) / len(values)

    initial_loss = validation_loss()
    best_validation = initial_loss
    if resume and checkpoint.exists():
        best_validation = progress.get('best_validation_loss', initial_loss)
    log_event(log_path, event='stage_start', stage=stage, start_update=start, target_updates=updates,
              validation_loss=initial_loss, parameters=sum(p.numel() for p in model.parameters()),
              trainable_parameters=sum(p.numel() for p in parameters))
    last_loss = None
    bad_validations = progress.get('bad_validations', 0) if resume and checkpoint.exists() else 0
    stopped_early = False
    actual_updates = start
    accumulation = settings['gradient_accumulation']
    already_stopped = bool(settings.get('early_stopping_patience', 0) and
                           bad_validations >= settings['early_stopping_patience'])
    stopped_early = already_stopped
    for update in range(start, start if already_stopped else updates):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        details = {}
        for micro in range(accumulation):
            indices = example_indices(update, micro, settings['batch_size'], accumulation, len(rows), config['seed'])
            batch = make_batch([rows[index] for index in indices])
            with autocast_context(config):
                loss, parts = compute_loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in {stage} at update {update}.')
            (loss / accumulation).backward()
            total_loss += float(loss.detach()) / accumulation
            details = {key: float(value) for key, value in parts.items()}
            del loss, batch, parts
        norm = torch.nn.utils.clip_grad_norm_(parameters, settings['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        actual_updates = update + 1
        last_loss = total_loss
        if (update + 1) % settings['log_every'] == 0 or update == start:
            log_event(log_path, event='update', stage=stage, update=update + 1, loss=total_loss,
                      gradient_norm=float(norm), elapsed_seconds=round(time.monotonic() - started, 2),
                      peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3), **details)
        if (update + 1) % settings['checkpoint_every'] == 0 or update + 1 == updates:
            current_validation = validation_loss()
            improved = current_validation < best_validation - settings.get('min_validation_improvement', 0.0)
            if improved or not (checkpoint.parent / 'best-model.pt').exists():
                best_validation = current_validation
                bad_validations = 0
                save_checkpoint(checkpoint.parent / 'best-model.pt', model, architecture,
                                progress={'update': update + 1, 'validation_loss': current_validation})
            else:
                bad_validations += 1
            log_event(log_path, event='validation', stage=stage, update=update + 1,
                      loss=current_validation, best_loss=best_validation)
            save_checkpoint(checkpoint, model, architecture, optimizer,
                            {'update': update + 1, 'stage': stage, 'best_validation_loss': best_validation,
                             'bad_validations': bad_validations},
                            {'config': config})
            if update + 1 in settings.get('stage_milestones', {}).get(stage, []):
                import shutil
                shutil.copyfile(checkpoint.parent / 'best-model.pt',
                                checkpoint.parent / f'milestone-{update + 1}.pt')
            patience = settings.get('early_stopping_patience', 0)
            if patience and bad_validations >= patience:
                stopped_early = True
                log_event(log_path, event='early_stopping', stage=stage, update=actual_updates,
                          patience=patience, best_validation_loss=best_validation)
                break
    final_validation = validation_loss()
    report = {'stage': stage, 'status': 'PASS', 'optimizer_updates': actual_updates,
              'target_optimizer_updates': updates, 'stopped_early': stopped_early,
              'initial_validation_loss': initial_loss, 'final_validation_loss': final_validation,
              'last_training_loss': last_loss, 'elapsed_seconds': round(time.monotonic() - started, 2),
              'best_validation_loss': best_validation,
              'peak_gpu_gib': round(torch.cuda.max_memory_allocated() / 2**30, 3),
              'checkpoint': str(checkpoint)}
    if updates == 0 and not checkpoint.exists():
        save_checkpoint(checkpoint, model, architecture, optimizer, {'update': 0, 'stage': stage}, {'config': config})
    if settings.get('select_best_at_stage_end', False) and (checkpoint.parent / 'best-model.pt').exists():
        selected = read_checkpoint(checkpoint.parent / 'best-model.pt')
        model.load_state_dict(selected['model'], strict=True)
        report['selected_checkpoint'] = str(checkpoint.parent / 'best-model.pt')
        report['selected_update'] = selected['progress']['update']
        report['selection_metric'] = 'mean per-example loss on the complete held-out validation set'
        del selected
    log_event(log_path, event='stage_complete', **report)
    return report
