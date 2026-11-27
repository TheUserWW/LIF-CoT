"""Subprocess stage isolation, provenance, and the sequential Phase 1 -> Phase 2 contract."""
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml

from .data import validate_prepared
from .runtime import ROOT, log_event


def execute(arguments, run_dir, config_path, resume=False):
    command = [sys.executable, '-m', 'lif_cot.cli', *arguments, '--config', str(config_path),
               '--run-dir', str(run_dir)]
    if resume:
        command.append('--resume')
    environment = os.environ.copy()
    environment['PYTHONUNBUFFERED'] = '1'
    with (Path(run_dir) / 'console.log').open('a', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
        result = process.wait()
    if result:
        raise subprocess.CalledProcessError(result, command)


def start_run(config, config_path, requested_run=None, resume=False, baseline=None):
    stamp = datetime.now(UTC).strftime('%Y%m%d-%H%M%S')
    run_dir = Path(requested_run or ROOT / 'outputs' / f"{config['name']}-{stamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / 'config.yaml').exists():
        if not resume:
            raise ValueError('Run already exists. Use --resume or a new --run-dir.')
        previous = yaml.safe_load((run_dir / 'config.yaml').read_text())
        if previous != config:
            raise ValueError('Exact resume requires an unchanged run config.')
    else:
        (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    config_path = run_dir / 'config.yaml'
    data_manifest = validate_prepared(config, ROOT)
    recorded_manifest = run_dir / 'data-manifest.json'
    if recorded_manifest.exists() and json.loads(recorded_manifest.read_text()) != data_manifest:
        raise ValueError('Run data differs from the original manifest; exact resume is not possible.')
    recorded_manifest.write_text(json.dumps(data_manifest, indent=2) + '\n')
    provenance = {'created_utc': stamp, 'scope': config.get('scope', 'small_subset_demonstration_not_paper_reproduction'),
                  'python': sys.version, 'gpu': torch.cuda.get_device_name(0),
                  'packages': {p: importlib.metadata.version(p) for p in ('torch', 'transformers', 'tokenizers')},
                  'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (ROOT / 'lif_cot').rglob('*.py')}}
    if not (run_dir / 'environment.json').exists():
        (run_dir / 'environment.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (ROOT / 'outputs/latest.json').write_text(json.dumps({'run_dir': str(run_dir)}) + '\n')
    try:
        if baseline is None or baseline == 'implicit':
            for stage in ('teacher', 'student', 'emulator', 'coupled'):
                execute(['train-stage', '--stage', stage], run_dir, config_path, resume)
            execute(['evaluate', '--phase1'], run_dir, config_path)
        if baseline != 'implicit':
            options = ['phase2']
            if baseline is not None:
                options += ['--mode', 'hybrid' if baseline == 'hybrid_no_phase1' else baseline]
                if baseline == 'hybrid_no_phase1':
                    options += ['--skip-distillation']
            execute(options, run_dir, config_path, resume)
            execute(['evaluate'], run_dir, config_path)
        log_event(run_dir / 'metrics.jsonl', event='run_complete', status='PASS', run_dir=str(run_dir))
        (run_dir / 'complete.json').write_text(json.dumps({'status': 'PASS', 'run_dir': str(run_dir)}) + '\n')
    except Exception as error:
        log_event(run_dir / 'metrics.jsonl', event='run_failed', error=str(error))
        raise
    return run_dir
