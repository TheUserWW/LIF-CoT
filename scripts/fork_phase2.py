"""Reuse one completed Phase 1 system for controlled A/B/C Phase 2 comparisons."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from lif_cot.data import validate_prepared
from lif_cot.orchestrator import execute
from lif_cot.runtime import ROOT, load_config, log_event

parser = argparse.ArgumentParser()
parser.add_argument('--from-run', required=True)
parser.add_argument('--config', required=True)
parser.add_argument('--run-dir', required=True)
args = parser.parse_args()
source = Path(args.from_run).resolve()
target = Path(args.run_dir).resolve()
config = load_config(args.config)
original = load_config(source / 'config.yaml')
manifest = validate_prepared(config, ROOT)
if json.loads((source / 'data-manifest.json').read_text()) != manifest:
    raise ValueError('The prepared data no longer matches the source experiment.')
for key in ('dataset', 'backbone', 'phase1', 'seed'):
    if original[key] != config[key]:
        raise ValueError(f'Cannot reuse Phase 1 with a different {key}.')
if target.exists():
    raise FileExistsError('Choose a new run directory to preserve existing experiments.')
if not (source / 'phase1-evaluation.json').exists():
    raise ValueError('The source run must have an independent Phase 1 evaluation.')
target.mkdir(parents=True)
for relative in ('coupled/best-model.pt', 'phase1-evaluation.json', 'data-manifest.json'):
    source_file = source / relative
    destination = target / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source_file, destination)
    except OSError:
        shutil.copy2(source_file, destination)
# Atomic checkpoint replacement during later work cannot modify the source hardlink.
config_path = target / 'config.yaml'
config_path.write_text(yaml.safe_dump(config, sort_keys=False))
(target / 'origin.json').write_text(json.dumps({'phase1_source_run': str(source),
                                              'phase1_checkpoint_reused': True}, indent=2) + '\n')
execute(['phase2'], target, config_path)
execute(['evaluate'], target, config_path)
log_event(target / 'metrics.jsonl', event='run_complete', status='PASS', run_dir=str(target))
(target / 'complete.json').write_text(json.dumps({'status': 'PASS', 'run_dir': str(target)}) + '\n')
print(target)
