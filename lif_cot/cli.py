import argparse
import json
from pathlib import Path

import torch

from .data import prepare_dataset, validate_prepared
from .runtime import ROOT, load_config, tokenizer_for


def resolve_run(value):
    if value:
        return Path(value).resolve()
    pointer = ROOT / 'outputs/latest.json'
    if not pointer.exists():
        raise FileNotFoundError('No run yet; specify --run-dir or start training.')
    return Path(json.loads(pointer.read_text())['run_dir'])


def main():
    parser = argparse.ArgumentParser(description='LIF-CoT: Layerwise Injection and Feedback')
    parser.add_argument('action', choices=['prepare', 'check', 'train', 'train-stage', 'phase2',
                                         'evaluate', 'infer', 'status', 'baseline'])
    parser.add_argument('--config', default='configs/gpt2_sample.yaml')
    parser.add_argument('--run-dir')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stage', choices=['teacher', 'student', 'emulator', 'coupled'])
    parser.add_argument('--mode', choices=['hybrid', 'coconut', 'cot', 'no_cot'], default='hybrid')
    parser.add_argument('--baseline', choices=['no_cot', 'cot', 'implicit', 'coconut', 'hybrid_no_phase1'])
    parser.add_argument('--skip-distillation', action='store_true')
    parser.add_argument('--phase1', action='store_true')
    parser.add_argument('--checkpoint')
    parser.add_argument('--question', default='A shop has 12 apples and sells 5. How many apples remain?')
    parser.add_argument('--latent-steps', type=int, default=6)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.action == 'prepare':
        print(json.dumps(prepare_dataset(config, tokenizer_for(config), ROOT), indent=2))
    elif args.action == 'check':
        from transformers import GPT2Config

        from .models.hybrid import HybridReasoner
        cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, n_positions=32, vocab_size=64).to_dict()
        model = HybridReasoner(cfg, mixture_size=64).cuda()
        model.set_strategy('A')
        model.gradient_checkpointing = True
        model.train()
        ids = torch.tensor([[3, 4, 5, 6, 7, 8]], device='cuda')
        output = model(ids, torch.ones_like(ids), torch.tensor([2], device='cuda'),
                        [torch.tensor([3], device='cuda')], labels=ids)
        output.loss.backward()
        assert torch.isfinite(output.loss)
        assert all(p.grad is None for p in model.emulator.parameters())
        print(json.dumps({'status': 'PASS', 'gpu': torch.cuda.get_device_name(0),
                          'hybrid_forward_backward': 'PASS', 'frozen_emulator': 'PASS'}))
    elif args.action in ('train', 'baseline'):
        from .orchestrator import start_run
        data = ROOT / config['dataset']['prepared']
        if not (data / 'manifest.json').exists():
            prepare_dataset(config, tokenizer_for(config), ROOT)
        validate_prepared(config, ROOT)
        baseline = args.baseline if args.action == 'baseline' else None
        if args.action == 'baseline' and baseline is None:
            parser.error('--baseline is required for baseline training.')
        print(start_run(config, args.config, args.run_dir, args.resume, baseline))
    elif args.action == 'train-stage':
        from .training.phase1 import train_phase1_stage
        if args.stage is None:
            parser.error('--stage is required.')
        train_phase1_stage(config, resolve_run(args.run_dir), args.stage, args.resume)
    elif args.action == 'phase2':
        from .training.phase2 import train_phase2
        train_phase2(config, resolve_run(args.run_dir), args.resume, args.mode, args.skip_distillation)
    elif args.action == 'evaluate':
        from .evaluation import evaluate_checkpoint
        run_dir = resolve_run(args.run_dir)
        phase1_path = run_dir / 'coupled/best-model.pt'
        if not phase1_path.exists():
            phase1_path = run_dir / 'coupled/checkpoint.pt'
        checkpoint = args.checkpoint or (phase1_path if args.phase1 else run_dir / 'export/model.pt')
        output = run_dir / ('phase1-evaluation.json' if args.phase1 else 'evaluation.json')
        evaluate_checkpoint(config, checkpoint, output, phase1=args.phase1)
    elif args.action == 'infer':
        from .evaluation import infer
        checkpoint = args.checkpoint or resolve_run(args.run_dir) / 'export/model.pt'
        print(json.dumps(infer(config, checkpoint, args.question, args.latent_steps, args.max_new_tokens),
                         ensure_ascii=False, indent=2))
    elif args.action == 'status':
        run_dir = resolve_run(args.run_dir)
        log = run_dir / 'metrics.jsonl'
        print(json.dumps({'run_dir': str(run_dir), 'complete': (run_dir / 'complete.json').exists(),
                          'recent': [json.loads(line) for line in log.read_text().splitlines()[-8:]]
                          if log.exists() else []}, indent=2))


if __name__ == '__main__':
    main()
