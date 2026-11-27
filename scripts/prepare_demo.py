"""Prepare disjoint, self-generated arithmetic records for the smoke run."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lif_cot.data import prepare_dataset
from lif_cot.runtime import load_config, tokenizer_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/smoke.yaml')
    args = parser.parse_args()
    config = load_config(ROOT / args.config)
    source = (ROOT / config['dataset']['source']).resolve()
    if source != (ROOT / 'datasets/source/demo').resolve():
        raise ValueError('Demo generation is restricted to datasets/source/demo.')
    source.mkdir(parents=True, exist_ok=True)
    for filename, offset, count in [('train.txt', 0, 16), ('valid.txt', 16, 4), ('test.txt', 20, 4)]:
        lines = []
        for index in range(offset, offset + count):
            first, second = 10 + index, 1 + index % 5
            answer = first + second
            question = f'A box starts with {first} counters and receives {second} more. How many counters are there?'
            steps = f'<<{first}+{second}={answer}>> <<{answer}*1={answer}>>'
            lines.append(f'{question}||{steps} #### {answer}\n')
        (source / filename).write_text(''.join(lines), encoding='utf-8')
    manifest = prepare_dataset(config, tokenizer_for(config), ROOT)
    print(json.dumps({'purpose': 'synthetic execution test only', 'splits': manifest['splits']}, indent=2))


if __name__ == '__main__':
    main()
