"""Download and hash-check pinned ICoT GSM8K representations outside Git."""
import argparse
import hashlib
import json
import re
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_REVISION = '3101c7d5072418e28b9008a6636bde82a006892c'
OFFICIAL_TRAIN_SHA256 = '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'


def original_equation_lines(raw, validation_questions):
    """Preserve original-only membership and use the same units as dev/test."""
    def normalize(text):
        return ' '.join(text.split()).casefold()
    for row in raw:
        if normalize(row['question']) in validation_questions:
            continue
        rationale, answer = row['answer'].rsplit('####', 1)
        steps = re.findall(r'<<[^<>]+>>', rationale)
        question = ' '.join(row['question'].split())
        yield question + '||' + ' '.join(steps) + ' #### ' + answer.strip() + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--augmented', action='store_true', help='Also fetch the larger historical augmented train.txt.')
    args = parser.parse_args()
    specification = json.loads((ROOT / 'references/upstream.json').read_text())['implicit_cot']
    target = ROOT / 'datasets/source/gsm8k-icot'
    target.mkdir(parents=True, exist_ok=True)
    names = ['train_no_aug.txt', 'valid.txt', 'test.txt'] + (['train.txt'] if args.augmented else [])
    sources = {}
    for name in names:
        expected = specification['gsm8k_files'][name]
        file = target / name
        if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == expected['sha256']:
            print(f'Already verified: {name}')
        else:
            host = 'media.githubusercontent.com/media' if expected['lfs'] else 'raw.githubusercontent.com'
            url = f"https://{host}/da03/implicit_chain_of_thought/{specification['revision']}/data/gsm8k/{name}"
            temporary = file.with_suffix('.download')
            request = urllib.request.Request(url, headers={'User-Agent': 'LIF-CoT-data-preparation/0.1'})
            print(f'Downloading {name}: {expected["bytes"]:,} bytes', flush=True)
            digest, size = hashlib.sha256(), 0
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open('wb') as output:
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > expected['bytes']:
                        raise ValueError(f'Download exceeds pinned size: {name}')
                    digest.update(block)
                    output.write(block)
            if size != expected['bytes'] or digest.hexdigest() != expected['sha256']:
                raise ValueError(f'Pinned dataset content mismatch: {name}')
            temporary.replace(file)
            print(f'Verified: {name}')
        sources[name] = expected['sha256']
    if not args.augmented:
        # train_no_aug.txt contains natural language, unlike v1 valid/test.
        # Obtain the equation annotations from the pinned original GSM8K JSON.
        raw_file = target / 'official-train.jsonl'
        if not raw_file.exists():
            cache = ROOT / 'datasets/prepared/gsm8k-original-full-v1/official-train.jsonl'
            if cache.exists():
                shutil.copyfile(cache, raw_file)
            else:
                url = f'https://raw.githubusercontent.com/openai/grade-school-math/{OFFICIAL_REVISION}/grade_school_math/data/train.jsonl'
                with urllib.request.urlopen(url, timeout=120) as response:
                    raw_file.write_bytes(response.read())
        assert hashlib.sha256(raw_file.read_bytes()).hexdigest() == OFFICIAL_TRAIN_SHA256
        raw = [json.loads(line) for line in raw_file.read_text().splitlines()]
        validation = {' '.join(line.split('||', 1)[0].split()).casefold()
                      for line in (target / 'valid.txt').read_text().splitlines() if '||' in line}
        lines = list(original_equation_lines(raw, validation))
        assert len(raw) == 7473 and len(validation) == 500 and len(lines) == 6973
        (target / 'train.txt').write_text(''.join(lines), encoding='utf-8')
        sources['official-train.jsonl'] = OFFICIAL_TRAIN_SHA256
    (target / 'download-manifest.json').write_text(json.dumps({
        'revision': specification['revision'], 'augmented_training_pool': args.augmented,
        'train_txt_source': 'pinned_augmented_train' if args.augmented else 'official_equation_annotations_excluding_dev',
        'generated_train_sha256': hashlib.sha256((target / 'train.txt').read_bytes()).hexdigest(),
        'sha256': sources}, indent=2) + '\n')
    print('Data preparation complete. Downloaded datasets remain ignored by Git.')


if __name__ == '__main__':
    main()
