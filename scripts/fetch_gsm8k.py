"""Download and hash-check pinned ICoT GSM8K representations outside Git."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
        shutil.copyfile(target / 'train_no_aug.txt', target / 'train.txt')
    (target / 'download-manifest.json').write_text(json.dumps({
        'revision': specification['revision'], 'augmented_training_pool': args.augmented,
        'train_txt_source': 'train.txt' if args.augmented else 'train_no_aug.txt', 'sha256': sources}, indent=2) + '\n')
    print('Data preparation complete. Downloaded datasets remain ignored by Git.')


if __name__ == '__main__':
    main()
