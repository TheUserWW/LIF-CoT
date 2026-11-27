"""Fetch optional pinned upstream files for equivalence tests, never for release."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-source', type=Path, help='An existing upstream checkout; bytes are still verified.')
    args = parser.parse_args()
    specification = json.loads((ROOT / 'references/upstream.json').read_text())['implicit_cot']
    target = ROOT / 'third_party/implicit-cot-v1'
    for relative, expected in specification['optional_test_files'].items():
        destination = target / relative
        if args.local_source:
            content = (args.local_source / relative).read_bytes().replace(b'\r\n', b'\n')
        else:
            url = f"https://raw.githubusercontent.com/da03/implicit_chain_of_thought/{specification['revision']}/{relative}"
            request = urllib.request.Request(url, headers={'User-Agent': 'LIF-CoT-reference-tests/0.1'})
            with urllib.request.urlopen(request, timeout=60) as response:
                content = response.read(expected['bytes'] + 1)
        if len(content) != expected['bytes'] or hashlib.sha256(content).hexdigest() != expected['sha256']:
            raise ValueError(f'Pinned upstream content mismatch: {relative}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        print(f'Verified optional reference: {relative}')
    (target / 'src/models/__init__.py').touch()
    print('Reference files stay in ignored third_party/ and are not redistributed.')


if __name__ == '__main__':
    main()
