"""Pinned, unmodified public evaluation sets and a common canonical record format."""
import hashlib
import io
import json
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets/benchmark-suite-v1'


def fetch(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'latent-cot-research-evaluation/1.0'})
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read_records(name):
    return [json.loads(s) for s in (DATA / f'{name}.jsonl').read_text().splitlines()]


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest_file = DATA / 'manifest.json'
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        for name, record in manifest['datasets'].items():
            assert digest((DATA / f'{name}.jsonl').read_bytes()) == record['sha256']
        return manifest

    repos = {'gsm8k': 'openai/grade-school-math', 'svamp': 'arkilpatel/SVAMP',
             'bbh': 'suzgunmirac/BIG-Bench-Hard'}
    def github_head(item):
        name, repo = item
        sha = json.loads(fetch(f'https://api.github.com/repos/{repo}/commits/HEAD'))['sha']
        return name, sha
    with ThreadPoolExecutor(max_workers=3) as pool:
        revisions = dict(pool.map(github_head, repos.items()))
    hf_info = json.loads(fetch('https://huggingface.co/api/datasets/HuggingFaceH4/MATH-500'))
    revisions['math500'] = hf_info['sha']
    math_files = [s['rfilename'] for s in hf_info['siblings'] if s['rfilename'].endswith('.jsonl')]
    assert 'test.jsonl' in math_files, math_files
    urls = {
        'gsm8k': f'https://raw.githubusercontent.com/{repos["gsm8k"]}/{revisions["gsm8k"]}/grade_school_math/data/test.jsonl',
        'svamp': f'https://raw.githubusercontent.com/{repos["svamp"]}/{revisions["svamp"]}/SVAMP.json',
        'bbh': f'https://codeload.github.com/{repos["bbh"]}/zip/{revisions["bbh"]}',
        'math500': f'https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/{revisions["math500"]}/test.jsonl',
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(fetch, urls.values()))
    raw = dict(zip(urls, values))
    records = {name: [] for name in urls}
    for i, line in enumerate(raw['gsm8k'].decode().splitlines()):
        row = json.loads(line)
        solution, answer = row['answer'].rsplit('####', 1)
        records['gsm8k'].append({'dataset':'gsm8k','id':str(i),'category':'arithmetic',
            'question':row['question'],'answer':answer.strip(),'solution':solution.strip()})
    for row in json.loads(raw['svamp']):
        records['svamp'].append({'dataset':'svamp','id':str(row['ID']),'category':row['Type'],
            'question':row['Body'].strip()+' '+row['Question'].strip(),
            'answer':str(row['Answer']),'solution':row['Equation']})
    for line in raw['math500'].decode().splitlines():
        row = json.loads(line)
        records['math500'].append({'dataset':'math500','id':row['unique_id'],
            'category':row['subject'],'level':row['level'],'question':row['problem'],
            'answer':row['answer'],'solution':row['solution']})
    with zipfile.ZipFile(io.BytesIO(raw['bbh'])) as archive:
        files = sorted(n for n in archive.namelist() if re.search(r'/bbh/[^/]+\.json$', n))
        assert len(files) == 27, files
        for name in files:
            task = Path(name).stem
            for i, row in enumerate(json.loads(archive.read(name))['examples']):
                records['bbh'].append({'dataset':'bbh','id':f'{task}/{i}','category':task,
                    'question':row['input'],'answer':row['target']})
    expected = {'gsm8k':1319,'svamp':1000,'bbh':6511,'math500':500}
    train = [json.loads(s) for s in (ROOT/'datasets/prepared/gsm8k-sample/train.jsonl').read_text().splitlines()]
    def normalize(s):
        return ' '.join(s.lower().split())
    training_questions = {normalize(s['question']) for s in train}
    manifest = {'format_version':1,'datasets':{},'scope':'full public evaluation sets; no sampling'}
    for name, rows in records.items():
        assert len(rows) == expected[name], (name,len(rows))
        assert len({r['id'] for r in rows}) == len(rows)
        for row in rows:
            row['exact_training_question_overlap'] = normalize(row['question']) in training_questions
        content = ''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows).encode()
        (DATA/f'{name}.jsonl').write_bytes(content)
        (DATA/f'{name}.source').write_bytes(raw[name])
        manifest['datasets'][name] = {'count':len(rows),'categories':len({r['category'] for r in rows}),
            'sha256':digest(content),'upstream_sha256':digest(raw[name]),'revision':revisions[name],
            'source_url':urls[name],'training_question_overlap':sum(r['exact_training_question_overlap'] for r in rows)}
    manifest_file.write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    print(json.dumps(prepare(),indent=2),flush=True)
