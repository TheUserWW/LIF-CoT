"""Prepare every original GSM8K training item with a fixed, disjoint dev split.

Uses the 500-question ICoT-v1 dev partition for compatibility. Official raw
questions and answers are checked against the equation-only v1 representation.
No augmented examples and no token-length filtering are used.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lif_cot.benchmark_data import fetch
from lif_cot.data import encode_curriculum, encode_implicit, normalized_question, parse_official
from lif_cot.runtime import tokenizer_for

TARGET = ROOT / 'datasets/prepared/gsm8k-original-full-v1'
REVISION = '3101c7d5072418e28b9008a6636bde82a006892c'


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    upstream = ROOT / 'datasets/source/gsm8k-icot'
    urls = {split: f'https://raw.githubusercontent.com/openai/grade-school-math/{REVISION}/grade_school_math/data/{split}.jsonl'
            for split in ('train', 'test')}
    raw = {}
    for split, url in urls.items():
        file = TARGET / f'official-{split}.jsonl'
        if not file.exists():
            file.write_bytes(fetch(url))
        with file.open() as source:
            raw[split] = [json.loads(line) for line in source if line.strip()]
    assert len(raw['train']) == 7473 and len(raw['test']) == 1319
    legacy = {}
    valid_questions = set()
    duplicate_count = 0
    for split, filename in [('train', 'train_no_aug.txt'), ('valid', 'valid.txt'), ('test', 'test.txt')]:
        for record in parse_official(upstream / filename):
            key = normalized_question(record['question'])
            if split == 'valid':
                valid_questions.add(key)
            if key in legacy:
                assert legacy[key]['answer'] == record['answer'], key
                duplicate_count += 1
            else:
                legacy[key] = record
    assert len(valid_questions) == 500
    records = {'train': [], 'valid': [], 'test': []}
    for source_split, rows in raw.items():
        for index, original in enumerate(rows):
            key = normalized_question(original['question'])
            assert key in legacy, ('missing original item', source_split, index)
            row = dict(legacy[key])
            answer = original['answer'].rsplit('####', 1)[1].strip()
            assert row['answer'].replace(',', '') == answer.replace(',', ''), (source_split, index)
            row.update(question=original['question'], answer=answer, id=f'{source_split}/{index}',
                       original_solution=original['answer'], source_split=source_split)
            split = 'test' if source_split == 'test' else ('valid' if key in valid_questions else 'train')
            records[split].append(row)
    assert {key:len(value) for key,value in records.items()} == {'train':6973,'valid':500,'test':1319}
    question_sets = {split:{normalized_question(r['question']) for r in rows} for split,rows in records.items()}
    for left,right in [('train','valid'),('train','test'),('valid','test')]:
        assert not question_sets[left] & question_sets[right], (left,right)
    tokenizer = tokenizer_for({'backbone':'gpt2'})
    special = tokenizer_for({'backbone':'gpt2'}, special=True)
    lengths = {}
    for split,rows in records.items():
        lengths[split] = {'implicit_max':0, 'curriculum_max':0, 'max_steps':0}
        for row in rows:
            ni = len(encode_implicit(row, tokenizer)['input_ids'])
            nc = max(len(encode_curriculum(row,special,k,3,2)['input_ids']) for k in range(5))
            lengths[split]['implicit_max'] = max(lengths[split]['implicit_max'],ni)
            lengths[split]['curriculum_max'] = max(lengths[split]['curriculum_max'],nc)
            lengths[split]['max_steps'] = max(lengths[split]['max_steps'],len(row['steps']))
            assert max(ni,nc) <= 1024, (split,row['id'],ni,nc)
        file = TARGET / f'{split}.jsonl'
        if file.exists():
            with file.open() as previous:
                previous_rows=[json.loads(line) for line in previous if line.strip()]
            assert previous_rows==rows,('Prepared records changed semantically',split)
        # Escape U+2028/U+0085 inside strings so both physical-line readers and
        # generic splitlines() readers retain every original record intact.
        file.write_text(''.join(json.dumps(row,ensure_ascii=True)+'\n' for row in rows),encoding='utf-8')
    selection = {'source':'datasets/source/gsm8k-icot','prepared':str(TARGET.relative_to(ROOT)),
                 'source_mode':'original_full','candidate_pool':0,'train_size':0,'valid_size':0,'test_size':0,
                 'max_tokens':1024,'max_steps':256}
    manifest = {'source':str(upstream), 'seed':1234, 'selection_config':selection,
                'scope':'All 7473 original training items: 6973 optimization, 500 held-out validation; 1319 official test items.',
                'step_definition':'Equation-only steps from original ICoT 2023 v1; shared by all five systems.',
                'revision':REVISION,'urls':urls,'no_augmented_examples':True,'length_filtering':False,
                'jsonl_encoding':'ASCII-escaped JSON strings; original Unicode preserved after JSON decoding',
                'duplicate_legacy_rows_ignored':duplicate_count,'lengths':lengths,'splits':{}}
    for split in records:
        file = TARGET / f'{split}.jsonl'
        manifest['splits'][split] = {'count':len(records[split]),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
    manifest['source_sha256'] = {name:hashlib.sha256((upstream/name).read_bytes()).hexdigest()
                                 for name in ['train_no_aug.txt','valid.txt','test.txt']}
    manifest['raw_sha256'] = {split:hashlib.sha256((TARGET/f'official-{split}.jsonl').read_bytes()).hexdigest()
                              for split in raw}
    (TARGET/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__ == '__main__':
    main()
