import json
from pathlib import Path

import pytest

from lif_cot.benchmark_scoring import final_candidate, grade


def example(dataset='gsm8k',category='arithmetic',answer='4'):
    return {'dataset':dataset,'category':category,'answer':answer}


def test_numeric_and_final_extraction():
    assert grade('### 4',example())['correct']
    assert grade('#### 4.00',example())['correct']
    assert grade('### 40',example())['correct'] is False
    assert grade('2 + 2 = 4',example())['correct'] is False
    assert final_candidate(r'\boxed{\frac{2}{4}}')[0] == r'\frac{2}{4}'
    assert grade('',example())['answer_parse_status'] == 'unparseable'


def test_categories_and_false_positive_guards():
    choice = example('bbh','date_understanding','(A)')
    assert grade('The answer is (A).',choice)['correct']
    assert not grade('A cat is here',choice)['correct']
    formal = example('bbh','formal_fallacies','invalid')
    assert grade('### INVALID',formal)['correct']
    assert not grade('### valid',formal)['correct']
    assert grade('### ] )',example('bbh','dyck_languages','])'))['correct']


def test_every_official_non_math_target_self_grades():
    root = Path(__file__).resolve().parents[1]/'datasets/benchmark-suite-v1'
    if not all((root / f'{name}.jsonl').is_file() for name in ('gsm8k', 'svamp', 'bbh')):
        pytest.skip('Optional complete benchmark datasets have not been downloaded.')
    for name in ('gsm8k','svamp','bbh'):
        for line in (root/f'{name}.jsonl').read_text().splitlines():
            row = json.loads(line)
            assert grade('### '+row['answer'],row)['correct'], row
