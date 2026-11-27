"""Regression for the natural-language/equation split mismatch found in audit."""
from scripts.prepare_gsm8k_research import equation_record


def test_original_training_rationale_uses_equations_not_words():
    original = {'question': 'How many clips?',
                'answer': 'Half is <<48/2=24>>24; total <<48+24=72>>72.\n#### 72'}
    legacy = {'question': original['question'], 'answer': '72',
              'steps': ['Half', 'is', '24;', 'total', '72.']}
    row = equation_record(original, legacy, 'train', 0)
    assert row['steps'] == ['<<48/2=24>>', '<<48+24=72>>']
    assert row['answer'] == '72' and row['original_solution'] == original['answer']
    # Identical rationale units for the held-out representation.
    held_out = dict(legacy, steps=row['steps'], is_validation=True)
    assert equation_record(original, held_out, 'train', 0)['steps'] == row['steps']


def test_missing_annotation_keeps_example_with_no_invented_steps():
    original = {'question': 'Count?', 'answer': 'There are two.\n#### 2'}
    legacy = {'question': 'Count?', 'answer': '2', 'steps': ['There', 'are', 'two.']}
    assert equation_record(original, legacy, 'train', 1)['steps'] == []


def test_changed_held_out_equations_are_rejected():
    import pytest
    original = {'question': 'Count?', 'answer': '<<1+1=2>>\n#### 2'}
    legacy = {'answer': '2', 'steps': ['<<2+0=2>>']}
    with pytest.raises(AssertionError, match='equations differ'):
        equation_record(original, legacy, 'test', 1)


def test_default_sample_source_uses_equations_and_excludes_dev():
    from scripts.fetch_gsm8k import original_equation_lines
    raw = [{'question':'Train question', 'answer':'One plus one <<1+1=2>>2.\n#### 2'},
           {'question':'Held out', 'answer':'<<2+2=4>>\n#### 4'}]
    assert list(original_equation_lines(raw, {'held out'})) == [
        'Train question||<<1+1=2>> #### 2\n']
