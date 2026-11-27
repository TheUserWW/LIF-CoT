"""Answer-type aware final-answer extraction; no dependence on target values."""
import re
from decimal import Decimal, InvalidOperation

CHOICE_TASKS = {'date_understanding','disambiguation_qa','geometric_shapes','hyperbaton',
    'movie_recommendation','penguins_in_a_table','reasoning_about_colored_objects','ruin_names',
    'salient_translation_error_detection','snarks','temporal_sequences',
    'logical_deduction_three_objects','logical_deduction_five_objects','logical_deduction_seven_objects',
    'tracking_shuffled_objects_three_objects','tracking_shuffled_objects_five_objects',
    'tracking_shuffled_objects_seven_objects'}
YES_NO_TASKS = {'causal_judgement','navigate','sports_understanding','web_of_lies'}
NUMBER_TASKS = {'multistep_arithmetic_two','object_counting'}


def final_candidate(text):
    text = text.strip()
    matches = list(re.finditer(r'#{3,4}\s*|(?:final\s+)?answer\s*(?:is|:)\s*',text,re.I))
    if matches:
        return text[matches[-1].end():].strip().split('\n')[0].strip(), 'final_marker'
    starts = list(re.finditer(r'\\boxed\s*\{',text))
    if starts:
        start = starts[-1].end()
        depth = 1
        for i in range(start,len(text)):
            depth += (text[i]=='{') - (text[i]=='}')
            if depth == 0:
                return text[start:i], 'boxed'
        return None, 'unclosed_box'
    return (text, 'bare') if text else (None, 'empty')


def number(value):
    if value is None:
        return None
    value = value.strip().replace(',','').replace('$','')
    if value.endswith('.'):
        value = value[:-1]
    if not re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?',value):
        return None
    try:
        return str(Decimal(value).normalize())
    except InvalidOperation:
        return None


def grade(text, row):
    value, extraction = final_candidate(text)
    dataset, task = row['dataset'], row['category']
    reference_issue = None
    if dataset == 'math500':
        return {'predicted':value,'correct':None,'answer_parse_status':extraction,
                'grader':'pending_math_verify'}
    if dataset in ('gsm8k','svamp') or task in NUMBER_TASKS:
        predicted, expected = number(value), number(row['answer'])
        assert expected is not None, row
    elif task in CHOICE_TASKS:
        options = dict(re.findall(r'^\(([A-Z])\)\s*(.+)$',row.get('question',''),re.M))
        def option_label(candidate):
            match = re.fullmatch(r'\(?([A-Z])\)?[.\s]*',candidate or '',re.I)
            if match:
                return '('+match.group(1).upper()+')'
            def normalize(s):
                return ' '.join(s.strip().rstrip('.').casefold().split())
            matched = [k for k,v in options.items() if normalize(v)==normalize(candidate or '')]
            return '('+matched[0]+')' if len(matched)==1 else None
        predicted = option_label(value)
        expected = option_label(row['answer'])
        if expected is None:
            # Preserve malformed upstream MCQ records, e.g. a film title split
            # into two options at its comma. Grade the original textual target.
            def normalize(s):
                return ' '.join(s.strip().rstrip('.').casefold().split())
            predicted = normalize(value) if value else None
            expected = normalize(row['answer'])
            reference_issue = 'upstream_text_target_not_a_single_option'
    elif task in YES_NO_TASKS or task in ('boolean_expressions','formal_fallacies'):
        allowed = ({'yes','no'} if task in YES_NO_TASKS else
                   {'true','false'} if task == 'boolean_expressions' else {'valid','invalid'})
        candidate = (value or '').strip().rstrip('.').lower()
        predicted = candidate if candidate in allowed else None
        expected = row['answer'].strip().lower()
        assert expected in allowed
    elif task == 'dyck_languages':
        candidate = re.sub(r'\s+','',value or '')
        predicted = candidate if candidate and re.fullmatch(r'[()\[\]{}<>]+',candidate) else None
        expected = re.sub(r'\s+','',row['answer'])
    elif task == 'word_sorting':
        candidate = ' '.join((value or '').strip().rstrip('.').lower().split())
        predicted = candidate or None
        expected = ' '.join(row['answer'].lower().split())
    else:
        raise ValueError(f'Unregistered answer type: {dataset}/{task}')
    return {'predicted':predicted,'correct':predicted is not None and predicted==expected,
            'answer_parse_status':extraction if predicted is not None else 'unparseable',
            'reference_issue':reference_issue,
            'grader':'numeric_exact' if dataset in ('gsm8k','svamp') or task in NUMBER_TASKS else 'task_normalized_exact'}
