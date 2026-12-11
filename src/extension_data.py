"""Cross-task datasets and text transformations."""
import hashlib
import re
from collections import Counter
import numpy as np
import pandas as pd
from .config import Config, LOCAL
from .data_preparation import load_gsm8k, make_split

TOPICS = ['World', 'Sports', 'Business', 'Science']
# Verb forms used for tense conversion.
VERBS = {'have': ('has', 'had'), 'need': ('needs', 'needed'), 'cost': ('costs', 'cost'),
         'pay': ('pays', 'paid'), 'spend': ('spends', 'spent'), 'earn': ('earns', 'earned'),
         'make': ('makes', 'made'), 'get': ('gets', 'got'), 'buy': ('buys', 'bought'),
         'sell': ('sells', 'sold'), 'save': ('saves', 'saved'), 'take': ('takes', 'took'),
         'run': ('runs', 'ran'), 'eat': ('eats', 'ate'), 'read': ('reads', 'read'),
         'collect': ('collects', 'collected'), 'receive': ('receives', 'received'),
         'use': ('uses', 'used'), 'work': ('works', 'worked'), 'weigh': ('weighs', 'weighed'),
         'produce': ('produces', 'produced'), 'want': ('wants', 'wanted'),
         'walk': ('walks', 'walked'), 'drink': ('drinks', 'drank'), 'lose': ('loses', 'lost'),
         'give': ('gives', 'gave'), 'contain': ('contains', 'contained'),
         'score': ('scores', 'scored'), 'plant': ('plants', 'planted'),
         'purchase': ('purchases', 'purchased'), 'finish': ('finishes', 'finished'),
         'travel': ('travels', 'traveled'), 'leave': ('leaves', 'left')}


def load_ag_news():
    return pd.read_parquet(LOCAL / 'ag_news/data/test-00000-of-00001.parquet')


def make_ag_split(source, n_per_class=100, calibration_per_cell=20, seed=42):
    if n_per_class % 2 or not 0 < calibration_per_cell < n_per_class // 2:
        raise ValueError('Use even per-class counts and a smaller calibration cell.')
    if source[['text', 'label']].isna().any().any():
        raise ValueError('Missing AG News fields.')
    frame = source.copy()
    frame['example_id'] = frame.index.astype(int)
    # Normalize whitespace/case for duplicate grouping before sampling.
    frame['duplicate_key'] = frame.text.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    frame = frame.drop_duplicates('duplicate_key').copy()
    rng = np.random.default_rng(seed)
    parts = []
    for topic, group in frame.groupby('label', sort=True):
        selected = group.iloc[rng.choice(len(group), n_per_class, replace=False)].copy()
        selected['topic'] = topic
        selected['label'] = np.repeat([1, 0], n_per_class // 2)
        selected['partition'] = 'evaluation'
        for label in [0, 1]:
            indices = selected.index[selected.label == label].to_numpy()
            calibration = rng.choice(indices, calibration_per_cell, replace=False)
            selected.loc[calibration, 'partition'] = 'calibration'
        selected['question'] = selected.text
        selected['answer'] = TOPICS[int(topic)]
        selected['text'] = 'Article: ' + selected.question + '\nTopic: ' + selected.answer
        selected['text_sha256'] = selected.text.map(lambda t: hashlib.sha256(t.encode()).hexdigest())
        parts.append(selected)
    result = pd.concat(parts, ignore_index=True)
    assert result.example_id.is_unique and result.duplicate_key.is_unique
    assert result.groupby(['topic', 'label', 'partition']).size().nunique() == (1 if n_per_class//2 == 2*calibration_per_cell else 2)
    return result


def load_frame(dataset):
    return make_split(load_gsm8k(), Config()) if dataset == 'gsm8k' else make_ag_split(load_ag_news())


def numerical_tokens(text):
    return Counter(re.findall(r'\d+(?:[.,/]\d+)*', text))


def lexical_rewrite(text):
    substitutions = [(r'\bin total\b', 'altogether'), (r'\beach day\b', 'every day'),
                     (r'\beach week\b', 'every week'), (r'\bpurchased\b', 'bought'),
                     (r'\bHow many\b', 'What number of'), (r'\bhow many\b', 'what number of')]
    changed = text
    for pattern, replacement in substitutions:
        changed = re.sub(pattern, replacement, changed)
    return changed


def structural_rewrite(text):
    """Rewrite supported questions as imperative clauses."""
    verb_pattern = '|'.join(VERBS)
    pattern = (r'\b([Hh]ow (?:many|much)(?:\s+[^?]*?)?)\s+(does|do|did)\s+'
               r'([^?,;]+?)\s+(' + verb_pattern + r')\b([^?]*)\?')
    match = re.search(pattern, text)
    if not match:
        return text, 'unsupported_syntax'
    wh, auxiliary, subject, verb, rest = match.groups()
    # Skip ambiguous sentence structures.
    if len(subject.split()) > 7 or re.search(r'\b(if|when|that|which|who)\b', subject):
        return text, 'ambiguous_subject'
    inflected = VERBS[verb][0 if auxiliary == 'does' else 1] if auxiliary != 'do' else verb
    command = 'Determine' if match.start() == 0 or text[match.start()-2:match.start()].endswith('. ') else 'determine'
    replacement = f'{command} {wh.lower()} {subject} {inflected}{rest}.'
    changed = text[:match.start()] + replacement + text[match.end():]
    return changed, 'embedded_question'


def transform_frame(frame, dataset, variant):
    changed = frame.copy()
    audits = []
    for i, row in frame.iterrows():
        if variant == 'semantic' and dataset == 'gsm8k':
            question, rule = structural_rewrite(row.question)
        elif variant == 'lexical':
            question, rule = lexical_rewrite(row.question), 'bounded_synonyms'
        elif variant == 'format':
            question, rule = ' '.join(row.question.split()), 'whitespace_and_headers'
        elif variant == 'original':
            question, rule = row.question, 'identity'
        else:
            raise ValueError((dataset, variant))
        numeric_ok = numerical_tokens(question) == numerical_tokens(row.question)
        accepted = numeric_ok and (question != row.question or variant in ('original', 'format'))
        changed.loc[i, 'question'] = question
        if dataset == 'gsm8k':
            text = 'Question: ' + question + '\nAnswer: ' + row.answer
            if variant == 'format':
                text = 'Problem: ' + question + ' Solution: ' + ' '.join(row.answer.split())
        else:
            text = 'Article: ' + question + '\nTopic: ' + row.answer
            if variant == 'format':
                text = 'News: ' + question + ' Category: ' + row.answer
        changed.loc[i, 'text'] = text
        audits.append({'example_id': row.example_id, 'label': row.label, 'partition': row.partition,
                       'variant': variant, 'rule': rule, 'accepted': accepted, 'numeric_consistency': numeric_ok,
                       'answer_unchanged': row.answer == changed.loc[i, 'answer'],
                       'length_ratio': len(question) / max(1, len(row.question)),
                       'question_sha256': hashlib.sha256(question.encode()).hexdigest()})
    return changed, pd.DataFrame(audits)
