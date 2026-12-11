"""Additional contamination detection methods."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import re
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict


def conditional_encoding(tokenizer, question, answer, max_length=512, dataset='gsm8k', variant='original'):
    prefix = ('Question: ' + question + '\nAnswer:') if dataset == 'gsm8k' else ('Article: ' + question + '\nTopic:')
    if variant == 'format':
        prefix = ('Problem: ' + question + ' Solution:') if dataset == 'gsm8k' else ('News: ' + question + ' Category:')
    context = tokenizer.encode(prefix, add_special_tokens=False)
    continuation = tokenizer.encode(' ' + answer, add_special_tokens=False)
    # No BPE token is allowed to straddle the question/answer boundary.
    if context + continuation != tokenizer.encode(prefix + ' ' + answer, add_special_tokens=False):
        raise ValueError('Tokenizer merges across the explicit answer boundary.')
    ids = (context + continuation)[:max_length]
    mask = np.arange(len(ids)) >= len(context)
    if not mask.any():
        raise ValueError('Truncation removed every answer token.')
    return ids, mask.tolist(), len(context) + len(continuation) > max_length


@torch.inference_mode()
def conditional_scores(model, tokenizer, frame, device, dataset='gsm8k', batch_size=4, max_length=512, variant='original'):
    model.eval()
    entries = [(r, *conditional_encoding(tokenizer, r.question, r.answer, max_length, dataset, variant))
               for r in frame.itertuples()]
    entries.sort(key=lambda x: len(x[1]))
    records = []
    for start in range(0, len(entries), batch_size):
        group = entries[start:start + batch_size]
        batch = tokenizer.pad({'input_ids': [r[1] for r in group]}, padding=True, return_tensors='pt').to(device)
        logits = model(**batch, use_cache=False).logits[:, :-1].float()
        targets = batch.input_ids[:, 1:]
        observed = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)
        for i, (row, ids, answer_mask, truncated) in enumerate(group):
            mask = torch.tensor(answer_mask[1:], device=device, dtype=torch.bool)
            values = observed[i, :len(ids)-1][mask]
            records.append({'example_id': row.example_id, 'label': row.label, 'partition': row.partition,
                            'conditional_mean': float(values.mean()), 'conditional_sum': float(values.sum()),
                            'answer_tokens': len(values), 'conditional_truncated': truncated})
    return pd.DataFrame(records)


def words(text):
    return re.findall(r"\w+(?:'\w+)?", text.lower())


def ngrams(text, n):
    tokens = words(text)
    return set(zip(*(tokens[i:] for i in range(n))))


def lexical_scores(queries, corpus):
    """Calculate n-gram overlap and unigram Jaccard similarity."""
    references = {n: [ngrams(t, n) for t in corpus] for n in range(1, 6)}
    rows = []
    for text in queries:
        row = {}
        for n in range(1, 6):
            query = ngrams(text, n)
            row[f'overlap_{n}'] = max((len(query & r) / max(1, len(query)) for r in references[n]), default=0.)
            if n == 1:
                row['jaccard'] = max((len(query & r) / max(1, len(query | r)) for r in references[n]), default=0.)
        rows.append(row)
    return pd.DataFrame(rows)


@torch.inference_mode()
def embed_texts(texts, model, tokenizer, device, batch_size=32):
    """Model-card mean pooling, unit normalization; MiniLM's 256-token cap."""
    model.eval()
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(list(texts[start:start + batch_size]), padding=True, truncation=True,
                          max_length=256, return_tensors='pt').to(device)
        hidden = model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        vectors.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
    return np.concatenate(vectors)


def fit_ensemble(calibration, features, seed=42):
    """Fit the ensemble using calibration data only."""
    if set(calibration.partition) != {'calibration'}:
        raise ValueError('Ensemble fitting accepts calibration rows only.')
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    folds = StratifiedKFold(4, shuffle=True, random_state=seed)
    search = GridSearchCV(pipeline, {'logisticregression__C': [.01, .1, 1., 10.]},
                          cv=folds, scoring='roc_auc', n_jobs=1, refit=True)
    search.fit(calibration[features], calibration.label)
    # Select thresholds using out-of-fold predictions.
    # C was selected on calibration; OOF is not a nested-CV performance estimate.
    oof = cross_val_predict(search.best_estimator_, calibration[features], calibration.label,
                            cv=folds, method='predict_proba')[:, 1]
    return search.best_estimator_, oof, float(search.best_params_['logisticregression__C'])


def edit_similarity(a, b):
    """One minus token-level Levenshtein distance / maximum sequence length."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (x != y)))
        previous = current
    return 1. - previous[-1] / max(1, len(a), len(b))


def completion_metrics(expected, generated):
    common = sum((Counter(expected) & Counter(generated)).values())
    return {'suffix_exact': float(expected == generated),
            'suffix_overlap': 2 * common / max(1, len(expected) + len(generated)),
            'suffix_edit': edit_similarity(expected, generated)}


def numeric_answer(text, gold=False):
    """Use #### if present; otherwise the final numeric token in generated text."""
    if '####' in text:
        text = text.rsplit('####', 1)[1]
    elif gold:
        raise ValueError('GSM8K gold answer is missing its final-answer delimiter.')
    matches = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', text)
    if not matches:
        return None
    try:
        return str(Decimal(matches[-1].replace(',', '')).normalize())
    except InvalidOperation:
        return None


@torch.inference_mode()
def generate_tokens(model, tokenizer, prompts, device, max_new_tokens=64, batch_size=8):
    """Greedy batched generation with left padding and no sampling."""
    old_padding = tokenizer.padding_side
    tokenizer.padding_side = 'left'
    outputs = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = tokenizer.pad({'input_ids': prompts[start:start + batch_size]},
                                  padding=True, return_tensors='pt').to(device)
            generated = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                       pad_token_id=tokenizer.pad_token_id,
                                       eos_token_id=tokenizer.eos_token_id, use_cache=True)
            for row in generated[:, batch.input_ids.shape[1]:].cpu().tolist():
                if tokenizer.eos_token_id in row:
                    row = row[:row.index(tokenizer.eos_token_id)]
                outputs.append(row)
    finally:
        tokenizer.padding_side = old_padding
    return outputs
