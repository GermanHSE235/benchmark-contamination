"""Token-probability detectors. Higher scores always indicate membership.

Independent batched implementation of published formulas; see SOURCES.md.
Min-K%++ requires the entire vocabulary distribution, not just top-k API output.
"""
import math
import time
import zlib
import numpy as np
import pandas as pd
import torch
from .data_preparation import text_for


def token_statistics(logits, targets):
    """Return observed log p, E_p[log p], and Var_p[log p] in float32."""
    logp = logits.float().log_softmax(dim=-1)
    probabilities = logp.exp()
    observed = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mean = (probabilities * logp).sum(dim=-1)
    variance = (probabilities * logp.square()).sum(dim=-1) - mean.square()
    return observed, mean, variance.clamp_min(1e-8)


def summarize(logp, mean, variance, compressed_bytes, ks):
    standardized = (logp - mean) / np.sqrt(variance)
    result = {'neg_nll': float(np.mean(logp)),
              'perplexity': float(np.exp(-np.mean(logp))),
              'zlib': float(np.mean(logp) / compressed_bytes)}
    for k in ks:
        count = max(1, math.floor(len(logp) * k / 100))
        result[f'mink_{k}'] = float(np.sort(logp)[:count].mean())
        result[f'minkpp_{k}'] = float(np.sort(standardized)[:count].mean())
    return result


@torch.inference_mode()
def score_frame(model, tokenizer, frame, config, device, modes=('full',),
                variant='original', on_batch=None):
    model.eval()
    records = []
    started = time.perf_counter()
    for mode in modes:
        entries = []
        for row in frame.to_dict('records'):
            text = text_for(row, mode, variant)
            original_ids = tokenizer.encode(text, add_special_tokens=False)
            ids = original_ids[:config.max_length]
            if len(ids) < 2:
                raise ValueError('At least two tokens are required for scoring.')
            # Normalize zlib by exactly the retained text, not an unscored suffix.
            retained = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
            entries.append((row, ids, len(original_ids), len(zlib.compress(retained.encode()))))
        entries.sort(key=lambda e: len(e[1]))
        for start in range(0, len(entries), config.batch_size):
            batch = entries[start:start + config.batch_size]
            encoded = tokenizer.pad({'input_ids': [e[1] for e in batch]},
                                    padding=True, return_tensors='pt').to(device)
            logits = model(**encoded, use_cache=False).logits[:, :-1]
            # Chunk positions: keep softmax/moment temporaries under ~100 MB.
            observed, means, variances = [], [], []
            for position in range(0, logits.shape[1], 32):
                stats = token_statistics(logits[:, position:position + 32],
                                         encoded.input_ids[:, position + 1:position + 33])
                for destination, values in zip((observed, means, variances), stats):
                    destination.append(values.cpu().numpy())
            observed, means, variances = [np.concatenate(v, axis=1)
                                          for v in (observed, means, variances)]
            current = []
            for i, (row, ids, original_length, compressed) in enumerate(batch):
                n = len(ids) - 1
                record = {key: row[key] for key in ('example_id', 'label', 'partition')}
                record.update(mode=mode, variant=variant, n_tokens=n,
                              original_tokens=original_length,
                              truncated=original_length > config.max_length,
                              compressed_bytes=compressed)
                record.update(summarize(observed[i, :n], means[i, :n], variances[i, :n],
                                        compressed, config.ks))
                current.append(record)
            records.extend(current)
            if on_batch:
                on_batch(current)
            del logits, encoded
            if start == 0 or (start // config.batch_size + 1) % 25 == 0:
                print(f'Score {variant}/{mode}: {min(start + config.batch_size, len(entries))}'
                      f'/{len(entries)}, {time.perf_counter() - started:.1f}s', flush=True)
    return pd.DataFrame(records)


def add_reference(scores, baseline):
    """A privileged before/after reference: log p_target - log p_original."""
    keys = ['example_id', 'mode', 'variant']
    baseline = baseline[keys + ['neg_nll']].rename(columns={'neg_nll': 'reference_neg_nll'})
    result = scores.merge(baseline, on=keys, validate='one_to_one')
    assert len(result) == len(scores)
    result['reference'] = result.neg_nll - result.reference_neg_nll
    return result
