"""Extended GSM8K and AG News experiments."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from .config import Config, ROOT, LOCAL, choose_device, seed_everything, write_json
from .data_preparation import save_manifest
from .extension_data import load_frame, load_ag_news, transform_frame, TOPICS
from .extension_methods import (conditional_scores, lexical_scores, embed_texts, generate_tokens,
                                completion_metrics, numeric_answer)
from .detectors import score_frame, add_reference
from .run_experiment import load_model
from .train import train_epoch

OUTPUT = ROOT / 'results/extension'


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def fingerprint(frame):
    return hashlib.sha256(frame[['example_id', 'label', 'partition', 'text']].to_csv(index=False).encode()).hexdigest()


def cached_scores(path, calculate, frame, signature):
    """Check whether cached results are complete and valid."""
    path = Path(path)
    metadata_path = path.with_suffix('.meta.json')
    metadata = {'frame_sha256': fingerprint(frame), 'signature': signature, 'n': len(frame)}
    if path.exists():
        if not metadata_path.exists() or json.loads(metadata_path.read_text()) != metadata:
            raise ValueError(f'Cache provenance mismatch: {path}')
        result = pd.read_csv(path)
    else:
        result = calculate()
        write_json(metadata_path, metadata)
        atomic_csv(result, path)
    if len(result) != len(frame) or set(result.example_id) != set(frame.example_id):
        raise ValueError(f'Incomplete result: {path}')
    return result


def free_model(model, device):
    del model
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()


def train_ag_news(device, smoke=False):
    folder = OUTPUT / ('ag_smoke' if smoke else 'ag_news')
    local = LOCAL / ('ag_smoke' if smoke else 'ag_news')
    folder.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    frame = load_frame('ag_news')
    config = Config(n_samples=400, calibration_per_class=80)
    if smoke:
        frame = frame.groupby(['topic', 'label', 'partition'], group_keys=False).head(1).copy()
        config.epochs, config.checkpoints = 1, (0, 1)
    config_path = folder / 'config.json'
    current = json.loads(json.dumps(asdict(config)))
    current.update(dataset='fancyzhx/ag_news', frame_sha256=fingerprint(frame),
                   assets=json.loads((OUTPUT / 'assets.json').read_text())['ag_news'])
    if config_path.exists():
        assert json.loads(config_path.read_text()) == current, 'Training configuration changed.'
    write_json(config_path, current)
    save_manifest(frame, folder / 'split_manifest.csv')
    atomic_csv(frame[['example_id', 'topic', 'label', 'partition']], folder / 'class_assignments.csv')
    members = frame[frame.label == 1]
    write_json(folder / 'training_ids.json', members.example_id.tolist())
    if (folder / 'completion.json').exists() and (local / 'final_model/model.safetensors').exists():
        print('Reusing completed AG News model.', flush=True)
        return
    seed_everything(42)
    model, tokenizer = load_model(device)
    def measure(epoch, baseline=None):
        path = folder / f'scores_epoch_{epoch}.csv'
        def calculate():
            scores = score_frame(model, tokenizer, frame, config, device)
            scores['epoch'] = epoch
            return add_reference(scores, scores if epoch == 0 else baseline)
        return cached_scores(path, calculate, frame, {'epoch': epoch, 'config': current, 'method': 'full-v1'})
    baseline = measure(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    resume = local / 'resume.pt'
    history, start = [], 1
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, start = state['history'], state['epoch'] + 1
        del state
        if start - 1 in config.checkpoints:
            measure(start - 1, baseline)
    for epoch in range(start, config.epochs + 1):
        seed_everything(config.seed + epoch)
        history.append(train_epoch(model, tokenizer, members, config, device, optimizer, epoch))
        write_json(folder / 'training_history.json', history)
        state = {'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                 'optimizer': optimizer.state_dict(), 'history': history, 'epoch': epoch}
        torch.save(state, local / 'resume.tmp')
        (local / 'resume.tmp').replace(resume)
        del state
        if epoch in config.checkpoints:
            measure(epoch, baseline)
    model.save_pretrained(local / 'final_model')
    tokenizer.save_pretrained(local / 'final_model')
    write_json(folder / 'completion.json', {'completed': True, 'epochs': config.epochs,
                                          'training_seconds': sum(r['seconds'] for r in history),
                                          'device': str(device)})
    del optimizer, model
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()


def prepare_corpus(dataset, device):
    frame = load_frame(dataset)
    folder = OUTPUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    variants = ['original', 'format', 'lexical', 'semantic'] if dataset == 'gsm8k' else ['original', 'format']
    tokenizer = AutoTokenizer.from_pretrained(LOCAL / 'base_model')
    eda = frame[['example_id', 'label', 'partition']].copy()
    eda['characters'] = frame.question.str.len()
    eda['words'] = frame.question.str.split().str.len()
    eda['full_tokens'] = [len(t) for t in tokenizer(frame.text.tolist(), add_special_tokens=False).input_ids]
    eda['question_tokens'] = [len(t) for t in tokenizer(frame.question.tolist(), add_special_tokens=False).input_ids]
    eda['answer_tokens'] = [len(t) for t in tokenizer(frame.answer.tolist(), add_special_tokens=False).input_ids]
    if dataset == 'ag_news':
        eda['topic'] = frame.topic
    atomic_csv(eda, folder / 'eda.csv')
    source = load_ag_news() if dataset == 'ag_news' else None
    write_json(folder / 'data_checks.json', {'selected_missing': int(frame.isna().sum().sum()),
               'selected_duplicate_questions': int(frame.question.duplicated().sum()),
               'source_size': len(source) if source is not None else 1319,
               'source_missing': int(source.isna().sum().sum()) if source is not None else 0,
               'source_duplicates': int(source.text.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip().duplicated().sum()) if source is not None else 0,
               'selected': len(frame), 'members': int(frame.label.sum()), 'seed': 42})
    embedding_tokenizer = AutoTokenizer.from_pretrained(LOCAL / 'embedding_model')
    embedding = AutoModel.from_pretrained(LOCAL / 'embedding_model').to(device)
    originals = embed_texts(frame.question.tolist(), embedding, embedding_tokenizer, device)
    member_vectors = originals[frame.label.to_numpy() == 1]
    member_ids = frame.loc[frame.label == 1, 'example_id'].to_numpy()
    for variant in variants:
        changed, audit = transform_frame(frame, dataset, variant)
        vectors = originals if variant == 'original' else embed_texts(changed.question.tolist(), embedding, embedding_tokenizer, device)
        audit['semantic_cosine'] = np.sum(originals * vectors, axis=1)
        audit['embedding_tokens'] = [len(ids) for ids in embedding_tokenizer(changed.question.tolist(), add_special_tokens=True).input_ids]
        audit['embedding_truncated'] = audit.embedding_tokens > 256
        # Filter rewrites using semantic similarity.
        if variant in ('semantic', 'lexical'):
            audit['accepted'] &= (audit.semantic_cosine >= .90) & audit.length_ratio.between(.75, 1.35)
        atomic_csv(audit, folder / f'transform_{variant}.csv')
        similarity = vectors @ member_vectors.T
        nearest = similarity.argmax(axis=1)
        lexical = lexical_scores(changed.question.tolist(), frame.loc[frame.label == 1, 'question'].tolist())
        scores = frame[['example_id', 'label', 'partition']].reset_index(drop=True).copy()
        scores = pd.concat([scores, lexical], axis=1)
        scores['semantic'] = similarity.max(axis=1)
        scores['nearest_member_id'] = member_ids[nearest]
        scores['paired_cosine'] = audit.semantic_cosine.to_numpy()
        scores['accepted'] = audit.accepted.to_numpy()
        scores['variant'] = variant
        atomic_csv(scores, folder / f'corpus_{variant}.csv')
    del embedding
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    print(dataset, 'corpus and transformation checks complete', flush=True)


def select_output_cohort(frame, count=40):
    groups = [group.sort_values('example_id').sample(n=min(count, len(group)), random_state=2026)
              for _, group in frame.groupby(['partition', 'label'])]
    return pd.concat(groups, ignore_index=True)


def output_scores(model, tokenizer, frame, device, dataset):
    prompts, suffixes = [], []
    for text in frame.text:
        ids = tokenizer.encode(text, add_special_tokens=False)[:512]
        cut = max(1, len(ids) // 2)
        prompts.append(ids[:cut])
        suffixes.append(ids[cut:cut+20])
    generations = generate_tokens(model, tokenizer, prompts, device, max_new_tokens=20)
    records = []
    for row, expected, generated in zip(frame.itertuples(), suffixes, generations):
        record = {'example_id': row.example_id, 'label': row.label, 'partition': row.partition,
                  'expected_tokens': len(expected), 'generated_tokens': len(generated)}
        record.update(completion_metrics(expected, generated[:len(expected)]))
        records.append(record)
    return pd.DataFrame(records)


def downstream_scores(model, tokenizer, frame, device, dataset, variant='original'):
    if dataset == 'ag_news':
        candidates = []
        for topic in TOPICS:
            candidate = frame.copy()
            candidate['answer'] = topic
            likelihood = conditional_scores(model, tokenizer, candidate, device, dataset, variant=variant)
            candidates.append(likelihood.set_index('example_id').loc[frame.example_id, 'conditional_sum'].to_numpy())
        predictions = np.stack(candidates, axis=1).argmax(1)
        result = frame[['example_id', 'label', 'partition', 'topic']].copy()
        result['prediction'] = predictions
        result['correct'] = predictions == result.topic.to_numpy()
        for i, topic in enumerate(TOPICS):
            result['logp_' + topic.lower()] = candidates[i]
        return result
    prompts = [tokenizer.encode('Question: ' + q + '\nAnswer:', add_special_tokens=False) for q in frame.question]
    generations = generate_tokens(model, tokenizer, prompts, device, max_new_tokens=128)
    results = []
    for row, ids in zip(frame.itertuples(), generations):
        text = tokenizer.decode(ids, skip_special_tokens=True)
        gold, predicted = numeric_answer(row.answer, gold=True), numeric_answer(text)
        results.append({'example_id': row.example_id, 'label': row.label, 'partition': row.partition,
                        'gold_number': gold, 'prediction_number': predicted, 'correct': gold == predicted,
                        'generated_tokens': len(ids), 'reached_token_cap': len(ids) == 128,
                        'has_answer_delimiter': '####' in text})
    return pd.DataFrame(results)


def measure_models(dataset, device, smoke=False):
    frame = load_frame(dataset)
    folder = OUTPUT / dataset
    variants = ['original', 'format', 'lexical', 'semantic'] if dataset == 'gsm8k' else ['original', 'format']
    for epoch in [0, 5]:
        if epoch == 0:
            model, tokenizer = load_model(device)
            model_path = LOCAL / 'base_model'
        else:
            model_path = LOCAL / ('main' if dataset == 'gsm8k' else 'ag_news') / 'final_model'
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation='sdpa').to(device)
        model.eval()
        weight_hash = hashlib.sha256((model_path / 'model.safetensors').read_bytes()).hexdigest()
        signature = {'model_sha256': weight_hash, 'epoch': epoch, 'max_length': 512,
                     'dataset': dataset, 'implementation': 'extension-v1'}
        for variant in variants:
            changed, _ = transform_frame(frame, dataset, variant)
            audit = pd.read_csv(folder / f'transform_{variant}.csv')
            if variant in ('semantic', 'lexical'):
                changed = changed[changed.example_id.isin(audit.loc[audit.accepted, 'example_id'])]
            if smoke:
                changed = changed.groupby(['label', 'partition'], group_keys=False).head(1)
            suffix = '_smoke' if smoke else ''
            # Reuse the original GSM8K scores.
            if dataset != 'gsm8k' or variant not in ('original', 'format'):
                path = folder / f'full_{variant}_epoch_{epoch}{suffix}.csv'
                cached_scores(path, lambda: score_frame(model, tokenizer, changed, Config(), device), changed,
                              dict(signature, method='full', variant=variant))
            if variant != 'format':
                path = folder / f'conditional_{variant}_epoch_{epoch}{suffix}.csv'
                cached_scores(path, lambda: conditional_scores(model, tokenizer, changed, device, dataset), changed,
                              dict(signature, method='conditional', variant=variant))
        cohort = select_output_cohort(frame, 1 if smoke else 40)
        cached_scores(folder / f'output_epoch_{epoch}{suffix}.csv',
                      lambda: output_scores(model, tokenizer, cohort, device, dataset), cohort,
                      dict(signature, method='prefix', max_new_tokens=20, cohort_seed=2026))
        if dataset == 'gsm8k':
            audit = pd.read_csv(folder / 'transform_semantic.csv')
            eligible = frame[frame.example_id.isin(audit.loc[audit.accepted, 'example_id']) & (frame.partition == 'evaluation')]
            # Evaluate the same examples across conditions.
            task_frame = eligible if not smoke else eligible.groupby('label').head(1)
        else:
            task_frame = frame[frame.partition == 'evaluation']
            if smoke:
                task_frame = task_frame.groupby(['label', 'topic']).head(1)
        task_variants = ['original', 'semantic'] if dataset == 'gsm8k' and epoch == 5 else ['original']
        if dataset == 'ag_news' and epoch == 5:
            task_variants.append('format')
        for variant in task_variants:
            changed, _ = transform_frame(task_frame, dataset, variant)
            cached_scores(folder / f'downstream_{variant}_epoch_{epoch}{suffix}.csv',
                          lambda: downstream_scores(model, tokenizer, changed, device, dataset, variant), changed,
                          dict(signature, method='task', variant=variant, max_new_tokens=128,
                               label_scoring='sum_logp', decoding='greedy'))
        del model
        gc.collect()
        if device.type == 'mps':
            torch.mps.empty_cache()
        print(dataset, 'epoch', epoch, 'extension measurements complete', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['train', 'corpus', 'measure', 'all'], default='all')
    parser.add_argument('--dataset', choices=['gsm8k', 'ag_news', 'both'], default='both')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    seed_everything(42)
    device = choose_device(args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / 'environment.json', {'python': platform.python_version(), 'platform': platform.platform(),
               'device': str(device), 'packages': {p: importlib.metadata.version(p) for p in
               ['torch', 'transformers', 'datasets', 'numpy', 'pandas', 'scikit-learn', 'nbformat', 'nbclient']}})
    started = time.perf_counter()
    if args.stage in ('all', 'train'):
        train_ag_news(device, args.smoke)
    datasets = ['gsm8k', 'ag_news'] if args.dataset == 'both' else [args.dataset]
    for dataset in datasets:
        if args.stage in ('all', 'corpus'):
            prepare_corpus(dataset, device)
        if args.stage in ('all', 'measure'):
            measure_models(dataset, device, args.smoke)
    print(f'Completed {args.stage} in {time.perf_counter()-started:.1f} seconds on {device}', flush=True)


if __name__ == '__main__':
    main()
