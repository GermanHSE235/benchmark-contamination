"""Independent training seeds with fixed data assignment and experimental settings."""
import argparse
import gc
import json
from dataclasses import asdict
import pandas as pd
import torch
from .config import Config, ROOT, LOCAL, seed_everything, choose_device, write_json
from .extension_data import load_frame
from .extension_experiment import OUTPUT, atomic_csv, cached_scores, fingerprint
from .run_experiment import load_model
from .detectors import score_frame, add_reference
from .train import train_epoch
from .evaluate import evaluate_file


def repeat(dataset, seed, device):
    frame = load_frame(dataset)
    config = Config(seed=seed, n_samples=len(frame), calibration_per_class=100 if dataset == 'gsm8k' else 80)
    folder = OUTPUT / f'{dataset}_seed_{seed}'
    local = LOCAL / f'{dataset}_seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    provenance = asdict(config)
    provenance.update(dataset=dataset, assignment_seed=42, training_seed=seed, frame_sha256=fingerprint(frame))
    provenance = json.loads(json.dumps(provenance))
    config_path = folder / 'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == provenance
    write_json(config_path, provenance)
    write_json(folder / 'training_ids.json', frame.loc[frame.label == 1, 'example_id'].tolist())
    if (folder / 'completion.json').exists():
        print('Reusing', dataset, seed, flush=True)
        return
    baseline_path = ROOT / 'results/main/scores_epoch_0.csv' if dataset == 'gsm8k' else OUTPUT / 'ag_news/scores_epoch_0.csv'
    baseline = pd.read_csv(baseline_path)
    baseline = baseline[(baseline['mode'] == 'full') & (baseline.variant == 'original')]
    seed_everything(seed)
    model, tokenizer = load_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history, start = [], 1
    resume = local / 'resume.pt'
    def measure(epoch):
        path = folder / f'scores_epoch_{epoch}.csv'
        def calculate():
            scores = score_frame(model, tokenizer, frame, config, device)
            scores = add_reference(scores, baseline)
            scores['epoch'] = epoch
            return scores
        cached_scores(path, calculate, frame, {'configuration': provenance, 'epoch': epoch, 'method': 'full-v1'})
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, start = state['history'], state['epoch'] + 1
        del state
        if start - 1 in config.checkpoints:
            measure(start - 1)
    for epoch in range(start, config.epochs + 1):
        seed_everything(seed + epoch)
        history.append(train_epoch(model, tokenizer, frame[frame.label == 1], config, device, optimizer, epoch))
        write_json(folder / 'training_history.json', history)
        state = {'model': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                 'optimizer': optimizer.state_dict(), 'history': history, 'epoch': epoch}
        torch.save(state, local / 'resume.tmp')
        (local / 'resume.tmp').replace(resume)
        del state
        if epoch in config.checkpoints:
            measure(epoch)
    model.save_pretrained(local / 'final_model')
    tokenizer.save_pretrained(local / 'final_model')
    write_json(folder / 'completion.json', {'completed': True, 'epochs': 5, 'training_seed': seed,
                                          'assignment_seed': 42, 'training_seconds': sum(row['seconds'] for row in history),
                                          'device': str(device), 'epoch_0_source': str(baseline_path.relative_to(ROOT))})
    del model, optimizer
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()


def analyze():
    tables = []
    for dataset in ['gsm8k', 'ag_news']:
        for seed in [42, 123, 2026]:
            folder = (ROOT / 'results/main' if dataset == 'gsm8k' else OUTPUT / 'ag_news') if seed == 42 else OUTPUT / f'{dataset}_seed_{seed}'
            for epoch in [1, 3, 5]:
                metrics, _ = evaluate_file(folder / f'scores_epoch_{epoch}.csv', bootstrap_count=0)
                metrics = metrics[(metrics['mode'] == 'full') & (metrics.variant == 'original')].copy()
                metrics['dataset'], metrics['training_seed'] = dataset, seed
                tables.append(metrics)
    results = pd.concat(tables, ignore_index=True)
    atomic_csv(results, OUTPUT / 'seed_metrics.csv')
    summary = results.groupby(['dataset', 'epoch', 'method']).agg(
        n_training_runs=('training_seed', 'nunique'), auc_mean=('roc_auc', 'mean'), auc_std=('roc_auc', 'std'),
        f1_mean=('f1', 'mean'), f1_std=('f1', 'std'), tpr5_mean=('tpr_at_5pct_fpr', 'mean'), tpr5_std=('tpr_at_5pct_fpr', 'std')).reset_index()
    atomic_csv(summary, OUTPUT / 'seed_summary.csv')
    print(summary.query('epoch == 5').to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='auto')
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()
    if not args.analyze_only:
        device = choose_device(args.device)
        for dataset in ['gsm8k', 'ag_news']:
            for seed in [123, 2026]:
                repeat(dataset, seed, device)
    analyze()


if __name__ == '__main__':
    main()
