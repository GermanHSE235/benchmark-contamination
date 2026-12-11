"""Run, checkpoint and resume the experiment. No dataset text is exported."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import time
from datetime import datetime
from dataclasses import asdict
from pathlib import Path
from .config import Config, ROOT, LOCAL, choose_device, seed_everything, write_json
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .data_preparation import load_gsm8k, make_split, save_manifest
from .detectors import score_frame, add_reference
from .train import train_epoch
from .evaluate import evaluate_file


def load_model(device):
    source = LOCAL / 'base_model'
    kwargs = {} if source.exists() else {'revision': Config().model_revision}
    source = str(source) if source.exists() else Config().model
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    model = AutoModelForCausalLM.from_pretrained(source, attn_implementation='sdpa', **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    return model, tokenizer


def score_checkpoint(model, tokenizer, frame, config, device, epoch, output, baseline=None):
    path = output / f'scores_epoch_{epoch}.csv'
    modes = ('full', 'question', 'answer') if epoch in (0, config.epochs) else ('full',)
    expected = len(frame) * len(modes)
    if path.exists():
        cached = pd.read_csv(path)
        cached = cached[cached.variant == 'original']
        if len(cached) == expected and set(cached['mode']) == set(modes):
            return cached
        raise ValueError(f'Unexpected cached scores: {path}')
    partial_path = output / f'scores_epoch_{epoch}.partial.jsonl'
    previous = []
    if partial_path.exists():
        previous = [json.loads(line) for line in partial_path.read_text().splitlines()]
    scores = list(previous)
    for mode in modes:
        done = {r['example_id'] for r in previous if r['mode'] == mode}
        remaining = frame[~frame.example_id.isin(done)]
        if remaining.empty:
            continue
        def append_batch(rows):
            with partial_path.open('a') as handle:
                for row in rows:
                    handle.write(json.dumps(row) + '\n')
                handle.flush()
            scores.extend(rows)
        score_frame(model, tokenizer, remaining, config, device, modes=(mode,), on_batch=append_batch)
    scores = pd.DataFrame(scores)
    scores['epoch'] = epoch
    scores = add_reference(scores, scores if epoch == 0 else baseline)
    assert len(scores) == expected
    scores.to_csv(path, index=False)
    selected, _ = evaluate_file(path, bootstrap_count=0)
    selected.to_csv(output / f'metrics_epoch_{epoch}.csv', index=False)
    print(selected[['epoch', 'mode', 'method', 'roc_auc', 'average_precision']].to_string(index=False), flush=True)
    return scores


def run(args):
    config = Config()
    if args.smoke:
        config.n_samples = 20
        config.calibration_per_class = 4
        config.max_length = 128
        config.epochs = 1
        config.checkpoints = (0, 1)
        config.batch_size = 2
    if args.batch_size:
        config.batch_size = args.batch_size
    seed_everything(config.seed)
    device = choose_device(args.device)
    output = ROOT / args.output
    checkpoint_dir = LOCAL / ('smoke' if args.smoke else 'main')
    if args.fresh:
        backup = LOCAL / 'backups' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        backup.mkdir(parents=True)
        if output.exists():
            shutil.move(str(output), backup / 'results')
        if checkpoint_dir.exists():
            shutil.move(str(checkpoint_dir), backup / 'checkpoints')
        print(f'Previous artifacts moved to {backup}', flush=True)
    if (output / 'completion.json').exists() and not (checkpoint_dir / 'resume.pt').exists():
        print('Measured results are present but local weights are absent. Use --fresh to retrain; '
              'or run src.evaluate to analyze the saved measurements.', flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    configuration = asdict(config)
    config_path = output / 'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == json.loads(json.dumps(configuration)), 'Config changed; use a new output directory.'
    write_json(config_path, configuration)
    environment = {'python': platform.python_version(), 'platform': platform.platform(),
                   'device': str(device), 'mps_available': torch.backends.mps.is_available(),
                   'packages': {p: importlib.metadata.version(p) for p in
                                ['torch', 'transformers', 'datasets', 'numpy', 'pandas',
                                 'scikit-learn', 'matplotlib', 'huggingface-hub']}}
    write_json(output / 'environment.json', environment)
    print(environment, flush=True)
    frame = make_split(load_gsm8k(), config)
    manifest_path = output / 'split_manifest.csv'
    if manifest_path.exists():
        old = pd.read_csv(manifest_path)
        assert old.equals(frame[old.columns]), 'Split mismatch on resume.'
    save_manifest(frame, manifest_path)
    members = frame[frame.label == 1]
    write_json(output / 'training_ids.json', members.example_id.tolist())
    model, tokenizer = load_model(device)
    started = time.perf_counter()
    baseline = score_checkpoint(model, tokenizer, frame, config, device, 0, output)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    resume_path = checkpoint_dir / 'resume.pt'
    start_epoch = 1
    history = []
    if resume_path.exists():
        saved = torch.load(resume_path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        start_epoch = saved['epoch'] + 1
        del saved
        # If interrupted while scoring, resume the saved epoch before training more.
        if start_epoch - 1 in config.checkpoints:
            score_checkpoint(model, tokenizer, frame, config, device, start_epoch - 1, output, baseline)
    for epoch in range(start_epoch, config.epochs + 1):
        # Reset dropout RNG per epoch: exact epoch-boundary resume on a fixed backend.
        seed_everything(config.seed + epoch)
        history.append(train_epoch(model, tokenizer, members, config, device, optimizer, epoch))
        write_json(output / 'training_history.json', history)
        state = {'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'history': history}
        temporary = resume_path.with_suffix('.tmp')
        torch.save(state, temporary)
        temporary.replace(resume_path)
        del state
        if epoch in config.checkpoints:
            score_checkpoint(model, tokenizer, frame, config, device, epoch, output, baseline)
    model.save_pretrained(checkpoint_dir / 'final_model')
    tokenizer.save_pretrained(checkpoint_dir / 'final_model')
    write_json(output / 'completion.json', {'completed': True, 'epochs': config.epochs,
                                          'invocation_seconds': time.perf_counter() - started,
                                          'training_seconds': sum(row['seconds'] for row in history)})
    print('Experiment complete. Run src.evaluate and src.visualization for the final analysis.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--fresh', action='store_true', help='Back up existing results/checkpoints and retrain from scratch.')
    parser.add_argument('--output', default='results/main')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int)
    run(parser.parse_args())
