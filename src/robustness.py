"""A limited, meaning-preserving formatting test, not a paraphrase experiment."""
import argparse
from pathlib import Path
from .config import Config, ROOT, LOCAL, seed_everything, choose_device
import pandas as pd
from transformers import AutoModelForCausalLM
from .data_preparation import load_gsm8k, make_split
from .run_experiment import load_model
from .detectors import score_frame, add_reference


def run(output='results/main', device_name='auto'):
    config = Config()
    seed_everything(config.seed)
    device = choose_device(device_name)
    output = ROOT / output
    frame = make_split(load_gsm8k(), config)
    baseline_path = output / 'format_baseline.csv'
    model, tokenizer = load_model(device)
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
    else:
        baseline = score_frame(model, tokenizer, frame, config, device, variant='format')
        baseline.to_csv(baseline_path, index=False)
    del model
    model = AutoModelForCausalLM.from_pretrained(LOCAL / 'main/final_model', attn_implementation='sdpa').to(device)
    changed = score_frame(model, tokenizer, frame, config, device, variant='format')
    changed = add_reference(changed, baseline)
    changed['epoch'] = config.epochs
    path = output / f'scores_epoch_{config.epochs}.csv'
    original = pd.read_csv(path)
    original = original[original.variant == 'original']
    pd.concat([original, changed], ignore_index=True).to_csv(path, index=False)
    print('Formatting experiment complete. Re-run evaluation; calibration remains original-only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='results/main')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    run(args.output, args.device)
