"""Audit scientific artifacts and optionally compare saved MPS scores with CPU."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, Config, write_json, seed_everything
import numpy as np
import pandas as pd
from src.data_preparation import load_gsm8k, make_split
from src.evaluate import evaluate_file

parser = argparse.ArgumentParser()
parser.add_argument('--cpu-check', action='store_true')
args = parser.parse_args()
folder = ROOT / 'results/main'
split = make_split(load_gsm8k(), Config())
manifest = pd.read_csv(folder / 'split_manifest.csv')
pd.testing.assert_frame_equal(split[manifest.columns], manifest)
members = json.loads((folder / 'training_ids.json').read_text())
assert set(members) == set(split.loc[split.label == 1, 'example_id'])
baseline = pd.read_csv(folder / 'scores_epoch_0.csv')
metrics = pd.read_csv(folder / 'metrics.csv')
for epoch in [0, 1, 3, 5]:
    path = folder / f'scores_epoch_{epoch}.csv'
    frame = pd.read_csv(path)
    for (mode, variant), group in frame.groupby(['mode', 'variant']):
        assert len(group) == 600
        assert set(group.example_id) == set(manifest.example_id)
        assert group.groupby(['partition', 'label']).size().tolist() == [100, 100, 200, 200]
        np.testing.assert_allclose(np.log(group.perplexity), -group.neg_nll, rtol=2e-6)
        np.testing.assert_allclose(group.reference, group.neg_nll - group.reference_neg_nll, atol=1e-12)
        assert np.isfinite(group[['neg_nll','reference','zlib','mink_10','minkpp_50']]).all().all()
    recalculated, _ = evaluate_file(path, 0)
    cached = metrics[metrics.epoch == epoch]
    keys = ['epoch','mode','variant','method']
    joined = recalculated.merge(cached, on=keys, suffixes=('_new','_saved'), validate='one_to_one')
    for metric in ['roc_auc','average_precision','precision','recall','f1','tpr_at_5pct_fpr']:
        np.testing.assert_allclose(joined[metric + '_new'], joined[metric + '_saved'], atol=1e-12)
report = {'split_and_train_ids': 'passed', 'score_identities': 'passed',
          'metrics_recomputed_from_scores': 'passed', 'counts': 'passed'}
if args.cpu_check:
    import torch
    from src.run_experiment import load_model
    from src.detectors import score_frame
    seed_everything(42)
    device = torch.device('cpu')
    model, tokenizer = load_model(device)
    sample = split.sort_values('example_id').iloc[[0, 150, 300, 450]]
    cpu = score_frame(model, tokenizer, sample, Config(), device)
    mps = baseline[(baseline['mode'] == 'full') & (baseline.variant == 'original')]
    joined = cpu.merge(mps, on='example_id', suffixes=('_cpu','_mps'))
    errors = {}
    for score in ['neg_nll','mink_10','minkpp_50','zlib']:
        errors[score] = float((joined[score + '_cpu'] - joined[score + '_mps']).abs().max())
        np.testing.assert_allclose(joined[score + '_cpu'], joined[score + '_mps'], atol=2e-4, rtol=2e-4)
    report['cpu_mps_baseline_max_absolute_difference'] = errors
write_json(folder / 'validation.json', report)
print(json.dumps(report, indent=2))
