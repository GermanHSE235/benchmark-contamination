"""Validate the extended experiments."""
import hashlib
import argparse
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from src.config import ROOT, write_json
from src.extension_data import load_frame, transform_frame
from src.extension_experiment import OUTPUT, fingerprint, select_output_cohort
from src.extension_analysis import metric_values, precision_at_prevalence

parser = argparse.ArgumentParser()
parser.add_argument('--allow-new-baseline', action='store_true')
args = parser.parse_args()
checks = {}
for dataset in ['gsm8k', 'ag_news']:
    frame = load_frame(dataset)
    folder = ROOT / 'results/main' if dataset == 'gsm8k' else OUTPUT / dataset
    manifest = pd.read_csv(folder / 'split_manifest.csv')
    pd.testing.assert_frame_equal(frame[manifest.columns].reset_index(drop=True), manifest)
    assert set(json.loads((folder / 'training_ids.json').read_text())) == set(frame.loc[frame.label == 1, 'example_id'])
    variants = ['original', 'format', 'lexical', 'semantic'] if dataset == 'gsm8k' else ['original', 'format']
    for variant in variants:
        changed, recomputed = transform_frame(frame, dataset, variant)
        audit = pd.read_csv(OUTPUT / dataset / f'transform_{variant}.csv')
        assert audit.example_id.tolist() == frame.example_id.tolist()
        assert audit.question_sha256.tolist() == recomputed.question_sha256.tolist()
        assert audit.numeric_consistency.all() and audit.answer_unchanged.all()
        if variant in ('lexical', 'semantic'):
            expected = recomputed.accepted & (audit.semantic_cosine >= .90) & audit.length_ratio.between(.75, 1.35)
            assert np.array_equal(expected, audit.accepted)
        corpus = pd.read_csv(OUTPUT / dataset / f'corpus_{variant}.csv')
        assert set(corpus.nearest_member_id).issubset(frame.loc[frame.label == 1, 'example_id'])
        if variant == 'original':
            np.testing.assert_allclose(corpus.loc[corpus.label == 1, 'overlap_5'], 1)
    for epoch in [0, 5]:
        output = pd.read_csv(OUTPUT / dataset / f'output_epoch_{epoch}.csv')
        assert set(output.example_id) == set(select_output_cohort(frame).example_id)
        assert output[['suffix_exact', 'suffix_overlap', 'suffix_edit']].ge(0).all().all()
        assert output[['suffix_exact', 'suffix_overlap', 'suffix_edit']].le(1).all().all()
        conditional = pd.read_csv(OUTPUT / dataset / f'conditional_original_epoch_{epoch}.csv')
        np.testing.assert_allclose(conditional.conditional_sum, conditional.conditional_mean * conditional.answer_tokens, rtol=2e-6)
        assert not conditional.conditional_truncated.any()
    for seed in [123, 2026]:
        repeat = OUTPUT / f'{dataset}_seed_{seed}'
        config = json.loads((repeat / 'config.json').read_text())
        assert config['training_seed'] == seed and config['assignment_seed'] == 42
        assert config['frame_sha256'] == fingerprint(frame)
        assert set(json.loads((repeat / 'training_ids.json').read_text())) == set(frame.loc[frame.label == 1, 'example_id'])
        for epoch in [1, 3, 5]:
            measurements = pd.read_csv(repeat / f'scores_epoch_{epoch}.csv')
            assert set(measurements.example_id) == set(frame.example_id)
            np.testing.assert_allclose(measurements.reference, measurements.neg_nll - measurements.reference_neg_nll)
    checks[dataset + '_splits_transformations_repeats'] = 'passed'
metrics = pd.read_csv(OUTPUT / 'metrics.csv')
predictions = pd.read_csv(OUTPUT / 'predictions.csv')
for row in metrics.itertuples():
    group = predictions[(predictions.dataset == row.dataset) & (predictions.epoch == row.epoch) &
                        (predictions.variant == row.variant) & (predictions.scenario == row.scenario) &
                        (predictions.method == row.method)]
    assert group.example_id.is_unique and len(group) == row.n_evaluation
    values = metric_values(group.label, group.score, row.threshold, row.low_threshold)
    for key, value in values.items():
        np.testing.assert_allclose(value, getattr(row, key), atol=1e-12)
    assert row.roc_auc_ci_low <= row.roc_auc + 1e-12 <= row.roc_auc_ci_high + 1e-12
checks['all_detector_metrics_recomputed'] = 'passed'
for row in pd.read_csv(OUTPUT / 'prevalence.csv').itertuples():
    np.testing.assert_allclose(row.theoretical_precision, precision_at_prevalence(row.tpr, row.fpr, row.prevalence), atol=1e-12)
checks['prevalence_formula'] = 'passed'
for row in pd.read_csv(OUTPUT / 'downstream_metrics.csv').itertuples():
    data = pd.read_csv(OUTPUT / row.dataset / f'downstream_{row.variant}_epoch_{row.epoch}.csv')
    group = data[data.label == row.label]
    np.testing.assert_allclose(row.accuracy, group.correct.mean())
    if row.dataset == 'ag_news':
        np.testing.assert_allclose(row.macro_f1, f1_score(group.topic, group.prediction, labels=range(4), average='macro', zero_division=0))
checks['downstream_metrics_recomputed'] = 'passed'
# Existing tracked baselines are compared byte-for-byte with the unchanged repository HEAD.
if not args.allow_new_baseline:
    tracked = subprocess.check_output(['git', 'ls-files', 'results/main', 'results/smoke', 'figures'], cwd=ROOT).decode().splitlines()
    for name in tracked:
        if name.startswith('figures/extension/'):
            continue
        original = subprocess.check_output(['git', 'show', 'HEAD:' + name], cwd=ROOT)
        assert (ROOT / name).read_bytes() == original, f'Original baseline changed: {name}'
    checks['original_results_and_figures_unchanged'] = 'passed'
else:
    checks['original_results_and_figures_unchanged'] = 'not required for a new reproduction'
notebook = nbformat.read(ROOT / 'Project.ipynb', as_version=4)
code = [cell for cell in notebook.cells if cell.cell_type == 'code']
assert [cell.execution_count for cell in code] == list(range(1, len(code) + 1))
assert not any(output.output_type == 'error' for cell in code for output in cell.outputs)
lines = sum(bool(line.strip()) and not line.lstrip().startswith('#') for cell in code for line in cell.source.splitlines())
assert lines >= 160
checks['notebook'] = {'code_cells': len(code), 'meaningful_python_lines': lines, 'all_executed_without_errors': True}
checks['submission_v1_commit'] = subprocess.check_output(['git', 'rev-parse', 'submission-v1'], cwd=ROOT).decode().strip()
checks['figures'] = len(list((ROOT / 'figures/extension').glob('*.png')))
inventory = metrics[['dataset', 'epoch', 'variant', 'scenario', 'method', 'score_column', 'calibration_n', 'n_evaluation']].copy()
inventory['model'] = 'distilbert/distilgpt2'
inventory['model_revision'] = '2290a62682d06624634c1f46a6ad5be0f47f38aa'
inventory['training_seed'] = 42
inventory['assignment_seed'] = 42
inventory['token_cap'] = 512
inventory['experiment_kind'] = 'detector'
repeats = pd.read_csv(OUTPUT / 'seed_metrics.csv')
repeats = repeats[repeats.training_seed != 42].copy()
repeats['scenario'] = 'independent_training_seed'
repeats['calibration_n'] = repeats.dataset.map({'gsm8k': 200, 'ag_news': 160})
repeats['model'] = inventory.model.iloc[0]
repeats['model_revision'] = inventory.model_revision.iloc[0]
repeats['assignment_seed'], repeats['token_cap'], repeats['experiment_kind'] = 42, 512, 'detector'
inventory = pd.concat([inventory, repeats[inventory.columns]], ignore_index=True)
tasks = pd.read_csv(OUTPUT / 'downstream_metrics.csv').groupby(['dataset', 'epoch', 'variant'], as_index=False).n.sum()
tasks = tasks.rename(columns={'n': 'n_evaluation'})
tasks['scenario'], tasks['method'], tasks['score_column'] = 'paired_task_evaluation', 'Task accuracy', 'correct'
tasks['calibration_n'] = 0
tasks['model'], tasks['model_revision'] = inventory.model.iloc[0], inventory.model_revision.iloc[0]
tasks['training_seed'], tasks['assignment_seed'], tasks['token_cap'], tasks['experiment_kind'] = 42, 42, 512, 'downstream'
inventory = pd.concat([inventory, tasks[inventory.columns]], ignore_index=True)
inventory.to_csv(OUTPUT / 'experiment_inventory.csv', index=False)
source_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for folder in ['src', 'scripts', 'tests'] for path in (ROOT / folder).glob('*.py')}
write_json(OUTPUT / 'code_sha256.json', source_hashes)
write_json(OUTPUT / 'validation.json', checks)
print(json.dumps(checks, indent=2))
