"""Calibrate only on calibration examples; report held-out detector metrics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, precision_score, recall_score, f1_score)
from .config import Config, write_json

FAMILIES = {'NLL': ['neg_nll'], 'Min-K%': ['mink_10', 'mink_20', 'mink_30', 'mink_50'],
            'Min-K%++': ['minkpp_10', 'minkpp_20', 'minkpp_30', 'minkpp_50'],
            'Reference': ['reference'], 'Zlib': ['zlib']}


def calibrate(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    # Predeclared tie-break: the highest threshold among equal calibration F1s.
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
    fpr, tpr, roc_thresholds = roc_curve(labels, scores, drop_intermediate=False)
    feasible = np.flatnonzero(fpr <= 0.05)
    best_low = feasible[np.argmax(tpr[feasible])]
    return float(thresholds[best]), float(roc_thresholds[best_low])


def metrics(labels, scores, threshold, low_fpr_threshold):
    predicted = scores >= threshold
    true_positive = int(((labels == 1) & predicted).sum())
    precision = true_positive / max(1, int(predicted.sum()))
    recall = true_positive / max(1, int((labels == 1).sum()))
    fpr, tpr, _ = roc_curve(labels, scores)
    return {'roc_auc': roc_auc_score(labels, scores),
            'average_precision': average_precision_score(labels, scores),
            'precision': precision,
            'recall': recall,
            'f1': 2 * precision * recall / max(precision + recall, 1e-12),
            'tpr_at_5pct_fpr': float(tpr[fpr <= .05].max()),
            'calibrated_low_fpr_tpr': float((scores[labels == 1] >= low_fpr_threshold).mean()),
            'calibrated_low_fpr_fpr': float((scores[labels == 0] >= low_fpr_threshold).mean())}


def bootstrap(labels, scores, threshold, low_threshold, count, seed):
    """Stratified example bootstrap, conditional on fixed calibration and training."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == label) for label in (0, 1)]
    if np.unique(scores).size == 1:
        values = metrics(labels, scores, threshold, low_threshold)
        return {name + suffix: value for name, value in values.items()
                for suffix in ('_ci_low', '_ci_high')}
    samples = []
    for _ in range(count):
        indices = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        samples.append(metrics(labels[indices], scores[indices], threshold, low_threshold))
    frame = pd.DataFrame(samples)
    result = {}
    for name in frame:
        result[name + '_ci_low'], result[name + '_ci_high'] = np.quantile(frame[name], [.025, .975])
    return result


def evaluate_file(path, bootstrap_count=1000):
    data = pd.read_csv(path)
    selected, sensitivity = [], []
    for (epoch, mode), original in data[data.variant == 'original'].groupby(['epoch', 'mode']):
        calibration = original[original.partition == 'calibration']
        for family, candidates in FAMILIES.items():
            # Candidate order gives the smallest K in an exact AUC tie.
            column = max(candidates, key=lambda c: roc_auc_score(calibration.label, calibration[c]))
            threshold, low_threshold = calibrate(calibration.label.to_numpy(), calibration[column].to_numpy())
            for variant, view in data[(data.epoch == epoch) & (data['mode'] == mode)].groupby('variant'):
                final = view[view.partition == 'evaluation']
                labels, scores = final.label.to_numpy(), final[column].to_numpy()
                row = {'epoch': epoch, 'mode': mode, 'variant': variant, 'method': family,
                       'score_column': column, 'threshold': threshold,
                       'low_fpr_threshold': low_threshold, 'n_evaluation': len(final),
                       'calibration_auc': roc_auc_score(calibration.label, calibration[column]),
                       'bootstrap_samples': bootstrap_count}
                row.update(metrics(labels, scores, threshold, low_threshold))
                if bootstrap_count:
                    row.update(bootstrap(labels, scores, threshold, low_threshold,
                                         bootstrap_count, Config().seed + 2))
                selected.append(row)
            for candidate in candidates:
                final = original[original.partition == 'evaluation']
                candidate_threshold, candidate_low = calibrate(calibration.label.to_numpy(), calibration[candidate].to_numpy())
                row = {'epoch': epoch, 'mode': mode, 'method': family, 'score_column': candidate,
                       'calibration_auc': roc_auc_score(calibration.label, calibration[candidate])}
                row.update(metrics(final.label.to_numpy(), final[candidate].to_numpy(),
                                   candidate_threshold, candidate_low))
                sensitivity.append(row)
    return pd.DataFrame(selected), pd.DataFrame(sensitivity)


def evaluate_directory(directory, bootstrap_count=1000):
    directory = Path(directory)
    all_metrics, all_candidates = [], []
    for file in sorted(directory.glob('scores_epoch_*.csv')):
        print(f'Evaluate {file.name}, bootstrap={bootstrap_count}', flush=True)
        selected, candidates = evaluate_file(file, bootstrap_count)
        all_metrics.append(selected)
        all_candidates.append(candidates)
    result = pd.concat(all_metrics, ignore_index=True)
    result.to_csv(directory / 'metrics.csv', index=False)
    pd.concat(all_candidates, ignore_index=True).to_csv(directory / 'k_sensitivity.csv', index=False)
    # Calibration-derived length bins, never fitted using held-out labels/scores.
    length_rows = []
    for file in sorted(directory.glob('scores_epoch_*.csv')):
        data = pd.read_csv(file)
        for (epoch, mode, variant), frame in data.groupby(['epoch', 'mode', 'variant']):
            if variant != 'original':
                continue
            cuts = frame.loc[frame.partition == 'calibration', 'n_tokens'].quantile([1/3, 2/3]).to_numpy()
            final = frame[frame.partition == 'evaluation'].copy()
            final['length_bin'] = np.digitize(final.n_tokens, cuts)
            for _, method in result[(result.epoch == epoch) & (result['mode'] == mode) &
                                    (result.variant == variant)].iterrows():
                for bin_number, group in final.groupby('length_bin'):
                    if group.label.nunique() != 2:
                        continue
                    length_rows.append({'epoch': epoch, 'mode': mode, 'method': method.method,
                                        'length_bin': ['short', 'medium', 'long'][bin_number],
                                        'n': len(group), 'members': int(group.label.sum()),
                                        'lower_cut': cuts[0], 'upper_cut': cuts[1],
                                        'roc_auc': roc_auc_score(group.label, group[method.score_column])})
    pd.DataFrame(length_rows).to_csv(directory / 'length_analysis.csv', index=False)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results/main')
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    print(evaluate_directory(args.results, args.bootstrap).to_string(index=False))
