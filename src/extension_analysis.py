"""Statistical analysis and detector comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, precision_score,
                             recall_score, f1_score, accuracy_score, brier_score_loss)
from .config import ROOT, write_json
from .evaluate import calibrate
from .extension_methods import fit_ensemble
from .extension_experiment import OUTPUT, atomic_csv

BASE_METHODS = {'NLL': ['neg_nll'], 'Min-K%': [f'mink_{k}' for k in [10, 20, 30, 50]],
                'Min-K%++': [f'minkpp_{k}' for k in [10, 20, 30, 50]],
                'Reference': ['reference'], 'Zlib': ['zlib']}
CORPUS_METHODS = {f'{n}-gram': [f'overlap_{n}'] for n in range(1, 6)}
CORPUS_METHODS.update({'Jaccard': ['jaccard'], 'Semantic corpus': ['semantic']})


def metric_values(labels, scores, threshold, low_threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    predicted = scores >= threshold
    fpr, tpr, _ = roc_curve(labels, scores)
    result = {'roc_auc': roc_auc_score(labels, scores),
              'average_precision': average_precision_score(labels, scores),
              'precision': precision_score(labels, predicted, zero_division=0),
              'recall': recall_score(labels, predicted, zero_division=0),
              'f1': f1_score(labels, predicted, zero_division=0),
              'operating_tpr': float(predicted[labels == 1].mean()),
              'operating_fpr': float(predicted[labels == 0].mean()),
              'low_fpr_tpr': float((scores[labels == 1] >= low_threshold).mean()),
              'low_fpr_fpr': float((scores[labels == 0] >= low_threshold).mean()),
              'n_evaluation': len(labels), 'n_controls': int((labels == 0).sum()),
              'fpr_resolution': 1 / int((labels == 0).sum())}
    for rate in [.01, .05, .1]:
        result[f'tpr_at_{int(100*rate)}pct_fpr'] = float(tpr[fpr <= rate].max())
    return result


def bootstrap_indices(labels, count=1000, seed=44):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(np.asarray(labels) == label) for label in [0, 1]]
    for _ in range(count):
        yield np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])


def auc_interval(labels, scores, count=1000):
    labels, scores = np.asarray(labels), np.asarray(scores)
    values = [roc_auc_score(labels[i], scores[i]) for i in bootstrap_indices(labels, count)]
    return np.quantile(values, [.025, .975])


def paired_auc(labels, before, after, count=1000):
    labels, before, after = map(np.asarray, (labels, before, after))
    values = [roc_auc_score(labels[i], after[i]) - roc_auc_score(labels[i], before[i])
              for i in bootstrap_indices(labels, count)]
    lower, upper = np.quantile(values, [.025, .975])
    return {'auc_difference': roc_auc_score(labels, after) - roc_auc_score(labels, before),
            'difference_ci_low': lower, 'difference_ci_high': upper, 'bootstrap_samples': count}


def precision_at_prevalence(tpr, fpr, prevalence):
    denominator = tpr * prevalence + fpr * (1 - prevalence)
    return tpr * prevalence / denominator if denominator else np.nan


def full_scores(dataset, epoch, variant='original'):
    folder = OUTPUT / dataset
    if dataset == 'gsm8k' and variant in ('original', 'format'):
        if epoch == 0 and variant == 'format':
            frame = pd.read_csv(ROOT / 'results/main/format_baseline.csv')
            frame['epoch'] = 0
        else:
            frame = pd.read_csv(ROOT / f'results/main/scores_epoch_{epoch}.csv')
            frame = frame[(frame['mode'] == 'full') & (frame.variant == variant)].copy()
    elif dataset == 'ag_news' and variant == 'original':
        frame = pd.read_csv(folder / f'scores_epoch_{epoch}.csv')
    else:
        frame = pd.read_csv(folder / f'full_{variant}_epoch_{epoch}.csv')
        frame['epoch'] = epoch
    frame['variant'] = variant
    if 'reference' not in frame:
        base = frame if epoch == 0 else full_scores(dataset, 0, variant)
        mapping = base.set_index('example_id').neg_nll
        frame['reference_neg_nll'] = frame.example_id.map(mapping)
        frame['reference'] = frame.neg_nll - frame.reference_neg_nll
    conditional_path = folder / f'conditional_{variant}_epoch_{epoch}.csv'
    if conditional_path.exists():
        conditional = pd.read_csv(conditional_path)
        frame = frame.merge(conditional[['example_id', 'conditional_mean', 'conditional_sum', 'answer_tokens']],
                            on='example_id', validate='one_to_one')
    corpus = pd.read_csv(folder / f'corpus_{variant}.csv')
    if variant in ('lexical', 'semantic'):
        corpus = corpus[corpus.accepted]
    columns = ['example_id', 'semantic', 'jaccard', 'paired_cosine'] + [f'overlap_{n}' for n in range(1, 6)]
    frame = frame.merge(corpus[columns], on='example_id', validate='one_to_one')
    frame['dataset'] = dataset
    if dataset == 'gsm8k' and variant == 'original' and epoch in (0, 5):
        standalone = pd.read_csv(ROOT / f'results/main/scores_epoch_{epoch}.csv')
        for mode in ['question', 'answer']:
            lookup = standalone[(standalone['mode'] == mode) & (standalone.variant == 'original')].set_index('example_id')
            frame[mode + '_mean'] = frame.example_id.map(lookup.neg_nll)
    return frame


def evaluate_single(calibration, final, method, column, metadata, count, thresholds=None):
    thresholds = calibrate(calibration.label.to_numpy(), calibration[column].to_numpy()) if thresholds is None else thresholds
    threshold, low = thresholds
    labels, scores = final.label.to_numpy(), final[column].to_numpy()
    row = dict(metadata, method=method, score_column=column, threshold=threshold, low_threshold=low,
               calibration_n=len(calibration), calibration_auc=roc_auc_score(calibration.label, calibration[column]),
               bootstrap_samples=count)
    row.update(metric_values(labels, scores, threshold, low))
    row['roc_auc_ci_low'], row['roc_auc_ci_high'] = auc_interval(labels, scores, count)
    predictions = final[['example_id', 'label', 'partition']].copy()
    for key, value in metadata.items():
        predictions[key] = value
    predictions['method'] = method
    predictions['score'] = scores
    predictions['threshold'] = threshold
    predictions['prediction'] = scores >= threshold
    return row, predictions


def analyze_dataset(dataset, count):
    records, prediction_frames, paired, ensemble_parameters, length_records = [], [], [], [], []
    all_scores = []
    for epoch in [0, 1, 3, 5]:
        original = full_scores(dataset, epoch)
        calibration = original[original.partition == 'calibration']
        original_final = original[original.partition == 'evaluation']
        variants = ['original']
        if epoch == 5:
            variants += ['format', 'lexical', 'semantic'] if dataset == 'gsm8k' else ['format']
        methods = dict(BASE_METHODS)
        if epoch in [0, 5]:
            methods.update(CORPUS_METHODS)
            if 'conditional_mean' in original:
                methods.update({'Conditional mean': ['conditional_mean'], 'Conditional sum': ['conditional_sum']})
            if dataset == 'gsm8k':
                methods.update({'Question only': ['question_mean'], 'Answer only': ['answer_mean']})
        for variant in variants:
            data = original.copy() if variant == 'original' else full_scores(dataset, epoch, variant)
            all_scores.append(data)
            final = data[data.partition == 'evaluation']
            changed_calibration = data[data.partition == 'calibration']
            for method, candidates in methods.items():
                if any(c not in data for c in candidates):
                    continue
                column = max(candidates, key=lambda c: roc_auc_score(calibration.label, calibration[c]))
                base_thresholds = calibrate(calibration.label.to_numpy(), calibration[column].to_numpy())
                meta = {'dataset': dataset, 'epoch': epoch, 'variant': variant, 'scenario': 'fixed_original'}
                row, predictions = evaluate_single(calibration, final, method, column, meta, count, base_thresholds)
                records.append(row)
                prediction_frames.append(predictions)
                if variant != 'original':
                    # Recalibrate the threshold while keeping K fixed.
                    meta['scenario'] = 'recalibrated_threshold'
                    row, predictions = evaluate_single(changed_calibration, final, method, column, meta, count)
                    records.append(row)
                    prediction_frames.append(predictions)
                    matched = original_final.set_index('example_id').loc[final.example_id]
                    assert np.array_equal(matched.label, final.label)
                    pair = dict(dataset=dataset, epoch=epoch, variant=variant, method=method, n=len(final),
                                original_auc=roc_auc_score(matched.label, matched[column]),
                                transformed_auc=roc_auc_score(final.label, final[column]))
                    pair.update(paired_auc(final.label, matched[column], final[column], count))
                    paired.append(pair)
                if variant == 'original' and epoch == 5:
                    cuts = calibration.n_tokens.quantile([1/3, 2/3]).to_numpy()
                    bins = np.digitize(final.n_tokens, cuts)
                    for i, name in enumerate(['short', 'medium', 'long']):
                        group = final[bins == i]
                        if group.label.nunique() == 2:
                            length_records.append({'dataset': dataset, 'method': method, 'length_bin': name,
                                                   'n': len(group), 'lower_cut': cuts[0], 'upper_cut': cuts[1],
                                                   'roc_auc': roc_auc_score(group.label, group[column])})
        if epoch == 5:
            feature_sets = {'Length only': ['n_tokens', 'answer_tokens'],
                            'Ensemble reference-free': ['neg_nll', 'mink_20', 'minkpp_20', 'zlib'],
                            'Ensemble reference-based': ['neg_nll', 'mink_20', 'minkpp_20', 'zlib', 'reference']}
            for name, features in feature_sets.items():
                model, oof, c = fit_ensemble(calibration, features)
                cal = calibration.copy()
                cal['ensemble'] = oof
                thresholds = calibrate(cal.label.to_numpy(), oof)
                for variant in variants:
                    data = original.copy() if variant == 'original' else full_scores(dataset, epoch, variant)
                    if any(f not in data for f in features):
                        continue
                    final = data[data.partition == 'evaluation'].copy()
                    final['ensemble'] = model.predict_proba(final[features])[:, 1]
                    row, predictions = evaluate_single(cal, final, name, 'ensemble',
                        {'dataset': dataset, 'epoch': epoch, 'variant': variant, 'scenario': 'fixed_original'}, count, thresholds)
                    row['brier_score'] = brier_score_loss(final.label, final.ensemble)
                    row['calibration_auc'] = roc_auc_score(cal.label, oof)
                    row['C'] = c
                    records.append(row)
                    prediction_frames.append(predictions)
                scale, logistic = model.named_steps['standardscaler'], model.named_steps['logisticregression']
                ensemble_parameters.append({'dataset': dataset, 'method': name, 'features': features, 'C': c,
                                            'mean': scale.mean_.tolist(), 'scale': scale.scale_.tolist(),
                                            'coefficient': logistic.coef_[0].tolist(), 'intercept': float(logistic.intercept_[0]),
                                            'calibration_ids': calibration.example_id.tolist(), 'threshold': thresholds[0],
                                            'threshold_source': '4-fold OOF calibration; calibration-selected C'})
    # Use a separate calibration subset for output-only detection.
    for epoch in [0, 5]:
        output = pd.read_csv(OUTPUT / dataset / f'output_epoch_{epoch}.csv')
        cal, final = output[output.partition == 'calibration'], output[output.partition == 'evaluation']
        for method, column in [('Suffix exact', 'suffix_exact'), ('Suffix overlap', 'suffix_overlap'), ('Suffix edit', 'suffix_edit')]:
            row, predictions = evaluate_single(cal, final, method, column,
                {'dataset': dataset, 'epoch': epoch, 'variant': 'original', 'scenario': 'output_cohort'}, count)
            records.append(row)
            prediction_frames.append(predictions)
    return (pd.DataFrame(records), pd.concat(prediction_frames, ignore_index=True), pd.DataFrame(paired),
            ensemble_parameters, pd.DataFrame(length_records), pd.concat(all_scores, ignore_index=True))


def task_analysis(count):
    summaries, pairs, inflation = [], [], []
    for dataset in ['gsm8k', 'ag_news']:
        folder = OUTPUT / dataset
        variants = ['original', 'semantic'] if dataset == 'gsm8k' else ['original', 'format']
        frames = {}
        for epoch, variant in [(0, 'original'), (5, 'original'), (5, variants[1])]:
            frame = pd.read_csv(folder / f'downstream_{variant}_epoch_{epoch}.csv')
            frame = frame.sort_values('example_id').reset_index(drop=True)
            frames[(epoch, variant)] = frame
            for label, group in frame.groupby('label'):
                correct = group.correct.astype(float).to_numpy()
                rng = np.random.default_rng(44)
                boot = [rng.choice(correct, len(correct), replace=True).mean() for _ in range(count)]
                row = {'dataset': dataset, 'epoch': epoch, 'variant': variant, 'label': label,
                       'n': len(group), 'accuracy': correct.mean(),
                       'accuracy_ci_low': np.quantile(boot, .025), 'accuracy_ci_high': np.quantile(boot, .975)}
                if dataset == 'ag_news':
                    row['macro_f1'] = f1_score(group.topic, group.prediction, labels=range(4), average='macro', zero_division=0)
                else:
                    row['cap_fraction'] = group.reached_token_cap.mean()
                    row['delimiter_fraction'] = group.has_answer_delimiter.mean()
                summaries.append(row)
        base, tuned, changed = frames[(0, 'original')], frames[(5, 'original')], frames[(5, variants[1])]
        assert base.example_id.equals(tuned.example_id) and base.example_id.equals(changed.example_id)
        for label in [0, 1]:
            mask = base.label == label
            for name, left, right in [('training_gain', base, tuned), ('rewrite_change', tuned, changed)]:
                differences = right.loc[mask, 'correct'].astype(float).to_numpy() - left.loc[mask, 'correct'].astype(float).to_numpy()
                rng = np.random.default_rng(44)
                boot = [rng.choice(differences, len(differences), replace=True).mean() for _ in range(count)]
                pairs.append({'dataset': dataset, 'label': label, 'comparison': name, 'n': len(differences),
                              'accuracy_difference': differences.mean(), 'ci_low': np.quantile(boot, .025),
                              'ci_high': np.quantile(boot, .975)})
        gains = tuned.correct.astype(float).to_numpy() - base.correct.astype(float).to_numpy()
        labels = base.label.to_numpy()
        value = gains[labels == 1].mean() - gains[labels == 0].mean()
        boot = [gains[i][labels[i] == 1].mean() - gains[i][labels[i] == 0].mean()
                for i in bootstrap_indices(labels, count)]
        inflation.append({'dataset': dataset, 'difference_in_differences': value,
                          'ci_low': np.quantile(boot, .025), 'ci_high': np.quantile(boot, .975),
                          'bootstrap_samples': count})
    return pd.DataFrame(summaries), pd.DataFrame(pairs), pd.DataFrame(inflation)


def additional_tables(metrics, predictions, scores, count):
    prevalence = []
    selected = metrics[(metrics.epoch == 5) & (metrics.variant == 'original') & (metrics.scenario == 'fixed_original')]
    for row in selected.itertuples():
        for p in [.01, .05, .1, .2, .5]:
            prevalence.append({'dataset': row.dataset, 'method': row.method, 'prevalence': p,
                               'tpr': row.operating_tpr, 'fpr': row.operating_fpr,
                               'theoretical_precision': precision_at_prevalence(row.operating_tpr, row.operating_fpr, p)})
    atomic_csv(pd.DataFrame(prevalence), OUTPUT / 'prevalence.csv')
    calibration_bins, errors, disagreements, comparisons, disagreement_examples = [], [], [], [], []
    for dataset in ['gsm8k', 'ag_news']:
        subset = predictions[(predictions.dataset == dataset) & (predictions.epoch == 5) &
                             (predictions.variant == 'original') & (predictions.scenario == 'fixed_original')]
        wide = subset.pivot(index='example_id', columns='method', values='score')
        labels = subset.drop_duplicates('example_id').set_index('example_id').loc[wide.index, 'label']
        for method in ['Ensemble reference-free', 'Ensemble reference-based', 'Length only']:
            values = wide[method]
            for low in np.arange(0., 1., .2):
                mask = (values >= low) & (values < low + .2 + (1e-10 if low > .7 else 0))
                if mask.any():
                    calibration_bins.append({'dataset': dataset, 'method': method, 'bin_low': low,
                                             'n': int(mask.sum()), 'mean_probability': values[mask].mean(),
                                             'member_fraction': labels[mask].mean()})
        reference_free = ['NLL', 'Min-K%', 'Min-K%++', 'Zlib']
        # Select the comparison method using calibration AUC.
        candidates = selected[(selected.dataset == dataset) & selected.method.isin(reference_free)]
        best = candidates.sort_values(['calibration_auc', 'method'], ascending=[False, True]).iloc[0].method
        for ensemble in ['Ensemble reference-free', 'Ensemble reference-based']:
            pair = {'dataset': dataset, 'comparison': ensemble + ' minus ' + best, 'comparator_selection': 'calibration_auc'}
            pair.update(paired_auc(labels, wide[best], wide[ensemble], count))
            comparisons.append(pair)
        decisions = subset.pivot(index='example_id', columns='method', values='prediction')
        core = decisions[['NLL', 'Min-K%', 'Min-K%++', 'Reference', 'Ensemble reference-free']]
        disagreement_count = core.sum(axis=1).map(lambda n: min(n, len(core.columns)-n))
        chosen = disagreement_count[disagreement_count > 0].rename('minority_votes').reset_index()
        chosen = chosen.sort_values(['minority_votes', 'example_id'], ascending=[False, True]).head(5)
        for selected_example in chosen.itertuples():
            record = {'dataset': dataset, 'example_id': selected_example.example_id,
                      'label': int(labels.loc[selected_example.example_id]), 'minority_votes': selected_example.minority_votes,
                      'selection_rule': 'most balanced votes, then ascending stable ID'}
            record.update({name: bool(core.loc[selected_example.example_id, name]) for name in core})
            disagreement_examples.append(record)
        for a in core:
            for b in core:
                disagreements.append({'dataset': dataset, 'method_a': a, 'method_b': b,
                                      'disagreement_fraction': (core[a] != core[b]).mean()})
        method = 'Ensemble reference-free'
        errors_frame = subset[subset.method == method].copy()
        errors_frame['outcome'] = np.select([(errors_frame.label == 1) & errors_frame.prediction,
                                            (errors_frame.label == 0) & errors_frame.prediction,
                                            (errors_frame.label == 1) & ~errors_frame.prediction], ['TP', 'FP', 'FN'], default='TN')
        errors_frame['distance_to_threshold'] = (errors_frame.score - errors_frame.threshold).abs()
        for outcome, group in errors_frame.groupby('outcome'):
            # Nearest and furthest from threshold, with stable-ID tie breaking.
            ordered = group.sort_values(['distance_to_threshold', 'example_id'])
            for rule, row in [('nearest_threshold', ordered.iloc[0]), ('furthest_threshold', ordered.iloc[-1])]:
                errors.append({'dataset': dataset, 'method': method, 'outcome': outcome, 'selection_rule': rule,
                               'example_id': row.example_id, 'label': row.label, 'score': row.score, 'threshold': row.threshold})
    atomic_csv(pd.DataFrame(calibration_bins), OUTPUT / 'ensemble_calibration.csv')
    atomic_csv(pd.DataFrame(errors), OUTPUT / 'qualitative_selection.csv')
    atomic_csv(pd.DataFrame(disagreements), OUTPUT / 'disagreements.csv')
    atomic_csv(pd.DataFrame(disagreement_examples), OUTPUT / 'disagreement_examples.csv')
    atomic_csv(pd.DataFrame(comparisons), OUTPUT / 'ensemble_paired.csv')
    # Explicit column names avoid duplicate names after stacking the correlation matrix.
    all_correlations = []
    for dataset in ['gsm8k', 'ag_news']:
        subset = predictions[(predictions.dataset == dataset) & (predictions.epoch == 5) &
                             (predictions.variant == 'original') & (predictions.scenario == 'fixed_original')]
        corr = subset.pivot(index='example_id', columns='method', values='score').corr(method='spearman')
        corr.index.name, corr.columns.name = 'method_a', 'method_b'
        table = corr.stack().rename('spearman').reset_index()
        table['dataset'] = dataset
        all_correlations.append(table)
    atomic_csv(pd.concat(all_correlations), OUTPUT / 'correlations.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        raise ValueError('At least one bootstrap replicate is required.')
    tables = [analyze_dataset(dataset, args.bootstrap) for dataset in ['gsm8k', 'ag_news']]
    names = ['metrics', 'predictions', 'paired_transformations', 'ensemble_parameters', 'length_analysis', 'scores']
    consolidated = {}
    for index, name in enumerate(names):
        if name == 'ensemble_parameters':
            write_json(OUTPUT / (name + '.json'), sum([t[index] for t in tables], []))
        else:
            consolidated[name] = pd.concat([t[index] for t in tables], ignore_index=True)
            atomic_csv(consolidated[name], OUTPUT / (name + '.csv'))
    tasks, pairs, inflation = task_analysis(args.bootstrap)
    atomic_csv(tasks, OUTPUT / 'downstream_metrics.csv')
    atomic_csv(pairs, OUTPUT / 'downstream_paired.csv')
    atomic_csv(inflation, OUTPUT / 'performance_inflation.csv')
    additional_tables(consolidated['metrics'], consolidated['predictions'], consolidated['scores'], args.bootstrap)
    write_json(OUTPUT / 'analysis_config.json', {'bootstrap_samples': args.bootstrap, 'bootstrap_seed': 44,
               'uncertainty': 'example bootstrap conditional on fixed training and calibration',
               'low_fpr': 'descriptive ROC endpoints and independent calibration-derived 5% threshold',
               'ensemble': '4-fold calibration CV, C=[.01,.1,1,10], OOF calibration thresholds',
               'transformations': 'paired accepted subsets; fixed original and threshold-only recalibration'})
    print(consolidated['metrics'].query("epoch == 5 and variant == 'original' and scenario == 'fixed_original'")
          [['dataset', 'method', 'roc_auc', 'f1']].to_string(index=False))


if __name__ == '__main__':
    main()
