"""Figures built exclusively from the saved extension tables."""
from pathlib import Path
from .config import ROOT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve
from .extension_experiment import OUTPUT


def make_figures():
    destination = ROOT / 'figures/extension'
    destination.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid', context='notebook', palette='colorblind')
    plt.rcParams.update({'figure.dpi': 120, 'savefig.dpi': 160, 'font.size': 10})
    def save(name):
        plt.tight_layout()
        plt.savefig(destination / f'{name}.png', bbox_inches='tight')
        plt.close()
    metrics = pd.read_csv(OUTPUT / 'metrics.csv')
    scores = pd.read_csv(OUTPUT / 'scores.csv')
    predictions = pd.read_csv(OUTPUT / 'predictions.csv')
    main = metrics.query("epoch == 5 and variant == 'original' and scenario == 'fixed_original'")
    methods = ['NLL', 'Min-K%', 'Min-K%++', 'Reference', 'Conditional mean',
               'Ensemble reference-free', 'Ensemble reference-based', 'Length only']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, dataset in zip(axes, ['gsm8k', 'ag_news']):
        data = main[main.dataset == dataset].set_index('method').loc[methods]
        positions = np.arange(len(data))
        ax.errorbar(data.roc_auc, positions,
                    xerr=[data.roc_auc-data.roc_auc_ci_low, data.roc_auc_ci_high-data.roc_auc],
                    fmt='o', capsize=3)
        ax.set_yticks(positions, data.index)
        ax.axvline(.5, linestyle='--', color='gray')
        ax.set(xlabel='Held-out ROC-AUC (95% example bootstrap CI)', title=dataset.upper(), xlim=(.35, 1.02))
    save('detectors_cross_task')
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for row, dataset in enumerate(['gsm8k', 'ag_news']):
        data = predictions.query("dataset == @dataset and epoch == 5 and variant == 'original' and scenario == 'fixed_original'")
        for method in ['NLL', 'Min-K%', 'Reference', 'Ensemble reference-free']:
            group = data[data.method == method]
            fpr, tpr, _ = roc_curve(group.label, group.score)
            precision, recall, _ = precision_recall_curve(group.label, group.score)
            axes[row, 0].plot(fpr, tpr, label=method)
            axes[row, 1].plot(recall, precision, label=method)
        axes[row, 0].plot([0, 1], [0, 1], '--', color='gray')
        axes[row, 0].set(xlabel='False positive rate', ylabel='True positive rate', title=dataset.upper() + ' ROC')
        axes[row, 1].set(xlabel='Recall', ylabel='Precision', title=dataset.upper() + ' PR (50% members)')
        for ax in axes[row]:
            ax.legend(fontsize=8)
    save('roc_pr')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, dataset in zip(axes, ['gsm8k', 'ag_news']):
        history = pd.read_json(ROOT / ('results/main/training_history.json' if dataset == 'gsm8k' else 'results/extension/ag_news/training_history.json'))
        ax.plot(history.epoch, history.training_nll, 'o-', label='Training mean NLL')
        ax.set(xlabel='Epoch', ylabel='Token-averaged training NLL', title=dataset.upper(), xticks=range(1, 6))
    save('training_losses')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, dataset in zip(axes, ['gsm8k', 'ag_news']):
        data = metrics.query("dataset == @dataset and variant == 'original' and scenario == 'fixed_original'")
        for method in ['NLL', 'Min-K%', 'Min-K%++', 'Reference']:
            group = data[data.method == method].sort_values('epoch')
            ax.plot(group.epoch, group.roc_auc, 'o-', label=method)
        ax.set(xlabel='Fine-tuning epoch', ylabel='ROC-AUC', title=dataset.upper(), xticks=[0, 1, 3, 5], ylim=(.4, 1))
        ax.legend(fontsize=8)
    save('epoch_sensitivity')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, dataset in enumerate(['gsm8k', 'ag_news']):
        eda = pd.read_csv(OUTPUT / dataset / 'eda.csv')
        for ax, column in zip(axes[row], ['words', 'full_tokens']):
            for label, name in [(0, 'Control'), (1, 'Member')]:
                ax.hist(eda.loc[eda.label == label, column], bins=25, density=True, alpha=.5, label=name)
            ax.set(xlabel=column.replace('_', ' ').title(), ylabel='Density', title=dataset.upper())
            ax.legend()
    save('length_distributions')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    paired = pd.read_csv(OUTPUT / 'paired_transformations.csv')
    data = paired.query("dataset == 'gsm8k' and variant == 'semantic'").set_index('method')
    keep = ['NLL', 'Min-K%', 'Min-K%++', 'Reference', 'Conditional mean', '5-gram', 'Semantic corpus']
    data.loc[keep, ['original_auc', 'transformed_auc']].rename(columns={'original_auc': 'Original', 'transformed_auc': 'Syntactic paraphrase'}).plot.bar(ax=axes[0], rot=35)
    axes[0].set(xlabel='', ylabel='ROC-AUC', title='GSM8K: identical accepted evaluation IDs', ylim=(.4, 1.02))
    threshold = metrics.query("dataset == 'gsm8k' and epoch == 5 and variant == 'semantic'")
    threshold = threshold[threshold.method.isin(keep)].pivot(index='method', columns='scenario', values='f1').reindex(keep)
    threshold.rename(columns={'fixed_original': 'Original threshold', 'recalibrated_threshold': 'Recalibrated threshold'}).plot.bar(ax=axes[1], rot=35)
    axes[1].legend(title='', fontsize=8)
    axes[1].set(xlabel='', ylabel='F1', title='Original vs recalibrated thresholds', ylim=(0, 1.05))
    save('paired_paraphrase')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    prevalence = pd.read_csv(OUTPUT / 'prevalence.csv')
    for ax, dataset in zip(axes, ['gsm8k', 'ag_news']):
        for method in ['NLL', 'Min-K%', 'Reference', 'Ensemble reference-free']:
            data = prevalence[(prevalence.dataset == dataset) & (prevalence.method == method)]
            ax.plot(data.prevalence * 100, data.theoretical_precision, 'o-', label=method)
        ax.set(xlabel='Assumed contamination prevalence (%)', ylabel='Theoretical precision',
               title=dataset.upper() + ': fixed measured TPR/FPR', ylim=(0, 1))
        ax.legend(fontsize=8)
    save('prevalence')
    downstream = pd.read_csv(OUTPUT / 'downstream_metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, dataset in zip(axes, ['gsm8k', 'ag_news']):
        data = downstream[downstream.dataset == dataset].copy()
        data['condition'] = data.epoch.astype(str) + ' / ' + data.variant
        order = ['0 / original', '5 / original', '5 / semantic' if dataset == 'gsm8k' else '5 / format']
        data.pivot(index='condition', columns='label', values='accuracy').reindex(order).rename(columns={0: 'Control', 1: 'Member'}).plot.bar(ax=ax, rot=20)
        ax.legend(title='')
        ax.set(xlabel='Epoch / input variant', ylabel='Task accuracy', title=dataset.upper(), ylim=(0, 1))
    save('downstream')
    corr = pd.read_csv(OUTPUT / 'correlations.csv')
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    core = ['NLL', 'Min-K%', 'Min-K%++', 'Reference', 'Conditional mean', 'Length only', 'Ensemble reference-free']
    for ax, dataset in zip(axes, ['gsm8k', 'ag_news']):
        matrix = corr[corr.dataset == dataset].pivot(index='method_a', columns='method_b', values='spearman').reindex(index=core, columns=core)
        sns.heatmap(matrix, ax=ax, annot=True, fmt='.2f', vmin=-1, vmax=1, cmap='vlag', square=True, cbar=False)
        ax.set(title=dataset.upper() + ' score correlations', xlabel='', ylabel='')
    save('score_correlations')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, dataset in zip(axes, ['gsm8k', 'ag_news']):
        data = metrics.query("dataset == @dataset and scenario == 'output_cohort'")
        data.pivot(index='method', columns='epoch', values='roc_auc').plot.bar(ax=ax, rot=0)
        ax.axhline(.5, linestyle='--', color='gray')
        ax.set(xlabel='', ylabel='ROC-AUC', title=dataset.upper() + ' prefix completion', ylim=(0, 1))
    save('output_only')
    if (OUTPUT / 'seed_metrics.csv').exists():
        seeds = pd.read_csv(OUTPUT / 'seed_metrics.csv').query('epoch == 5')
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, dataset in zip(axes, ['gsm8k', 'ag_news']):
            for method, group in seeds[seeds.dataset == dataset].groupby('method'):
                ax.plot(group.training_seed.astype(str), group.roc_auc, 'o-', label=method)
            ax.set(xlabel='Training seed (fixed assignment)', ylabel='ROC-AUC', title=dataset.upper(), ylim=(.4, 1))
            ax.legend(fontsize=8)
        save('training_seeds')
    print(f'Saved {len(list(destination.glob("*.png")))} extension figures.')


if __name__ == '__main__':
    make_figures()
