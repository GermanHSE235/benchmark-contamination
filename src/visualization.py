"""Generate publication-friendly static figures from measured scores."""
import argparse
from pathlib import Path
from .config import ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

COLORS = {'NLL': '#2563eb', 'Min-K%': '#d97706', 'Min-K%++': '#059669',
          'Reference': '#7c3aed', 'Zlib': '#dc2626'}


def make_figures(results='results/main', figures='figures'):
    results, figures = Path(results), Path(figures)
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 110})
    metrics = pd.read_csv(results / 'metrics.csv')
    epoch = int(metrics.epoch.max())
    scores = pd.read_csv(results / f'scores_epoch_{epoch}.csv')
    final = scores[(scores.partition == 'evaluation') & (scores['mode'] == 'full') &
                   (scores.variant == 'original')]
    methods = metrics[(metrics.epoch == epoch) & (metrics['mode'] == 'full') &
                      (metrics.variant == 'original')]

    def save(name):
        plt.tight_layout()
        plt.savefig(figures / f'{name}.png', dpi=180, bbox_inches='tight')
        plt.savefig(figures / f'{name}.pdf', bbox_inches='tight')
        plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for _, row in methods.iterrows():
        fpr, tpr, _ = roc_curve(final.label, final[row.score_column])
        precision, recall, _ = precision_recall_curve(final.label, final[row.score_column])
        axes[0].plot(fpr, tpr, label=f'{row.method} ({row.roc_auc:.3f})', color=COLORS[row.method])
        axes[1].plot(recall, precision, label=f'{row.method} ({row.average_precision:.3f})', color=COLORS[row.method])
    axes[0].plot([0, 1], [0, 1], '--', color='gray', alpha=.6)
    axes[1].axhline(.5, linestyle='--', color='gray', alpha=.6)
    axes[0].set(xlabel='False positive rate', ylabel='True positive rate', title=f'ROC · epoch {epoch} · full text')
    axes[1].set(xlabel='Recall', ylabel='Precision', title='Precision–recall · 50% member prevalence')
    for ax in axes:
        ax.legend(fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    save('roc_pr')

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (_, row) in zip(axes.flat, methods.iterrows()):
        edges = np.histogram_bin_edges(final[row.score_column], bins=25)
        for label, name, color in [(0, 'Control', '#64748b'), (1, 'Member', '#2563eb')]:
            ax.hist(final.loc[final.label == label, row.score_column], bins=edges,
                    alpha=.55, density=True, label=name, color=color)
        ax.axvline(row.threshold, color='black', linestyle='--', label='Calibration F1 threshold')
        ax.set(title=f'{row.method}: {row.score_column}', xlabel='Score (higher = more member-like)', ylabel='Density')
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].axis('off')
    save('score_distributions')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for position, (_, row) in enumerate(methods.iterrows()):
        error = [[max(0, row.roc_auc - row.roc_auc_ci_low)],
                 [max(0, row.roc_auc_ci_high - row.roc_auc)]]
        ax.bar(position, row.roc_auc, color=COLORS[row.method], width=.65)
        ax.errorbar(position, row.roc_auc, yerr=error, color='black', capsize=4)
    ax.set_xticks(range(len(methods)), methods.method)
    ax.axhline(.5, linestyle='--', color='gray')
    ax.set(ylabel='Held-out ROC-AUC', ylim=(0, 1), title='Detection methods · 95% stratified bootstrap CI')
    save('method_comparison')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    full = metrics[(metrics['mode'] == 'full') & (metrics.variant == 'original')]
    for name, group in full.groupby('method', sort=False):
        group = group.sort_values('epoch')
        axes[0].plot(group.epoch, group.roc_auc, 'o-', label=name, color=COLORS[name])
        axes[1].plot(group.epoch, group.tpr_at_5pct_fpr, 'o-', label=name, color=COLORS[name])
    axes[0].axhline(.5, linestyle='--', color='gray')
    axes[0].set(ylabel='ROC-AUC', title='Effect of deliberate exposure')
    axes[1].set(ylabel='TPR at empirical FPR ≤ 5%', title='Low false-positive detection')
    for ax in axes:
        ax.set(xlabel='Fine-tuning epoch', ylim=(0, 1.02), xticks=sorted(full.epoch.unique()))
        ax.legend(fontsize=9)
    save('epoch_effect')

    sensitivity = pd.read_csv(results / 'k_sensitivity.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, family in zip(axes, ['Min-K%', 'Min-K%++']):
        group = sensitivity[(sensitivity.method == family) & (sensitivity['mode'] == 'full') &
                            (sensitivity.epoch == epoch)].copy()
        group['k'] = group.score_column.str.extract(r'_(\d+)$').astype(int)
        group = group.sort_values('k')
        ax.plot(group.k, group.calibration_auc, 'o--', label='Calibration')
        ax.plot(group.k, group.roc_auc, 's-', label='Evaluation (descriptive)')
        ax.set(title=family, xlabel='K (%)', ylabel='ROC-AUC', xticks=group.k, ylim=(.4, 1))
        ax.legend()
    save('k_sensitivity')

    fig, ax = plt.subplots(figsize=(9, 4.5))
    pivot = metrics[(metrics.epoch == epoch) & (metrics.variant == 'original')].pivot(
        index='method', columns='mode', values='roc_auc')
    pivot = pivot.reindex(list(COLORS))
    pivot[['question', 'answer', 'full']].plot.bar(ax=ax, rot=0)
    ax.set(ylabel='ROC-AUC', xlabel='', ylim=(0, 1), title='Standalone question / standalone answer / full text')
    save('text_views')

    lengths = pd.read_csv(results / 'length_analysis.csv')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    subset = lengths[(lengths.epoch == epoch) & (lengths['mode'] == 'full')]
    for name, group in subset.groupby('method', sort=False):
        group = group.set_index('length_bin').reindex(['short', 'medium', 'long'])
        ax.plot(group.index, group.roc_auc, 'o-', color=COLORS[name], label=name)
    ax.set(ylabel='ROC-AUC', xlabel='Length stratum (calibration-derived cuts)',
           title='Length sensitivity · descriptive subgroups', ylim=(0, 1.02))
    ax.legend(ncol=3, fontsize=9)
    save('length_effect')

    changed = metrics[(metrics.epoch == epoch) & (metrics['mode'] == 'full')]
    if changed.variant.nunique() > 1:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        changed.pivot(index='method', columns='variant', values='roc_auc').reindex(list(COLORS)).plot.bar(ax=ax, rot=0)
        ax.set(xlabel='', ylabel='ROC-AUC', ylim=(0, 1), title='Formatting robustness · original calibration frozen')
        save('format_robustness')
    print(f'Figures saved to {figures.resolve()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results/main')
    parser.add_argument('--figures', default='figures')
    args = parser.parse_args()
    make_figures(args.results, args.figures)
