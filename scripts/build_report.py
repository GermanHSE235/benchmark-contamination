"""Build result tables and the English report directly from saved measurements."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def markdown(frame):
    def render(value):
        return f'{value:.3f}' if isinstance(value, (float, np.floating)) else str(value)
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |',
                      '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
                     ['| ' + ' | '.join(map(render, row)) + ' |'
                      for row in frame.itertuples(index=False, name=None)])


def paired_auc(labels, first, second, repeats=1000):
    rng = np.random.default_rng(44)
    groups = [np.flatnonzero(labels == label) for label in (0, 1)]
    differences = []
    for _ in range(repeats):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        differences.append(roc_auc_score(labels[idx], first[idx]) - roc_auc_score(labels[idx], second[idx]))
    return roc_auc_score(labels, first) - roc_auc_score(labels, second), *np.quantile(differences, [.025, .975])


def build():
    folder = ROOT / 'results/main'
    metrics = pd.read_csv(folder / 'metrics.csv')
    scores = pd.read_csv(folder / 'scores_epoch_5.csv')
    original = metrics[(metrics.epoch == 5) & (metrics['mode'] == 'full') & (metrics.variant == 'original')]
    full_scores = scores[(scores.partition == 'evaluation') & (scores['mode'] == 'full') &
                         (scores.variant == 'original')].sort_values('example_id')
    format_scores = scores[(scores.partition == 'evaluation') & (scores['mode'] == 'full') &
                           (scores.variant == 'format')].sort_values('example_id')
    labels = full_scores.label.to_numpy()
    comparisons = []
    a = original[original.method == 'Min-K%'].iloc[0].score_column
    b = original[original.method == 'Min-K%++'].iloc[0].score_column
    delta, low, high = paired_auc(labels, full_scores[a].to_numpy(), full_scores[b].to_numpy())
    comparisons.append({'comparison': 'Min-K% minus Min-K%++ (original full text)',
                        'delta_auc': delta, 'ci_low': low, 'ci_high': high})
    assert full_scores.example_id.tolist() == format_scores.example_id.tolist()
    for _, row in original.iterrows():
        delta, low, high = paired_auc(labels, format_scores[row.score_column].to_numpy(),
                                     full_scores[row.score_column].to_numpy())
        comparisons.append({'comparison': f'{row.method}: format minus original',
                            'delta_auc': delta, 'ci_low': low, 'ci_high': high})
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(folder / 'paired_comparisons.csv', index=False)
    table = original[['method', 'score_column', 'roc_auc', 'average_precision', 'precision', 'recall', 'f1', 'tpr_at_5pct_fpr']].copy()
    table.insert(3, '95% AUC CI', [f'[{r.roc_auc_ci_low:.3f}, {r.roc_auc_ci_high:.3f}]' for r in original.itertuples()])
    epochs = metrics[(metrics['mode'] == 'full') & (metrics.variant == 'original')].pivot(index='method', columns='epoch', values='roc_auc').reset_index()
    epochs.columns = ['Method'] + [f'Epoch {c}' for c in epochs.columns[1:]]
    views = metrics[(metrics.epoch == 5) & (metrics.variant == 'original')].pivot(index='method', columns='mode', values='roc_auc').reset_index()
    robustness = metrics[(metrics.epoch == 5) & (metrics['mode'] == 'full')][['method','variant','roc_auc','f1','calibrated_low_fpr_tpr','calibrated_low_fpr_fpr']]
    low_fpr = original[['method', 'calibrated_low_fpr_tpr', 'calibrated_low_fpr_fpr']]
    history = pd.read_json(folder / 'training_history.json')
    completion = json.loads((folder / 'completion.json').read_text())
    winner = original.sort_values('roc_auc', ascending=False).iloc[0]
    pp_difference = comparisons.iloc[0]
    difference_interpretation = ('The paired interval includes zero, so this run does not establish a clear difference.'
                                 if pp_difference.ci_low <= 0 <= pp_difference.ci_high else
                                 'The paired interval excludes zero in this run; it does not establish general superiority across models or seeds.')
    report = f'''# Benchmark Contamination: Has the Model Already Seen the Test?

**Author:** Shelepov German

**Course:** NLP, HSE Faculty of Computer Science, DSBA · Project 13

**Date:** 11 December 2026

**Status:** Completed controlled experiment; one model, one split, one training seed.

## Abstract

We study whether probability-based detectors identify deliberately introduced
benchmark exposure. DistilGPT2 is fine-tuned on 300 randomly assigned GSM8K test
examples, with 300 examples from the same test split reserved as unexposed controls.
Independent detector calibration and evaluation partitions contain 200 and 400
examples respectively. We compare NLL, Min-K% Prob, Min-K%++, a before/after
reference score, and zlib normalization at epochs 0, 1, 3, and 5.
At the predefined final full-text endpoint, {winner.method} has ROC-AUC
{winner.roc_auc:.3f} (95% stratified bootstrap CI
{winner.roc_auc_ci_low:.3f}–{winner.roc_auc_ci_high:.3f}).
Detection increases with deliberate exposure, but ranking performance does not
guarantee useful low-false-positive operation. Formatting changes shift calibrated
thresholds substantially. These findings concern simulated fine-tuning membership,
not evidence that the original model was pretrained on GSM8K.

## 1. Research questions and scope

1. Can five probability-based detector families separate deliberately exposed
   examples from same-distribution controls?
2. How does detection change with the number of fine-tuning epochs?
3. How do K, text length, and the scored text component affect detection?
4. Do scores and frozen thresholds survive a limited formatting change?

The outcome is membership in the deliberate fine-tuning set. We do not measure
GSM8K solution accuracy, score inflation, or difficulty-preserving benchmark
rewrites. DistilGPT2 is selected for affordable local experimentation, not strong
mathematical reasoning. No factual claim is made about its original training
membership for any particular GSM8K example.

## 2. Data and leakage controls

GSM8K has 7,473 training and 1,319 test observations, with question and answer
fields. The inspected test split has no missing values or duplicate questions.
We preserve the initial notebook's Pandas `sample(n=600, random_state=42)` order:
the first 300 are assigned members, the other 300 controls. Both groups therefore
come from the same source distribution rather than different publication periods.
The official GSM8K training set is inspected but is not used in fine-tuning.

An independent RNG at seed 43 assigns 100 members and 100 controls to detector
calibration. The remaining 200 members and 200 controls form final evaluation.
IDs, SHA-256 text hashes, labels and detector partitions are exported in
`results/main/split_manifest.csv`; raw dataset files are excluded from Git.

All 300 assigned members, including the 200 detector-evaluation members, are
intentionally trained on. This is necessary to define positive membership labels;
the held-out boundary is between detector calibration and detector evaluation,
not between LM training and positive evaluation examples. No control is used in
fine-tuning. Tests assert split uniqueness, counts, and training membership.
Semantic near-duplicate clustering was not performed; superficially different
arithmetic templates can still share content.

K is selected independently per checkpoint and text view by calibration ROC-AUC
from {{10, 20, 30, 50}}; exact ties favor smaller K. Scores always point toward
membership, with no orientation chosen from evaluation outcomes. A classification
threshold maximizes calibration F1; exact ties favor the higher threshold.
Training settings and the epoch-5/full-text primary endpoint are fixed before
the main run. All checkpoint results are reported rather than choosing an epoch
using final evaluation labels. K and length analyses of held-out data are
descriptive, not additional tuning steps.

## 3. Methods

Let `l_t = log p(x_t | x_<t)` for the T predicted tokens. The first token is
unscored; padding is excluded from all scores and the training loss.

| Detector | Membership-positive score |
| --- | --- |
| NLL / perplexity | `mean(l_t)`; `PPL = exp(-mean(l_t))` is also saved |
| Min-K% Prob | Mean of the lowest `max(1, floor(K*T/100))` observed log probabilities |
| Min-K%++ | Mean of the lowest K% of `(l_t - mu_t) / sqrt(var_t)` |
| Reference | `NLL_original - NLL_target` for the same text |
| Zlib | `mean(l_t) / compressed_UTF8_bytes` |

For Min-K%++, `mu_t = sum_v p_t(v) log p_t(v)` and
`var_t = sum_v p_t(v) log(p_t(v))**2 - mu_t**2`, over the complete vocabulary.
Variance is floored at 1e-8 for numerical stability. Standardization precedes
the lowest-K selection. Float32 moments are computed in position chunks to limit
temporary memory. This detector requires full logits/probabilities; a text-only
API or top-k log-probability API is insufficient for the exact method.

The reference is the exact untouched starting model, a privileged before/after
baseline. It isolates change after exposure but is not a generally available
black-box detector. At epoch 0 its scores are identically zero, so ROC-AUC and AP
are exactly 0.5. Zlib follows the author implementation's mean-NLL convention,
which can have strong length dependence; it is not a normalized total codelength.

Full text uses `Question: <question>\\nAnswer: <answer>`. Question-only and
answer-only views score each field as a standalone sequence, without template
prefixes. Answer-only is not conditional answer likelihood given the question.
Model training always uses full text, so view differences also involve a context
and formatting shift. A 512-token right-truncation cap is applied consistently;
none of the 600 original full texts or their scored views was truncated.

## 4. Training, implementation and reproducibility

DistilGPT2 revision `2290a62682d06624634c1f46a6ad5be0f47f38aa` and GSM8K revision
`740312add88f781978c0658806c59bc2815b9866` are pinned. Full-parameter causal LM
fine-tuning uses float32, AdamW (learning rate 5e-5, weight decay 0.01), batch 4,
gradient accumulation 4, clipping norm 1.0, and five epochs. Gradients are weighted
by actual token counts within an accumulation group, including the final partial
group. There are 19 optimizer updates and 48,160 predicted training tokens per epoch.
Dropout/order seeds are fixed per epoch, enabling reproducible epoch-boundary resume
on a fixed backend. Backend determinism is not guaranteed across hardware.

The actual run used Apple MPS, Python 3.12.2, PyTorch 2.15.0, and Transformers
5.27.0. Training took {completion['training_seconds']:.1f} seconds; the main invocation
after model loading took {completion['invocation_seconds']:.1f} seconds, including
baseline/checkpoint scoring and checkpoint I/O but excluding later bootstrap,
formatting, figure, and notebook generation. These are measurements from this
machine, not general runtime guarantees.

{markdown(history[['epoch','training_nll','seconds','optimizer_steps']])}

A 20-example smoke test completed first. Eight automated tests cover moment
formulas, K selection, score direction, split reproducibility, control exclusion,
next-token shifting/padding, constant-reference behavior, and the inability of
evaluation labels to change detector settings. Scores are saved after each batch,
and the latest training state after each epoch. Exact commands are in README.md.
Only measured scores, aggregate tables and figures enter Git; local weights and
raw dataset caches do not.

## 5. Evaluation protocol

We report ROC-AUC, average precision (AP), precision, recall, F1, and TPR at
empirical evaluation FPR <= 5%. Precision/recall/F1 use a fixed calibration-derived
threshold. AP's reference prevalence is 50%; precision would change at other
membership prevalences. The ROC-based TPR@5% is a descriptive curve statistic,
not a threshold chosen for deployment. We separately report TPR and FPR at a
threshold chosen using calibration negatives only for the FPR constraint and
calibration positives to maximize feasible TPR.

95% percentile intervals use 1,000 stratified bootstrap resamples of the 400
evaluation examples, with calibration and fitted models held fixed. This preserves
200 members/200 controls in each draw. Intervals do not include randomness in
membership allocation, training, calibration, or K selection. At 200 evaluation
controls, empirical FPR has resolution 0.5 percentage points. At 100 calibration
controls, the 5% constraint represents only five examples and is noisy. Paired
comparisons resample the same IDs for both scores. Multiple exploratory comparisons
are not multiplicity-corrected; intervals are not universal significance claims.

## 6. Actual results

### Primary endpoint: epoch 5, original full text

{markdown(table)}

![ROC and precision–recall curves](figures/roc_pr.png)

Min-K% has the largest point-estimate full-text AUC in this run. Its calibrated K
is 10%; Min-K%++ selects 50%. The paired AUC difference (Min-K% minus Min-K%++) is
{pp_difference.delta_auc:.3f}, CI [{pp_difference.ci_low:.3f}, {pp_difference.ci_high:.3f}].
{difference_interpretation}
Min-K%++ has higher empirical TPR@5% FPR than Min-K%, illustrating that global
ranking and the low-FPR operating region can favor different methods.

![Method comparison](figures/method_comparison.png)

### Exposure trajectory

{markdown(epochs)}

At epoch 0, assigned future-member labels are near chance for reference-free
scores, as expected from random assignment. After exposure, separation strengthens.
This supports a deliberate-training effect in this controlled setup, but does
not identify pre-existing contamination or establish effects across random seeds.

![Epoch effects](figures/epoch_effect.png)

### Calibration transfer to held-out examples

{markdown(low_fpr)}

Calibration FPR <= 5% does not ensure evaluation FPR <= 5%. For example, the
original full-text Min-K% threshold gives evaluation FPR 5.5%, while the zlib
threshold gives 7.0%. The evaluation ROC metric and these deployable thresholds
must not be conflated.

### Text component, K, and length

{markdown(views)}

Question-only reference scoring reaches AUC 0.927, while answer-only detectors
are weaker. This is a secondary view comparison, not a new selected primary
endpoint. It may reflect differences in repeated arithmetic templates, reference
normalization, and context; this run does not isolate a causal mechanism.

![Text views](figures/text_views.png)

![Sensitivity to K](figures/k_sensitivity.png)

Length strata use calibration-token-count tertiles and are evaluated only on
held-out originals. Group sizes and AUCs are in `length_analysis.csv`. These are
descriptive subgroups with smaller sample sizes, not independently powered tests.
Zlib's length-dependent normalization warrants caution.

![Length sensitivity](figures/length_effect.png)

### Limited formatting robustness

We collapse whitespace and change only `Question:`/`Answer:` labels to
`Problem:`/`Solution:`. The question, numerical values, reasoning and final answer
are otherwise retained. Both member and control examples undergo the same change.
Both target and reference models score the changed text. Original calibration
K and thresholds remain frozen; no transformed example is used to recalibrate.
This is a formatting stress test, not paraphrasing or translation.

{markdown(robustness)}

Min-K% AUC falls from 0.833 to 0.769 and its fixed-threshold F1 from 0.788 to
0.446. Reference AUC increases from 0.795 to 0.835, yet the original low-FPR
threshold detects very few transformed members. Therefore rank robustness and
threshold portability are different properties.

{markdown(comparisons)}

![Formatting robustness](figures/format_robustness.png)

## 7. Limitations and incomplete directions

- One small model, one dataset, one random assignment, one training run. Bootstrap
  CIs do not substitute for independent training seeds or model families.
- Fine-tuning 300 examples repeatedly differs from web-scale pretraining exposure;
  easy detection here does not validate real pretraining membership inference.
- Ground truth means deliberate additional exposure. Controls are not certified
  absent from original model pretraining or from semantically related material.
- No paraphrase, translation, task-type comparison, n-gram corpus audit, matched
  independently trained reference, shadow model, or downstream accuracy study was
  completed. These are future work, not claimed experimental results.
- Formatting transformations preserve textual mathematical content, but no
  independent difficulty assessment was conducted; they do not establish
  robustness to semantic rewrites.
- No near-duplicate clustering or multi-seed confidence interval is provided.
- Full logits are available locally; exact Min-K%++ may be infeasible through
  commercial interfaces returning only generated text or a few token probabilities.

## 8. Practical checklist for benchmark authors

1. Record dataset provenance, release dates, revisions, and canonical example IDs.
2. Separate detector calibration from final evaluation; freeze K, score direction,
   and operational thresholds before inspecting final labels.
3. Compare same-source controls and audit semantic duplicates, text length,
   formatting, and publication-time differences.
4. Report ROC-AUC and AP alongside low-FPR sensitivity and the actual held-out FPR
   at a calibration-derived threshold; include prevalence and confidence intervals.
5. Validate threshold transfer after formatting changes. For semantic rewrites,
   additionally verify mathematical equivalence and difficulty independently.
6. Distinguish a detector flag from proof of training membership. Seek corroboration
   through training provenance, controlled exposure, or other independent evidence.
7. Release exact splits, code, seeds, score tables, environment versions, and a
   submission commit/tag while excluding credentials and restricted/large assets.

## 9. Contributions and provenance

This is a single-author project by **Shelepov German**. The author supplied the
research brief, local environment, downloaded GSM8K, and the initial executed
notebook with inspection and 600-example sampling. AI assistance was used to
implement and test the pipeline, run the local experiment, and draft analysis and
documentation. No additional human team contributions are claimed. The author
should review the code, conclusions, and applicable course rules before submission.

## References

- Shi et al. (2024). [Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789).
- Zhang et al. (2025). [Min-K%++: Improved Baseline for Detecting Pre-Training Data from Large Language Models](https://arxiv.org/abs/2404.02936).
- Duan et al. (2024). [Do Membership Inference Attacks Work on Large Language Models?](https://arxiv.org/abs/2402.07841).
- [DistilGPT2](https://huggingface.co/distilbert/distilgpt2), [GSM8K](https://huggingface.co/datasets/openai/gsm8k).
- See [SOURCES.md](SOURCES.md) for formulas, original implementations, and licenses.
'''
    (ROOT / 'report.md').write_text(report)
    print('Wrote report.md and paired_comparisons.csv')


if __name__ == '__main__':
    build()
