# Benchmark Contamination: Has the Model Already Seen the Test?

**German Shelepov | HSE University, Faculty of Computer Science | DSBA, NLP Project 13**

11 December 2026

## Abstract

This project investigates whether a language model reveals that it has already seen benchmark examples. DistilGPT2 was fine-tuned separately on selected examples from GSM8K and AG News, while examples from the same datasets served as controls. We compare token probability methods, corpus matching, logistic regression ensembles and a text-generation baseline. After five epochs, Min-K% reaches a ROC-AUC of 0.833 on GSM8K, and Min-K%++ reaches 0.967 on AG News. Ensembles with access to the original model perform better than individual methods on both datasets. Formatting changes and limited syntactic rewrites reduce the reliability of some detectors. Although AG News classification accuracy improves after fine-tuning, the improvement is not greater for members than for controls. The results show that deliberate exposure can be detected in this setting, but do not establish original pretraining membership or benchmark score inflation.

## 1. Introduction

Language models are trained on large collections of text that may include examples from public benchmarks. If a model has seen its test questions during training, benchmark scores may give an overly optimistic picture of its ability to generalize. Membership inference methods attempt to identify such examples using the model's probabilities or outputs [1–3].

The main question is whether deliberately introduced contamination can be detected under controlled conditions. We also examine how detection changes with training exposure, whether methods work equally well on two different tasks, how rewriting affects their scores, and whether exposure improves downstream task accuracy.

## 2. Data and experimental design

We use GSM8K for mathematical reasoning and AG News for four-class news classification. Both experiments start from the same pretrained DistilGPT2 model and use separate fine-tuning runs. Each selected example is assigned either to the member group, which is deliberately included in fine-tuning, or to the control group, which is excluded from it.

| Dataset | Members | Controls | Detector calibration | Detector evaluation |
|---|---:|---:|---:|---:|
| GSM8K | 300 | 300 | 200 | 400 |
| AG News | 200 | 200 | 160 | 240 |

Both detector partitions are balanced by membership. AG News also has 100 examples per topic, with normalized duplicates removed before sampling. The assignment seed is fixed at 42. The detector evaluation members are intentionally included in language-model training: their exposure defines the positive class. Detector calibration and evaluation are separate; no evaluation labels are used to select detector parameters or thresholds. Controls are not necessarily absent from the model's original pretraining data.

<!-- pagebreak -->

## 3. Methods

### 3.1 Model training

DistilGPT2 is fine-tuned for five epochs using AdamW, a learning rate of 5 × 10⁻⁵, weight decay of 0.01, batch size 4, gradient accumulation over four batches and gradient clipping at 1.0. The maximum sequence length is 512 tokens. Scores are measured at epochs 0, 1, 3 and 5. The main comparisons use training seed 42; additional runs with seeds 123 and 2026 measure variation in optimization while keeping the data split fixed.

### 3.2 Detection methods

Let ℓₜ = log P(xₜ | x₁, …, xₜ₋₁) be the log probability of an observed token. The first token and padding are excluded. All detection scores are oriented so that larger values suggest membership.

| Method | How the score is calculated |
|---|---|
| NLL / perplexity | NLL = −mean(ℓₜ); PPL = exp(NLL). The score is −NLL. |
| Min-K% Prob [1] | Average the lowest K% of observed token log probabilities (at least one token). |
| Min-K%++ [2] | Standardize each log probability, then average the lowest K% of standardized values. |
| Reference model | NLL of the original model minus NLL of the fine-tuned model. |
| Zlib | Divide negative NLL by the compressed byte length of the scored text. |
| Conditional likelihood | Score the answer tokens given the question, using their mean or sum. |

Min-K%++ uses zₜ = (ℓₜ − μₜ) / √max(σₜ², 10⁻⁸), where μₜ and σₜ² are the mean and variance of log probabilities under the model's full vocabulary distribution at that position. It therefore needs more information than an API returning only a few token probabilities.

We also compare 1- to 5-gram containment, unigram Jaccard similarity and cosine similarity between MiniLM embeddings. Each score is the maximum similarity to a document in the known fine-tuning corpus. These methods have access to the actual member texts, so they are not independent external detectors. The reference method similarly requires the original model. Logistic regression combines detection scores in two ensembles, one with and one without the original-model reference score. Neither ensemble uses known-corpus matching scores.

Finally, an output-only experiment gives the model the first half of a text and compares its greedy continuation with the next 20 original tokens. Exact match, token overlap and edit similarity are used as scores. This is a simplified reconstruction experiment inspired by Testset Slot Guessing [5].

### 3.3 Evaluation

We select K from {10, 20, 30, 50} by calibration ROC-AUC and choose classification thresholds by calibration F1. Ensemble scaling, regularization selection (four-fold cross-validation) and threshold selection also use calibration data only. The reference-free ensemble uses fixed K = 20 features. We report ROC-AUC, precision, recall, F1, average precision and low-FPR sensitivity. AUC measures ranking, whereas a fixed threshold determines actual classification decisions. Confidence intervals use 1,000 stratified bootstrap resamples of evaluation IDs; trained models and calibration settings are held fixed.

<!-- pagebreak -->

## 4. Detection results

### 4.1 Comparison across datasets

The table reports ROC-AUC after five epochs, using original texts and training seed 42. A score of 0.5 corresponds to chance-level ranking.

| Method | GSM8K | AG News |
|---|---:|---:|
| NLL | 0.770 | 0.953 |
| Min-K% Prob | 0.833 | 0.955 |
| Min-K%++ | 0.813 | 0.967 |
| Reference model | 0.795 | 0.975 |
| Zlib | 0.659 | 0.843 |
| Conditional mean likelihood | 0.679 | 0.553 |
| Length-only baseline | 0.469 | 0.479 |
| Ensemble without reference | 0.814 | 0.965 |
| Ensemble with reference | 0.916 | 0.995 |

Min-K% is the strongest individual reference-free method on GSM8K (95% CI: 0.793–0.871). Min-K%++ is strongest in the same category on AG News (95% CI: 0.943–0.986). The reference-free ensemble does not clearly improve on the best calibration-selected individual method. In contrast, adding reference scores increases AUC by 0.083 on GSM8K (paired 95% CI: 0.048–0.119) and 0.028 on AG News (0.010–0.050) relative to those individual comparators.

### 4.2 Effect of exposure and training seeds

![Detection performance by epoch](figures/extension/epoch_sensitivity.png)

*Figure 1. ROC-AUC at four checkpoints, training seed 42. Source: saved experimental results.*

Before fine-tuning, probability-based methods are close to chance on the randomly assigned labels. Detection improves as exposure increases. Across the three training seeds, final Min-K% AUC on GSM8K is 0.836 ± 0.003 (mean ± sample SD); Min-K%++ on AG News is 0.968 ± 0.002. These runs show stability to training seeds for the fixed assignment, not stability to different data splits.

AG News is easier to distinguish in these experiments, but the datasets differ in text length, task format and token exposure. The difference cannot be attributed to task type alone. Corpus matching achieves AUC 1.0 on original texts because member examples can match themselves. Output-only reconstruction is much weaker: final suffix overlap and edit scores give AUCs between 0.461 and 0.549 across both datasets. Exact suffix matching gives 0.5 on both.

<!-- pagebreak -->

## 5. Robustness and downstream performance

### 5.1 Formatting and syntactic rewrites

We first change whitespace and the Question/Answer labels on GSM8K. We then apply restricted syntactic rules that rewrite supported questions as instructions, inspired by work on rephrased benchmarks [4]. Rewrites must preserve numbers and answers, have MiniLM cosine similarity of at least 0.90 and a length ratio between 0.75 and 1.35. Only 190 of 600 examples pass the syntactic checks, including 127 evaluation examples (73 members and 54 controls). Comparisons use identical IDs before and after each change.

| GSM8K Min-K% experiment | Original AUC | Modified AUC | Change |
|---|---:|---:|---:|
| Formatting (400 examples) | 0.833 | 0.769 | −0.065 |
| Syntactic rewrite (127 examples) | 0.739 | 0.693 | −0.046 |

Formatting decreases AUC (paired 95% CI for the change: −0.098 to −0.036) and reduces F1 from 0.788 to 0.446 at the original threshold. The syntactic rewrite has a smaller, uncertain effect (95% CI: −0.097 to 0.002). We cannot claim a clear reduction for the latter. The lower original AUC on the rewritten subset also shows why the full sample is not a suitable comparison. Automatic checks do not prove equal mathematical difficulty; translation was not tested.

### 5.2 Does contamination increase benchmark accuracy?

Membership detection and task performance are different outcomes. For AG News, we choose among four labels by conditional likelihood. For GSM8K, we generate solutions greedily and extract numerical answers, with a 128-token generation limit.

| AG News accuracy | Members | Controls |
|---|---:|---:|
| Original model (epoch 0) | 57.5% | 50.8% |
| Fine-tuned model (epoch 5) | 90.8% | 86.7% |
| Fine-tuned, changed formatting | 76.7% | 66.7% |
| Gain, original text | +33.3 pp | +35.8 pp |

Both groups improve on original texts. The difference between their gains is −2.5 percentage points (95% CI: −16.7 to +10.0 pp), providing no clear evidence of a greater gain on members. Formatting lowers accuracy in both groups; this does not establish a change caused by contamination alone.

For GSM8K, accuracy on the 127 paired evaluation examples remains between 0% and 3.7% across all reported conditions. Every generation reaches the token limit. This floor effect and the difficulty of answer extraction prevent a reliable conclusion about mathematical accuracy inflation or the effect of rewriting on difficulty.

### 5.3 Practical false-positive rates

At the GSM8K Min-K% threshold selected to target a calibration FPR of at most 5%, the evaluation TPR is 27.5% and FPR is 5.5%. After formatting, the same threshold detects no members. At the ordinary F1-selected threshold, TPR is 90% and FPR is 38.5%; if only 1% of a real benchmark were contaminated, Bayes' rule gives expected precision of about 2.3%, assuming the same conditional rates. High AUC alone is therefore not sufficient for practical screening.

<!-- pagebreak -->

## 6. Discussion and limitations

The results depend on which information is available to the detector. Access to the original model helps, while matching a known training corpus is a much easier task. Neither result establishes the same accuracy for detecting arbitrary pretraining examples.

Only one causal language model and two datasets are tested. Repeated fine-tuning differs from large-scale pretraining, and all three seeds use the same membership assignment. Exact duplicate checks cannot rule out shared mathematical templates. Syntactic rewrites cover a selected subset and do not establish equal difficulty. One false positive changes FPR by 0.5 percentage points on GSM8K and 0.83 on AG News. Bootstrap intervals do not account for new training runs or assignments.

### Practical checklist for benchmark authors

1. Record dataset provenance, revisions and example IDs; check duplicates and related examples.
2. Use comparable members and controls, and keep detector calibration separate from evaluation.
3. Compare several detectors, state their access requirements and report low-FPR performance as well as AUC.
4. Check whether thresholds still work after text or formatting changes; validate rewritten task difficulty separately.
5. Estimate precision at realistic contamination rates. Treat detector flags as signals to investigate, not proof of exposure.
6. Release the code, splits, configurations and measured results so others can reproduce the analysis.

## 7. Conclusion

Deliberate benchmark exposure is detectable in DistilGPT2, with stronger results on AG News in this setup. Reference-based ensembles help; output-only reconstruction is weak. Rewriting can reduce detection quality or invalidate thresholds. No preferential accuracy gain for exposed examples was demonstrated. Detection and task performance should therefore be evaluated separately.

## Reproducibility and AI assistance

The repository contains code, split manifests, measurements, figures and reproduction instructions. ChatGPT and Codex assisted with implementation, experiments, debugging, analysis and documentation. The author ran the notebook and all 21 tests locally; full training was not independently repeated during this check.

## References

[1] Shi et al. (2024). Detecting Pretraining Data from Large Language Models. ICLR. https://arxiv.org/abs/2310.16789

[2] Zhang et al. (2025). Min-K%++: Improved Baseline for Detecting Pre-Training Data from Large Language Models. ICLR. https://arxiv.org/abs/2404.02936

[3] Duan et al. (2024). Do Membership Inference Attacks Work on Large Language Models? COLM. https://arxiv.org/abs/2402.07841

[4] Yang et al. (2023). Rethinking Benchmark and Contamination for Language Models with Rephrased Samples. https://arxiv.org/abs/2311.04850

[5] Deng et al. (2024). Investigating Data Contamination in Modern Benchmarks for Large Language Models. NAACL. https://aclanthology.org/2024.naacl-long.482/

See `SOURCES.md` for model and dataset links, licenses and revisions.
