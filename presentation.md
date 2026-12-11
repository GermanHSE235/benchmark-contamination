# 12-minute defense: speaking plan

**Presenter:** Shelepov German. **Format:** ten sections, 12 minutes total.
This is a speaking outline with figure references, not an exported slide deck.
Use the figures at readable size; the notebook/report contain the detailed tables.

## 1. Research question — 0:00–0:45

**Visual:** project title and one sentence: “Can token probabilities reveal deliberate benchmark exposure?”

Models can appear stronger on an evaluation benchmark if training has already
exposed them to its examples. However, a suspiciously probable example is not
automatically proof of contamination. It could simply be easy or common.
My project asks a narrower, testable question: after I deliberately fine-tune a
small language model on selected benchmark examples, which probability-based
detectors identify those examples? I study controlled additional exposure rather
than claiming to recover the model's unknown original training data.

## 2. Controlled experimental design — 0:45–2:00

**Visual:** 600 GSM8K tasks → 300 members + 300 controls; each class → 100 calibration + 200 evaluation.

I use DistilGPT2 and preserve the original notebook's random sample of 600 GSM8K
test questions, with seed 42. The first 300 are deliberately exposed and the other
300 are controls from the same dataset. Using the same source reduces the danger
that a detector recognizes different domains rather than membership.

There are two distinct splits. The model trains on all 300 members. Separately,
the detector calibrates on 100 members and 100 controls, and is evaluated on the
other 400 examples. The positive evaluation examples must be in model training:
that is what makes them positive members. The leakage boundary concerns detector
tuning, and no control enters model training. IDs, hashes and assertions make this
design auditable.

## 3. Five detector families — 2:00–3:30

**Visual:** five scoring formulas from report section 3.

The first baseline is negative mean NLL: examples with higher average token
probability appear more member-like. Perplexity produces the same ordering after
reversing its direction. Min-K% concentrates on the least probable tokens, which
may reveal unfamiliar parts hidden by a high average probability.

Min-K%++ accounts for the model's uncertainty at each context. I compute the mean
and variance of log-probabilities over the full vocabulary, standardize the
observed token's log-probability, then average the lowest standardized values.
The order matters: standardize first, select second.

The reference score measures how much NLL decreases relative to the untouched
starting model. This is a powerful but privileged baseline: real audits may not
have the exact before-exposure model. Finally, zlib divides the likelihood score
by compressed text length. All scores use the same direction: larger means more
member-like. K is selected only on calibration data from 10, 20, 30 and 50 percent.

## 4. Training and evaluation — 3:30–4:30

**Visual:** configuration and checkpoint timeline 0 → 1 → 3 → 5.

I fine-tune all model parameters using AdamW at learning rate 5e-5, batch size four
and four accumulation steps. The experiment uses Apple MPS and float32. A smoke
test and correctness tests precede the main run. Results are saved at epochs zero,
one, three and five, so intermediate findings survive interruptions.

The primary endpoint is predefined as epoch five on full question-answer text.
I report ROC-AUC, average precision, precision, recall, F1 and low-FPR detection.
Thresholds maximize calibration F1. Confidence intervals use 1,000 stratified
resamples of held-out examples. They quantify example uncertainty conditional on
this run, not uncertainty across training seeds.

## 5. Main result — 4:30–6:00

**Visual:** `figures/method_comparison.png`, then `figures/roc_pr.png`.

After five epochs, Min-K% has full-text AUC 0.833, with a 95% interval of about
0.793 to 0.871. Min-K%++ reaches 0.813, reference 0.795, NLL 0.770 and zlib 0.659.
Thus deliberate exposure is detectable, but far from perfectly.

The method with the best overall ranking is not necessarily best in the low-FPR
region. Min-K%++ has TPR 0.320 at empirical FPR at most five percent; Min-K% has
0.260. Also, a threshold calibrated to five percent FPR does not guarantee that
rate on new examples: the Min-K% operational threshold yields 5.5 percent FPR here.
The paired Min-K% versus Min-K%++ interval is included in the report. I avoid
claiming a universal winner based on one model, dataset and training seed.

## 6. More exposure strengthens detection — 6:00–7:00

**Visual:** `figures/epoch_effect.png`.

Before fine-tuning, the assigned future-member labels are near chance. Min-K%
full-text AUC rises from 0.463 before training to 0.580 after one epoch, 0.728
after three, and 0.833 after five. This trajectory is consistent with the effect
of deliberate exposure. I report every predefined checkpoint instead of choosing
the most favorable epoch after inspecting the evaluation set.

The baseline model might still have seen related material during pretraining.
The experiment does not resolve that unknown: it isolates an additional,
controlled exposure event.

## 7. Text views and length — 7:00–8:15

**Visual:** `figures/text_views.png`; optionally `figures/length_effect.png`.

I score questions alone, answers alone and the full text. Question-only reference
scoring reaches AUC 0.927. Answer-only detection is weaker. However, this is a
secondary analysis and the reference has access to the exact original model.
The answer-only view is standalone, not an answer conditioned on its question.
View differences can therefore reflect both content and context changes.

I also examine K and calibration-defined length strata. These reveal sensitivity
but do not justify retuning on the held-out results. In particular, zlib
normalization introduces a direct dependence on compressed length, so length
matching and reporting are important for interpreting an apparent signal.

## 8. Formatting shifts thresholds — 8:15–9:45

**Visual:** `figures/format_robustness.png` and Min-K% F1: 0.788 → 0.446.

For a limited robustness test, I collapse whitespace and replace the labels
Question and Answer with Problem and Solution. Numerical values and mathematical
content are unchanged. Both groups are transformed, both models score the changed
text, and original K values and thresholds remain frozen.

Min-K% AUC drops from 0.833 to 0.769. More strikingly, its original-threshold F1
drops from 0.788 to 0.446. Reference AUC actually increases, yet its strict original
threshold finds few transformed members. A detector can retain a useful ranking
while its numerical score scale shifts. AUC alone therefore does not establish
threshold portability. This is formatting robustness, not a paraphrase or
translation experiment.

## 9. Limitations and practical recommendations — 9:45–11:15

**Visual:** three limitations and three recommendations.

The main limitations are one model, one seed and repeated fine-tuning on a small
set. This differs substantially from web-scale pretraining. Controls are not
certified absent from original pretraining, and semantic near-duplicates were not
clustered. The bootstrap does not include training or calibration variability.
I did not measure mathematical answer accuracy or benchmark score inflation.
Paraphrasing, translation and task-type comparisons remain future work.

For benchmark authors, I recommend preserving provenance and IDs, separating
calibration from final evaluation, and comparing controls from the same source.
Report prevalence, confidence intervals, low-FPR sensitivity and the actual
held-out FPR of the calibrated threshold. Test formatting transfer and verify the
equivalence and difficulty of any semantic rewrites separately. Most importantly,
treat a detector flag as evidence to investigate, not proof of training membership.

## 10. Contributions and reproducibility — 11:15–12:00

**Visual:** repository, executed notebook, report, saved score tables, submission tag.

This is a single-author project by Shelepov German. I supplied the initial
notebook, dataset preparation and project brief. AI assistance supported pipeline
implementation, debugging, experiment execution and documentation. No additional
human team contributions are claimed.

The deliverable contains deterministic splits, five implemented detector families,
a real controlled exposure experiment, checkpoint and robustness comparisons,
correctness tests and reproducible analysis. The notebook has saved outputs, and
raw datasets, weights and environments are excluded from Git. The submitted
version is identified by the submission-v1 tag. The principal conclusion is that
controlled exposure becomes detectable, while calibration portability remains a
separate practical challenge.

## Likely defense questions

- **Why train on positive evaluation examples?** Membership is the target label;
  the model must see positives. Detector tuning uses a separate calibration set.
- **Does this prove real contamination?** No. It measures deliberate additional
  fine-tuning exposure, not unknown original pretraining membership.
- **Why not use only perplexity?** It confounds memorization with intrinsic
  predictability. Tail-token and reference methods provide complementary controls.
- **Why can Min-K% outperform Min-K%++?** Published rankings need not transfer to
  a different model/data/training regime. This experiment alone cannot isolate why.
- **Is reference comparison fair?** It is a useful controlled upper-information
  baseline, explicitly labeled as privileged access.
- **Why is TPR@5% not a deployable threshold?** A ROC curve describes performance
  using evaluation labels; a deployed threshold must be fixed from calibration.
- **What is the next experiment?** Repeat membership assignment and training over
  several seeds, then independently validate semantic rewrites and difficulty.
