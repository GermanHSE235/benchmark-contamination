# Benchmark Contamination: Has the Model Already Seen the Test?

Shelepov German | HSE DSBA | Project 13

## About the project

This project studies how we can detect whether a language model has already seen examples from a benchmark. I use DistilGPT2 and deliberately fine-tune it on part of a benchmark, leaving the remaining examples as a control group.

The experiments cover two different NLP tasks:

- GSM8K: mathematical reasoning (600 examples).
- AG News: news classification (400 examples).

The project compares several contamination detection methods, studies how their performance changes after fine-tuning and paraphrasing, and examines whether contamination improves actual task accuracy.

The experiments measure deliberate exposure during fine-tuning. They cannot establish whether an example was present in the original pretraining data.

Start with [Project.ipynb](Project.ipynb), which contains the main analysis, code, tables and plots. The notebook has been run locally and its outputs have been saved.

## Setup

The project was tested on macOS 15.7.7 with Apple Silicon, Python 3.12.2, PyTorch 2.15.0 and Transformers 5.27.0. It supports CPU, CUDA and MPS. Use `--device cpu` where supported if GPU acceleration is unavailable.

The required libraries and their versions are listed in [requirements.txt](requirements.txt).

From the repository root, create a Python environment and install the dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the models and prepare the datasets:

```bash
python scripts/download_model.py
python scripts/prepare_extension.py
python -m src.data_preparation
```

These commands download the recorded versions of DistilGPT2, MiniLM, AG News and GSM8K. Internet access is required for the initial downloads. The DistilGPT2 weights require approximately 350 MB per copy, and training checkpoints require additional disk space.

Downloaded data and model weights are stored locally and are not included in the repository.

Run the automated tests:

```bash
python -m unittest discover -s tests -v
```

All 21 tests also passed when run locally with `pytest`.

## Reproduce the analysis

There are two ways to reproduce the project. The first uses the saved experimental results and does not require training the models again. The second runs the full experiment from the beginning.

### Using saved results

After installing the dependencies, run:

```bash
python -m src.extension_analysis --bootstrap 1000
python -m src.repeat_training --analyze-only
python -m src.extension_figures
```

These commands recalculate the extension statistics and figures without loading model weights.

After downloading the models and preparing the datasets, run the existing notebook:

```bash
python scripts/execute_notebook.py
python -m unittest discover -s tests -v
python scripts/validate_extension.py
python scripts/audit_submission.py
```

The notebook loads the base model for token-probability calculations and uses saved results for the training and generation experiments.

If the notebook needs to be rebuilt from its source, run:

```bash
python scripts/build_notebook.py
python scripts/execute_notebook.py
```

The first command replaces `Project.ipynb` and clears its outputs. The second runs it in a fresh kernel and saves the completed notebook.

### Full experiment

Run the following commands from the repository root after installing the dependencies. Full reproduction takes longer because it includes model training and generation.

```bash
python scripts/download_model.py
python scripts/prepare_extension.py
python scripts/reset_extension.py
python -m src.data_preparation
python -u -m src.run_experiment --smoke --output results/smoke --fresh
python -u -m src.run_experiment --output results/main --fresh
python -u -m src.robustness
python -m src.evaluate --results results/main --bootstrap 1000
python -m src.visualization --results results/main --figures figures
python -u -m src.extension_experiment --stage train --smoke
python -u -m src.extension_experiment --stage train
python -u -m src.extension_experiment --stage corpus
python -u -m src.extension_experiment --stage measure --dataset gsm8k --smoke
python -u -m src.extension_experiment --stage measure
python -u -m src.repeat_training
python -m src.extension_analysis --bootstrap 1000
python -m src.extension_figures
python scripts/build_notebook.py
python scripts/execute_notebook.py
python -m unittest discover -s tests -v
python scripts/validate_extension.py --allow-new-baseline
python scripts/audit_submission.py
```

The reset script backs up previous extension results and trained weights in `.local/backups/`. It keeps the downloaded inputs and recorded asset versions.

The `--allow-new-baseline` option allows validation of newly generated results. When checking the original submitted results, run validation without this option.

The same data splits, model versions and training settings should be used for reproduction. Small numerical differences may occur on different hardware.

### Resume an interrupted run

When resuming training, omit `--fresh` and do not run `reset_extension.py`. Training checkpoints are saved after each epoch. If training stops during an epoch, that epoch is repeated with the same seed.

Completed scoring files can also be reused. Their `.meta.json` files record the input and configuration fingerprints, including weight hashes for model-based measurements. This prevents mixing results from different experiments.

AG News and repeated-seed checkpoints are stored separately from `.local/main`. Epoch-0 scores are shared across training seeds because the initial model and examples are identical.

### Test a new text

After the main GSM8K experiment has produced its final checkpoint, save the input text in `example.txt` and run:

```bash
python -m src.infer --text-file example.txt --target .local/main/final_model
```

Detector scores are not membership probabilities. Thresholds calibrated on one dataset may not work well on another.

## Experimental design

Each dataset is divided into members and controls. Members are used for deliberate fine-tuning; controls are not. Both groups are further divided into calibration and evaluation sets for the detectors.

| Dataset | Members | Controls | Calibration | Evaluation |
|---|---:|---:|---:|---:|
| GSM8K | 300 | 300 | 200 | 400 |
| AG News | 200 | 200 | 160 | 240 |

GSM8K uses 600 examples from the original 1,319-example test set. AG News uses 100 examples from each of its four classes after removing normalized text duplicates. Within each AG News class, there are 50 members and 50 controls, with 20 from each group used for calibration and 30 for evaluation.

All assigned members, including those in the detector evaluation set, are intentionally used for language-model fine-tuning. The calibration and evaluation sets are separate for detector fitting and testing, not for language-model training.

The data splits are implemented in `src/data_preparation.py` and `src/extension_data.py`. Example IDs and split files are saved with the results. The assignment seed is always 42. The training seeds are 42, 123 and 2026.

### Training settings

| Parameter | Value |
|---|---|
| Model | DistilGPT2 |
| Epochs | 5 |
| Checkpoints evaluated | 0, 1, 3, 5 epochs |
| Learning rate | 5e-5 |
| Batch size | 4 |
| Gradient accumulation | 4 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Precision | float32 |
| Maximum sequence length | 512 tokens |

The number of optimizer steps and predicted tokens is recorded. Training for the same number of epochs does not guarantee equal token exposure across datasets.

### Detection methods

The project compares negative log-likelihood (NLL), perplexity, Min-K% Prob, Min-K%++, reference-model scores, zlib-normalized scores and conditional answer likelihood.

It also includes:

- N-gram overlap, Jaccard similarity and semantic similarity using MiniLM.
- Logistic regression ensembles with and without reference-model features.
- A length-only baseline.
- Output-only detection through prefix completion.

For individual Min-K detectors, K is selected from 10, 20, 30 and 50 percent using calibration ROC-AUC. Individual detection thresholds are selected by maximizing calibration F1.

The ensembles use calibration data for feature scaling and four-fold cross-validation over C values of 0.01, 0.1, 1 and 10. Thresholds are selected using out-of-fold predictions. The reference-free ensemble uses K = 20. The length baseline uses full-text and conditional answer token counts. Final evaluation labels are not used to fit or tune the detectors.

The reference model is the original DistilGPT2 before fine-tuning, not a separately trained matched model. Corpus-based methods have access to the known fine-tuning corpus. Exact matches with original member examples are therefore expected and should be considered separately from model-based detection.

### Paraphrasing and task accuracy

The GSM8K rewrite experiment uses a limited set of syntactic rules. Rewrites must preserve numbers and answers, have cosine similarity of at least 0.90 and a length ratio between 0.75 and 1.35. Accepted and rejected example IDs are recorded.

Original and rewritten examples are compared on the same IDs. Results with the original detection thresholds and with recalibrated thresholds are reported separately. These checks do not prove that the rewritten questions have exactly the same difficulty.

For output-only detection, 40 examples are selected from each membership and partition group using seed 2026. The first half of each token sequence is used as the prefix, and the next 20 tokens are used as the target. Generated text is evaluated using exact match, token F1 and edit similarity.

GSM8K task accuracy is evaluated on 127 accepted rewrite examples (73 members and 54 controls). The comparison includes the base model on original questions, the fine-tuned model on original questions and the fine-tuned model on rewritten questions. Greedy generation is limited to 128 new tokens.

AG News classification is evaluated on all 240 evaluation examples using conditional likelihood over four one-token class labels. The Sci/Tech label is represented by `Science`.

## Main results

The table shows evaluation ROC-AUC for training seed 42. Higher values indicate better separation of members and controls.

| Method | GSM8K | AG News |
|---|---:|---:|
| Min-K% Prob | 0.8333 | 0.9553 |
| Reference-free ensemble | 0.8145 | 0.9649 |
| Reference-based ensemble | 0.9159 | 0.9951 |

Corpus-based methods achieve an AUC of 1.0 on original texts because they can directly match examples against the known training corpus.

On the 127 paired GSM8K examples, Min-K% AUC decreases from 0.7395 to 0.6933 after rewriting. The change is -0.0462, with a 95% paired bootstrap confidence interval of approximately [-0.0974, 0.0015]. Since the interval includes zero, the decrease is not statistically conclusive.

Task accuracy on AG News changes as follows:

| Group | Base model | Fine-tuned model |
|---|---:|---:|
| Members | 57.5% | 90.8% |
| Controls | 50.8% | 86.7% |

Accuracy improves in both groups. The difference between their gains is -2.5 percentage points, with a 95% bootstrap confidence interval of [-16.7, 10.0] percentage points. This experiment does not show that members benefit more than controls.

GSM8K accuracy remains close to zero. DistilGPT2 struggles with the mathematical tasks, so this result cannot rule out contamination effects in stronger models.

### Statistical evaluation

The analysis uses 1,000 bootstrap resamples while keeping training and calibration fixed. Variation across the three training seeds is reported separately.

TPR at 1%, 5% and 10% FPR from the ROC curve is descriptive. Thresholds selected using calibration data are also evaluated on held-out examples. One false positive changes the evaluation FPR by 0.5 percentage points on GSM8K and approximately 0.83 on AG News; the rewritten subset has lower resolution.

The prevalence analysis uses Bayes' rule to estimate precision at different contamination rates, assuming that TPR and FPR remain stable.

## Repository structure

| Path | Description |
|---|---|
| `Project.ipynb` | Main notebook with code, results and plots |
| `src/` | Data preparation, training, detection and analysis |
| `scripts/` | Setup, execution and validation scripts |
| `tests/` | Automated tests |
| `results/main/`, `results/smoke/` | Original experimental results |
| `results/extension/` | Additional scores, metrics and experiment settings |
| `figures/` | Experimental plots, including `figures/extension/` |
| `requirements.txt` | Python dependencies |
| `SOURCES.md` | Scientific references, models, datasets and licenses |
| `EXECUTION_NOTES.md` | Details of experimental execution |
| `report.md` | Report from the original experiment |
| `presentation.md` | Presentation notes from the original experiment |
| `.local/` | Local datasets, weights, checkpoints and backups (not committed) |

The repository includes code, saved numerical results and figures. Raw datasets, model weights, virtual environments, caches and credentials should not be committed. The submission audit checks both tracked and untracked files without staging them.

## Sources and AI assistance

Scientific references and information about the models, dataset revisions and licenses are listed in [SOURCES.md](SOURCES.md). The AG News dataset card does not specify a license, so raw articles are not redistributed in this repository.

ChatGPT and Codex were used to assist with implementation, running experiments, debugging and documentation. I subsequently ran the notebook and all 21 automated tests locally.
