# Benchmark Contamination: Has the Model Already Seen the Test?

**Author:** Shelepov German · HSE Faculty of Computer Science · DSBA · Project 13.

A completed controlled study of DistilGPT2 on 600 GSM8K test examples: 300
deliberately exposed during fine-tuning and 300 unexposed controls. Five detector
families are evaluated before training and after 1, 3, and 5 epochs. The repository
contains genuine per-example measurements, an executed notebook, figures, and a
[research report](report.md). It does not claim to identify original pretraining
membership or to measure mathematical benchmark accuracy.

## Quick inspection

- Open [Project.ipynb](Project.ipynb): all cells have saved execution outputs.
- Read [report.md](report.md) for formulas, actual results, limitations, and recommendations.
- See [results/main/metrics.csv](results/main/metrics.csv) for held-out metrics and 95% CIs.
- See [SOURCES.md](SOURCES.md) for citations and verified licenses.
- See [presentation.md](presentation.md) for a 12-minute defense outline.

The original 600-example sample, membership allocation, exploratory code, and
formatting were retained from the initial notebook. Its exact original file and
outputs are preserved locally under `.local/original/`, excluded from Git.

## Setup

Tested with Python 3.12.2 on Apple Silicon, macOS 15.7.7, PyTorch 2.15.0,
Transformers 5.27.0. Exact tested top-level dependencies are pinned.

```bash
git clone https://github.com/GermanHSE235/benchmark-contamination.git
cd benchmark-contamination
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

All commands below are run from the repository root. Internet access is needed
only for the initial model/dataset download. The pipeline automatically selects
CUDA, then MPS, then CPU. Pass `--device cpu` to the experimental commands to force
CPU. Unsupported individual MPS operators may fall back to CPU via
`PYTORCH_ENABLE_MPS_FALLBACK=1`; an unavailable MPS device selects CPU automatically.
MPS execution in a restricted application sandbox may require host permission.

## Reproduce the complete experiment

```bash
python scripts/download_model.py
python -m unittest discover -s tests -v
python -m src.data_preparation
python -u -m src.run_experiment --smoke --output results/smoke --fresh
python -u -m src.run_experiment --output results/main --fresh
python -u -m src.robustness
python -m src.evaluate --results results/main --bootstrap 1000
python -m src.visualization --results results/main --figures figures
python scripts/build_report.py
python scripts/execute_notebook.py
```

`--fresh` moves existing results and checkpoints to `.local/backups/` and retrains
from scratch. Omit it to resume an interrupted run. A clone without local weights
can still regenerate the analysis from the committed scores: run the last four
commands; no model is loaded. Weights and datasets remain local and ignored.

The main experiment uses batch size 4, gradient accumulation 4, AdamW with
learning rate 5e-5, weight decay 0.01, gradient clipping 1.0, and a 512-token cap.
It uses float32, full-parameter fine-tuning and 19 optimizer updates per epoch.
Seeds and model/dataset revisions are in `results/main/config.json`.
Backend-dependent floating-point differences may prevent bitwise reproduction.

## Splits and leakage prevention

`src/data_preparation.py` preserves the initial notebook's Pandas sample at seed
42. It assigns the first 300 selected examples as members and the rest as controls.
An independent RNG (seed 43) selects 100 examples per class for calibration; the
remaining 200 per class are held out for detector evaluation. The exported split
manifest stores IDs, labels, partitions, and hashes, but no raw texts.

All 300 assigned members, including the detector evaluation members, are
intentionally trained on: that is the membership inference target. Controls never
enter fine-tuning. K is selected from 10/20/30/50 using calibration ROC-AUC;
thresholds maximize calibration F1. Epoch 5 and full text are the predefined main
endpoint. Evaluation metrics are not used to select training hyperparameters,
epochs, K, or thresholds. Formatting variants inherit original-text calibration.

The reported `tpr_at_5pct_fpr` is the maximum evaluation ROC TPR at FPR <= 0.05,
a descriptive ROC metric. `calibrated_low_fpr_tpr` and `calibrated_low_fpr_fpr`
report deployment-style performance at a threshold selected on calibration only.
1000 stratified bootstraps resample evaluation examples with calibration fixed;
intervals exclude training-seed and threshold-selection uncertainty.

## Resume and local artifacts

Each completed score batch is appended to a JSONL file; completed checkpoint
tables and metrics are saved immediately. The latest model and optimizer are
saved after every epoch in `.local/main/resume.pt`. Re-running the main command
resumes at the last saved epoch and fills missing scores. A crash within an epoch
repeats that epoch. Only the latest training state and final weights are retained;
earlier epoch measurements remain available. Interrupted formatting runs can be
repeated and reuse a completed reference table.

Never reuse the same result/checkpoint folders with a changed configuration.
Use the standard `results/main` and `results/smoke` output folders; checkpoint
folders are fixed to `.local/main` and `.local/smoke` respectively.

## Score your own text

After completing training, put the text in a UTF-8 file:

```bash
python -m src.infer --text-file example.txt --target .local/main/final_model
```

Scores are not probabilities of membership. Do not apply GSM8K-calibrated
thresholds to unrelated domains without validation.

## Submission

No raw datasets, environments, credentials, or model weights are tracked.
The submitted version is identified by the Git tag `submission-v1`:

```bash
git rev-parse submission-v1
git status --short
```

The intended repository is public, so instructor access does not require separate
invitations. This is a single-author project; no other human contributions are
claimed. AI assistance was used for implementation, debugging, and drafting;
the author must review and be able to explain the submitted work.
