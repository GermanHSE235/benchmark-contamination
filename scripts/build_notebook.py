"""Preserve the initial exploratory cells and append the completed study."""
import copy
import sys
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / '.local/original/Project.ipynb'
if source.exists():
    original = nbf.read(source, as_version=4).cells
else:
    original = [cell for cell in nbf.read(ROOT / 'Project.ipynb', as_version=4).cells
                if cell.metadata.get('original_exploration')]
cells = [nbf.v4.new_markdown_cell('''# Benchmark Contamination: Has the Model Already Seen the Test?

**Shelepov German · HSE DSBA · Project 13 · 11 December 2026**

This executed notebook preserves the original exploratory work and analyzes actual
DistilGPT2 measurements. The experiment trains on 300 of 600 sampled GSM8K examples;
200 examples calibrate detectors and 400 evaluate them. The primary endpoint is
epoch 5, original full text. See `report.md` for the complete discussion.

By default this notebook loads saved experimental outputs. Training is performed
by the reproducible CLI commands shown below, not silently repeated on every
notebook execution. No synthetic scores are used.'''),
nbf.v4.new_code_cell('''from pathlib import Path
import sys
ROOT = Path.cwd()
assert (ROOT / 'src').is_dir(), 'Run this notebook from the repository root.'
from src.config import Config, choose_device
from src.data_preparation import load_gsm8k, make_split
import json
from IPython.display import display, Markdown, Image'''),
nbf.v4.new_markdown_cell('''## 1. Original exploration (retained)

The initial imports, data inspection, random sample, labels and text template
are retained. Dataset loading uses a local-cache-aware helper. The original
notebook's exact file and saved outputs were preserved separately; the cells here
are rerun in sequence in the current Python 3 environment.''')]
for index, old_cell in enumerate(original):
    cell = copy.deepcopy(old_cell)
    cell.metadata['original_exploration'] = True
    if index == 3:
        cell.source = 'dataset = load_gsm8k()\n\nprint(dataset)'
    if index == 2:
        cell.source = '''SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = choose_device()
print("Device:", device)'''
    cells.append(cell)


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md('''## 2. Detector calibration and final evaluation

Membership and detector partitions answer different questions. All 300 members
are intentionally fine-tuned, but K and thresholds see only the 200 calibration
examples. The other 400 examples are used only for evaluation. Controls never enter
fine-tuning. K is selected by calibration AUC and thresholds by calibration F1.
The primary epoch and training hyperparameters were fixed before the main run.''')
code('''config = Config()
split = make_split(dataset, config)
manifest = pd.read_csv(ROOT / 'results/main/split_manifest.csv')
pd.testing.assert_frame_equal(split[manifest.columns], manifest)
assert split.text.tolist() == experiment_df.text.tolist()
assert split.label.tolist() == experiment_df.label.tolist()
train_ids = set(json.loads((ROOT / 'results/main/training_ids.json').read_text()))
assert train_ids == set(split.loc[split.label == 1, 'example_id'])
assert not train_ids.intersection(split.loc[split.label == 0, 'example_id'])
display(split.groupby(['partition', 'label']).size().rename('examples').to_frame())
print('No member/control overlap; saved sample exactly matches the initial notebook.')''')
md('''## 3. Methods and reproducible execution

All scores are membership-positive. NLL uses mean observed log-probability;
Min-K% averages its lowest K%; Min-K%++ standardizes each token using the complete
predictive vocabulary distribution before selecting its lowest K%.
Reference score is NLL(original) minus NLL(target). Zlib divides mean observed
log-probability by compressed UTF-8 bytes. See `SOURCES.md` for formulas and licenses.

```bash
python scripts/download_model.py
python -m unittest discover -s tests -v
python -u -m src.run_experiment --smoke --output results/smoke --fresh
python -u -m src.run_experiment --output results/main --fresh
python -u -m src.robustness
python -m src.evaluate --bootstrap 1000
python -m src.visualization
python scripts/build_report.py
```

The next cell checks completion and loads measured artifacts. This makes the
submitted notebook quick to inspect without retraining. The `--fresh` flag backs
up old measurements and weights when a full independent rerun is desired.''')
code('''results = ROOT / 'results/main'
completion = json.loads((results / 'completion.json').read_text())
assert completion['completed'] and completion['epochs'] == 5
environment = json.loads((results / 'environment.json').read_text())
display(environment)
display(pd.read_json(results / 'training_history.json'))
metrics = pd.read_csv(results / 'metrics.csv')
scores = pd.concat([pd.read_csv(results / f'scores_epoch_{epoch}.csv')
                    for epoch in [0, 1, 3, 5]], ignore_index=True)
assert set(scores.epoch) == {0, 1, 3, 5}
assert metrics.bootstrap_samples.eq(1000).all()
display(scores.groupby(['epoch', 'mode', 'variant']).agg(
    examples=('example_id', 'size'), truncated=('truncated', 'sum'),
    mean_predicted_tokens=('n_tokens', 'mean')))
print('Training seconds:', round(completion['training_seconds'], 2))''')
md('''## 4. Primary results: epoch 5, original full text

Precision, recall, and F1 use fixed calibration thresholds. ROC-based TPR@5% FPR
is descriptive; the separate calibrated operating point reports its actual
evaluation FPR. Bootstrap intervals use 1,000 stratified example resamples with
calibration fixed. They do not include training-seed or threshold-selection
uncertainty. Precision and AP here assume 50% member prevalence.''')
code('''main = metrics[(metrics.epoch == 5) & (metrics['mode'] == 'full') &
               (metrics.variant == 'original')]
display(main[['method', 'score_column', 'roc_auc', 'roc_auc_ci_low', 'roc_auc_ci_high',
              'average_precision', 'precision', 'recall', 'f1', 'tpr_at_5pct_fpr',
              'calibrated_low_fpr_tpr', 'calibrated_low_fpr_fpr']].round(4))''')
for title, image in [('ROC and precision–recall curves','roc_pr'),
                     ('Method comparison with confidence intervals','method_comparison'),
                     ('Held-out score distributions','score_distributions')]:
    md('### ' + title)
    code(f"display(Image(filename=str(ROOT / 'figures/{image}.png')))" )
md('''## 5. Effect of exposure

All checkpoints are shown; the final epoch was not selected using evaluation
performance. At epoch 0 the before/after reference is exactly constant and thus
has AUC 0.5. Other baseline fluctuations reflect the one random assignment.''')
code('''display(metrics[(metrics['mode'] == 'full') & (metrics.variant == 'original')].pivot(
    index='method', columns='epoch', values='roc_auc').round(4))
display(Image(filename=str(ROOT / 'figures/epoch_effect.png')))''')
md('''## 6. K, text views, and length

Each K curve is descriptive; selected K comes only from calibration. Question and
answer views are standalone sequences. Training always uses full text, so answer
scoring is not conditional on the question. Length-bin boundaries are calibration
tertiles; subgroup estimates are exploratory.''')
for name in ['k_sensitivity','text_views','length_effect']:
    code(f"display(Image(filename=str(ROOT / 'figures/{name}.png')))" )
code('''display(pd.read_csv(results / 'length_analysis.csv').query("epoch == 5 and mode == 'full'"))''')
md('''## 7. Formatting robustness

Collapse whitespace and replace only Question/Answer labels with Problem/Solution.
The same mathematical content is scored by both models. Original K and thresholds
are frozen. This tests formatting, not semantic paraphrases or translation.
Ranking and fixed-threshold performance can move differently.''')
code('''display(metrics[(metrics.epoch == 5) & (metrics['mode'] == 'full')][
    ['method','variant','roc_auc','f1','calibrated_low_fpr_tpr','calibrated_low_fpr_fpr']].round(4))
display(Image(filename=str(ROOT / 'figures/format_robustness.png')))
display(pd.read_csv(results / 'paired_comparisons.csv').round(4))''')
md('''## 8. Example-level audit

Two member and two control examples are selected by smallest ID, not detector
performance. Only short question excerpts are displayed; raw data files are not
committed. A detector score is not a membership probability.''')
code('''evaluation = scores[(scores.epoch == 5) & (scores['mode'] == 'full') &
                    (scores.variant == 'original') & (scores.partition == 'evaluation')]
examples = evaluation.sort_values('example_id').groupby('label').head(2).merge(
    split[['example_id', 'question']], on='example_id', validate='one_to_one')
examples['question_excerpt'] = examples.question.str.slice(0, 130) + '…'
display(examples[['example_id','label','question_excerpt','neg_nll','mink_10','minkpp_50','reference']])''')
md('''## 9. Conclusions and limitations

- Deliberate exposure makes membership increasingly detectable in this controlled
  run. Min-K% has the highest full-text AUC point estimate after 5 epochs.
- Min-K%++ need not dominate Min-K% on this model/data regime. Paired CIs are
  reported; one run does not establish a general ranking of methods.
- Question-only reference scores are strong but rely on access to the exact
  pre-exposure model. This advantage must be disclosed.
- Formatting changes can damage threshold transfer even if AUC remains useful.
- This study does not demonstrate original pretraining contamination, benchmark
  accuracy inflation, paraphrase robustness, or translation robustness.
- One seed, one small model, and unclustered semantic duplicates limit inference.

**Practical recommendations:** retain provenance; calibrate independently; use
same-source controls; audit length and formatting; report actual operating FPR,
prevalence and confidence intervals; validate rewritten-item difficulty separately.

**Contributions:** Shelepov German is the sole author. The initial notebook and
project brief were supplied by the author. AI assistance supported implementation,
testing, experimentation and drafting; no other human contributions are claimed.

**Sources:** [Shi et al.](https://arxiv.org/abs/2310.16789),
[Zhang et al.](https://arxiv.org/abs/2404.02936),
[Duan et al.](https://arxiv.org/abs/2402.07841). Full attribution is in `SOURCES.md`.''')
notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata.kernelspec = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
notebook.metadata.language_info = {'name': 'python', 'version': sys.version.split()[0]}
nbf.write(notebook, ROOT / 'Project.ipynb')
print(f'Built notebook with {len(cells)} cells')
