"""Build the research notebook."""
from pathlib import Path
import nbformat as nbf
ROOT = Path(__file__).resolve().parents[1]
cells = []
def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))
def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

md('''# Benchmark Contamination: Has the Model Already Seen the Test?

**Shelepov German · HSE DSBA · Project 13**

We study deliberate fine-tuning exposure, not unknown membership in a model's
original pretraining corpus. The primary experiment preserves the original 600
GSM8K examples and DistilGPT2 checkpoints at epochs 0, 1, 3 and 5. A second,
independently fine-tuned DistilGPT2 uses 400 AG News articles. All results below
come from saved measurements or computations executed in this notebook.

The notebook performs data validation, token-level calculations, detector fitting,
paired statistical analysis and plotting directly. The longer training and
batched generation runs are reproducible through the commands in README.md.
Original measurements remain in `results/main`; extensions are in
`results/extension`. The original report and presentation predate this extension.

AI assistance was used to implement, execute and validate the extension. These
outputs do not establish that the author has independently reviewed every result.''')
code('''from pathlib import Path
from src.config import Config, LOCAL, choose_device, seed_everything
from collections import Counter
import gc
import json
import platform
import importlib.metadata
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Markdown
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, f1_score
from src.data_preparation import load_gsm8k, make_split
from src.extension_data import load_frame, load_ag_news, transform_frame
from src.extension_methods import conditional_encoding, conditional_scores, lexical_scores, fit_ensemble
from src.extension_methods import words
from src.extension_analysis import precision_at_prevalence
from src.run_experiment import load_model
from src.train import train_epoch
ROOT = Path.cwd()
RESULTS = ROOT / 'results/extension'
assert (ROOT / 'src').is_dir(), 'Start the notebook in the repository root.'
seed_everything(42)
device = choose_device()
sns.set_theme(style='whitegrid', palette='colorblind')
pd.set_option('display.max_columns', 16)
configuration = Config()
print('Device:', device, '| Python:', platform.python_version())''')
md('''## Environment and immutable inputs

Model and dataset revisions, seeds, token limits and decoding settings are recorded
with the measurements. The embedding model is used only for corpus matching and
automatic transformation screening. It is not a second causal language model.''')
code('''packages = ['torch', 'transformers', 'datasets', 'numpy', 'pandas', 'scikit-learn', 'nbformat', 'nbclient']
versions = pd.DataFrame({'package': packages, 'version': [importlib.metadata.version(p) for p in packages]})
display(versions)
assets = json.loads((RESULTS / 'assets.json').read_text())
display(pd.DataFrame(assets).T)
recorded_environment = json.loads((RESULTS / 'environment.json').read_text())
print('Recorded measurement device:', recorded_environment['device'])
print('CUDA available:', torch.cuda.is_available(), '| MPS available:', torch.backends.mps.is_available())
print('Primary model revision:', configuration.model_revision)
print('GSM8K revision:', configuration.dataset_revision)''')
md('''## Dataset loading, checks and experimental assignment

GSM8K keeps the original Pandas seed-42 sample and 300/300 membership allocation.
AG News removes normalized duplicate articles before class-balanced sampling.
For both datasets, membership labels define the deliberate training treatment;
calibration/evaluation labels define a separate detector split. All assigned
members are exposed, including members held out from detector calibration.
Controls never enter fine-tuning. Their original pretraining membership is unknown.''')
code('''gsm_source = load_gsm8k()
ag_source = load_ag_news()
gsm = make_split(gsm_source, configuration)
ag = load_frame('ag_news')
frames = {'gsm8k': gsm, 'ag_news': ag}
source_checks = pd.DataFrame([
    {'dataset': 'gsm8k', 'test_examples': len(gsm_source['test']),
     'missing': int(gsm_source['test'].to_pandas().isna().sum().sum()),
     'duplicates': int(gsm_source['test'].to_pandas().question.duplicated().sum())},
    {'dataset': 'ag_news', 'test_examples': len(ag_source),
     'missing': int(ag_source.isna().sum().sum()),
     'duplicates': int(ag_source.text.str.lower().str.replace(r'\\s+', ' ', regex=True).str.strip().duplicated().sum())}
])
display(source_checks)
assignment_counts = pd.concat({name: frame.groupby(['partition', 'label']).size() for name, frame in frames.items()})
display(assignment_counts.rename('examples').to_frame())
display(ag.groupby(['topic', 'label', 'partition']).size().unstack('partition'))''')
code('''for name, frame in frames.items():
    assert frame.example_id.is_unique and frame.text_sha256.is_unique
    assert not frame[['question', 'answer']].isna().any().any()
    calibration_ids = set(frame.loc[frame.partition == 'calibration', 'example_id'])
    evaluation_ids = set(frame.loc[frame.partition == 'evaluation', 'example_id'])
    assert calibration_ids.isdisjoint(evaluation_ids)
    folder = ROOT / 'results/main' if name == 'gsm8k' else RESULTS / name
    training_ids = set(json.loads((folder / 'training_ids.json').read_text()))
    assert training_ids == set(frame.loc[frame.label == 1, 'example_id'])
    assert training_ids.isdisjoint(frame.loc[frame.label == 0, 'example_id'])
    manifest = pd.read_csv(folder / 'split_manifest.csv')
    pd.testing.assert_frame_equal(frame[manifest.columns].reset_index(drop=True), manifest)
    print(name, ': verified assignments, training exclusion, and stable hashes')
assert make_split(gsm_source, configuration).example_id.tolist() == gsm.example_id.tolist()''')
md('''## Preprocessing and exploratory analysis

The primary text includes both the task input and its answer. Corpus-based
matching instead uses the question/article alone so that an unchanged GSM8K
solution does not trivially dominate paraphrase matching. Character and token
lengths can confound detection and cross-task comparisons.''')
code('''def normalize_whitespace(text):
    return ' '.join(text.split())
example_preview = gsm.sort_values('example_id').head(3).copy()
example_preview['question_excerpt'] = example_preview.question.str.slice(0, 120)
example_preview['normalized_characters'] = example_preview.question.map(normalize_whitespace).str.len()
display(example_preview[['example_id', 'label', 'partition', 'question_excerpt', 'normalized_characters']])
length_tables = []
for name, frame in frames.items():
    table = frame[['example_id', 'label', 'partition']].copy()
    table['dataset'] = name
    table['question_words'] = frame.question.str.split().str.len()
    table['answer_words'] = frame.answer.str.split().str.len()
    table['characters'] = frame.text.str.len()
    length_tables.append(table)
lengths = pd.concat(length_tables, ignore_index=True)
display(lengths.groupby(['dataset', 'label'])[['question_words', 'answer_words', 'characters']].agg(['median', 'mean', 'max']))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for ax, name in zip(axes, frames):
    for label, title in [(0, 'Control'), (1, 'Member')]:
        values = lengths.loc[(lengths.dataset == name) & (lengths.label == label), 'question_words']
        ax.hist(values, bins=25, density=True, alpha=.5, label=title)
    ax.set(title=name.upper(), xlabel='Question/article words', ylabel='Density')
    ax.legend()
plt.tight_layout()
plt.show()''')
md('''## Tokenization and language-model probabilities

Causal prediction shifts logits left relative to observed tokens: position
`t-1` predicts token `t`. Padding and the first token are excluded. We calculate
real token log probabilities on a small sample and verify the full-vocabulary
moments required by Min-K%++. Larger detector scores mean more member-like text.''')
code('''base_model, tokenizer = load_model(device)
base_model.eval()
token_lengths = {}
for name, frame in frames.items():
    counts = np.array([len(ids) for ids in tokenizer(frame.text.tolist(), add_special_tokens=False).input_ids])
    token_lengths[name] = counts
    print(name, 'token quantiles:', np.quantile(counts, [0, .25, .5, .75, 1]),
          '| truncated at 512:', int((counts > configuration.max_length).sum()))
short_indices = np.argsort(token_lengths['gsm8k'])[:2]
examples = gsm.iloc[short_indices]
encoded = tokenizer(examples.text.tolist(), padding=True, return_tensors='pt').to(device)
with torch.inference_mode():
    logits = base_model(**encoded, use_cache=False).logits[:, :-1].float()
    log_probabilities = logits.log_softmax(-1)
    observed = log_probabilities.gather(-1, encoded.input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    probabilities = log_probabilities.exp()
    means = (probabilities * log_probabilities).sum(-1)
    variances = (probabilities * (log_probabilities - means.unsqueeze(-1)).square()).sum(-1)
valid = encoded.attention_mask[:, 1:].bool()
assert torch.isfinite(observed[valid]).all()
print('Real scored tokens:', int(valid.sum()))''')
code('''formula_rows = []
for position, row in enumerate(examples.itertuples()):
    token_logp = observed[position][valid[position]].cpu().numpy()
    token_mean = means[position][valid[position]].cpu().numpy()
    token_variance = variances[position][valid[position]].cpu().numpy()
    standardized = (token_logp - token_mean) / np.sqrt(np.maximum(token_variance, 1e-8))
    k_count = max(1, int(len(token_logp) * .20))
    formula_rows.append({'example_id': row.example_id, 'NLL': -token_logp.mean(),
                         'PPL': np.exp(-token_logp.mean()),
                         'Min-K20': np.sort(token_logp)[:k_count].mean(),
                         'Min-K++20': np.sort(standardized)[:k_count].mean()})
formula_table = pd.DataFrame(formula_rows)
display(formula_table)
baseline = pd.read_csv(ROOT / 'results/main/scores_epoch_0.csv')
baseline_full = baseline.query("mode == 'full' and variant == 'original'").set_index('example_id')
np.testing.assert_allclose(-formula_table.NLL, baseline_full.loc[formula_table.example_id, 'neg_nll'], atol=3e-4)
np.testing.assert_allclose(formula_table['Min-K++20'], baseline_full.loc[formula_table.example_id, 'minkpp_20'], atol=3e-4)
token_table = pd.DataFrame({'token': tokenizer.convert_ids_to_tokens(encoded.input_ids[0, 1:][valid[0]].tolist()),
                            'log_probability': observed[0][valid[0]].cpu().numpy(),
                            'standardized': ((observed[0]-means[0]) / variances[0].clamp_min(1e-8).sqrt())[valid[0]].cpu().numpy()})
display(token_table.nsmallest(8, 'log_probability'))''')
md('''## Conditional answer likelihood

We score `log P(answer | question)` by retaining the question as context and
masking every target before the answer. The prefix ends at the colon and the
answer begins with a space. An explicit check rejects any BPE merge across this
boundary. Both the sum (sequence log probability) and mean (length-normalized
log probability) are reported. This differs from standalone answer likelihood.''')
code('''conditional_demo = conditional_scores(base_model, tokenizer, examples, device)
manual_conditional = []
for row in examples.itertuples():
    ids, answer_mask, truncated = conditional_encoding(tokenizer, row.question, row.answer)
    input_ids = torch.tensor([ids], device=device)
    with torch.inference_mode():
        next_logp = base_model(input_ids).logits[0, :-1].float().log_softmax(-1)
    target_ids = input_ids[0, 1:]
    selected_logp = next_logp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    mask = torch.tensor(answer_mask[1:], device=device, dtype=torch.bool)
    answer_values = selected_logp[mask]
    manual_conditional.append({'example_id': row.example_id, 'manual_sum': float(answer_values.sum()),
                               'manual_mean': float(answer_values.mean()), 'answer_tokens': int(mask.sum())})
manual_conditional = pd.DataFrame(manual_conditional).set_index('example_id')
conditional_demo = conditional_demo.set_index('example_id').loc[manual_conditional.index]
np.testing.assert_allclose(manual_conditional.manual_sum, conditional_demo.conditional_sum, atol=1e-3)
display(manual_conditional)''')
md('''## Fine-tuning objective and saved training pipeline

Each epoch uses assigned members only, shuffled by a deterministic epoch seed.
The implementation weights accumulated minibatch losses by their number of
non-padding predicted tokens, clips the gradient norm to 1.0, and uses AdamW.
The following cell constructs and evaluates a real training batch without
altering the preserved checkpoint. Full optimization is implemented in
`src/train.py`; `src/run_experiment.py` and `src/extension_experiment.py` execute
and checkpoint the epoch loop. README.md gives exact commands.''')
code('''members = gsm[gsm.label == 1]
training_examples = [tokenizer.encode(t)[:configuration.max_length] for t in members.text.head(4)]
training_batch = tokenizer.pad({'input_ids': training_examples}, padding=True, return_tensors='pt').to(device)
training_labels = training_batch.input_ids.clone()
training_labels[training_batch.attention_mask == 0] = -100
assert not set(members.example_id) & set(gsm.loc[gsm.label == 0, 'example_id'])
assert (training_labels[:, 1:] != -100).sum() == sum(len(ids)-1 for ids in training_examples)
optimizer_configuration = {'lr': configuration.learning_rate, 'weight_decay': configuration.weight_decay}
with torch.inference_mode():
    batch_loss = base_model(**training_batch, labels=training_labels, use_cache=False).loss
print('Unmodified base-model training-batch NLL:', float(batch_loss))
print('AdamW settings:', optimizer_configuration, '| accumulation:', configuration.accumulation_steps)
training_tables = []
for name in frames:
    folder = ROOT / 'results/main' if name == 'gsm8k' else RESULTS / name
    history = pd.read_json(folder / 'training_history.json')
    history['dataset'] = name
    training_tables.append(history)
training_history = pd.concat(training_tables)
display(training_history[['dataset', 'epoch', 'training_nll', 'tokens', 'optimizer_steps', 'seconds']])
fig, ax = plt.subplots(figsize=(7, 3.5))
for name, group in training_history.groupby('dataset'):
    ax.plot(group.epoch, group.training_nll, 'o-', label=name.upper())
ax.set(xlabel='Epoch', ylabel='Training token NLL', title='Actual optimization histories')
ax.legend()
plt.show()
del base_model, logits, log_probabilities, probabilities, training_batch, training_labels
gc.collect()
if device.type == 'mps':
    torch.mps.empty_cache()''')
md('''## Individual detectors and calibration-only ensembles

Min-K candidates are selected by calibration ROC-AUC; thresholds maximize
calibration F1. The reference-free ensemble uses NLL, fixed K=20 Min-K and Min-K++,
and zlib scores. The reference-based ensemble additionally uses the original
DistilGPT2 loss difference. Standardization and regularization selection occur
inside four-fold calibration CV. Thresholds use out-of-fold calibration
predictions. These are not nested-CV generalization estimates. A separate
length-only logistic model uses full-text and answer token counts.''')
code('''metrics = pd.read_csv(RESULTS / 'metrics.csv')
scores = pd.read_csv(RESULTS / 'scores.csv')
predictions = pd.read_csv(RESULTS / 'predictions.csv')
main_metrics = metrics.query("epoch == 5 and variant == 'original' and scenario == 'fixed_original'")
core_methods = ['NLL', 'Min-K%', 'Min-K%++', 'Reference', 'Conditional mean',
                'Ensemble reference-free', 'Ensemble reference-based', 'Length only']
display(main_metrics[main_metrics.method.isin(core_methods)]
        [['dataset', 'method', 'roc_auc', 'roc_auc_ci_low', 'roc_auc_ci_high', 'average_precision', 'f1']])
gsm_scores = scores.query("dataset == 'gsm8k' and epoch == 5 and variant == 'original'").copy()
calibration = gsm_scores[gsm_scores.partition == 'calibration']
evaluation = gsm_scores[gsm_scores.partition == 'evaluation']
features = ['neg_nll', 'mink_20', 'minkpp_20', 'zlib']
ensemble, oof_probabilities, selected_c = fit_ensemble(calibration, features)
evaluation_probabilities = ensemble.predict_proba(evaluation[features])[:, 1]
print('Calibration-selected C:', selected_c)
print('Held-out ensemble AUC:', roc_auc_score(evaluation.label, evaluation_probabilities))
saved_ensemble = predictions.query("dataset == 'gsm8k' and epoch == 5 and variant == 'original' and method == 'Ensemble reference-free'")
saved_lookup = saved_ensemble.set_index('example_id').loc[evaluation.example_id, 'score']
np.testing.assert_allclose(evaluation_probabilities, saved_lookup, atol=1e-10)
display(pd.Series(ensemble.named_steps['logisticregression'].coef_[0], index=features, name='standardized_coefficient'))''')
code('''fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for method in ['NLL', 'Min-K%', 'Reference', 'Ensemble reference-free']:
    data = predictions.query("dataset == 'gsm8k' and epoch == 5 and variant == 'original' and scenario == 'fixed_original' and method == @method")
    fpr, tpr, _ = roc_curve(data.label, data.score)
    precision, recall, _ = precision_recall_curve(data.label, data.score)
    axes[0].plot(fpr, tpr, label=method)
    axes[1].plot(recall, precision, label=method)
axes[0].plot([0, 1], [0, 1], '--', color='gray')
axes[0].set(xlabel='False positive rate', ylabel='True positive rate', title='GSM8K: held-out ROC')
axes[1].set(xlabel='Recall', ylabel='Precision', title='GSM8K: 50% member prevalence')
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
views = main_metrics.query("dataset == 'gsm8k'")
display(views[views.method.isin(['Question only', 'Answer only', 'Conditional mean', 'Conditional sum', 'NLL'])]
        [['method', 'roc_auc', 'average_precision', 'f1']])''')
md('''## Privileged corpus matching

For each n from 1 to 5, overlap is the largest fraction of query n-grams found
in any one known member question/article. Jaccard uses the largest unigram
intersection-over-union. Semantic matching uses the largest cosine similarity
to member embeddings. These methods require the known contamination corpus.
Self-matches of original members are intentionally retained and can make original
membership detection trivial; modified-text comparisons are more informative.''')
code('''corpus_examples = gsm.sort_values('example_id').head(4)
known_member_questions = gsm.loc[gsm.label == 1, 'question'].tolist()
lexical_demo = lexical_scores(corpus_examples.question.tolist(), known_member_questions)
lexical_demo.insert(0, 'example_id', corpus_examples.example_id.to_numpy())
lexical_demo.insert(1, 'member', corpus_examples.label.to_numpy())
display(lexical_demo)
corpus_metrics = main_metrics[main_metrics.method.isin(['1-gram', '3-gram', '5-gram', 'Jaccard', 'Semantic corpus'])]
display(corpus_metrics[['dataset', 'method', 'roc_auc', 'f1']])
semantic_audit = pd.read_csv(RESULTS / 'gsm8k/transform_semantic.csv')
print('Embedding truncations:', int(semantic_audit.embedding_truncated.sum()))
print('Semantic screening threshold: 0.90; length ratio: [0.75, 1.35]')''')
md('''## Paired transformations

Formatting, bounded lexical substitutions, and syntactic paraphrases are distinct
conditions. The semantic condition converts supported direct questions into
embedded imperative clauses, including explicit tense conversion. It is a
restricted linguistic paraphrase, not unrestricted rewriting or translation.
Unsupported syntax is rejected. Numeric token multisets and answers are checked;
cosine similarity and length screens are fixed in advance. These checks do not
prove equal mathematical difficulty. The accepted subset may differ from the
full dataset, so original and modified detection are compared on identical IDs.''')
code('''rewritten, raw_audit = transform_frame(gsm, 'gsm8k', 'semantic')
accepted_ids = set(semantic_audit.loc[semantic_audit.accepted, 'example_id'])
accepted = rewritten[rewritten.example_id.isin(accepted_ids)]
assert accepted.example_id.is_unique
assert semantic_audit.numeric_consistency.all()
assert semantic_audit.answer_unchanged.all()
display(semantic_audit.groupby(['partition', 'label']).accepted.agg(['sum', 'count']))
display(semantic_audit.groupby(['rule', 'accepted']).size().rename('examples').to_frame())
paired_preview = gsm[['example_id', 'question']].merge(accepted[['example_id', 'question']], on='example_id', suffixes=('_original', '_rewritten'))
paired_preview = paired_preview.sort_values('example_id').head(3)
for row in paired_preview.itertuples():
    print('ID', row.example_id)
    print('Original final clause:', row.question_original[-180:])
    print('Rewritten final clause:', row.question_rewritten[-180:])
paired_results = pd.read_csv(RESULTS / 'paired_transformations.csv')
display(paired_results.query("dataset == 'gsm8k' and variant == 'semantic'")
        [['method', 'n', 'original_auc', 'transformed_auc', 'auc_difference', 'difference_ci_low', 'difference_ci_high']])
threshold_results = metrics.query("dataset == 'gsm8k' and epoch == 5 and variant == 'semantic'")
display(threshold_results.pivot(index='method', columns='scenario', values='f1'))''')
md('''## Statistical uncertainty and low false-positive rates

Bootstrap intervals resample evaluation examples with calibration and trained
weights fixed. Paired comparisons reuse the same resampled IDs in both
conditions. This uncertainty is different from variability across independent
training seeds. ROC TPR at 1%, 5% and 10% FPR is descriptive; the separate low-FPR
operating point is selected using calibration controls and then evaluated once.''')
code('''low_fpr_columns = ['dataset', 'method', 'n_controls', 'fpr_resolution', 'tpr_at_1pct_fpr',
                   'tpr_at_5pct_fpr', 'tpr_at_10pct_fpr', 'low_fpr_tpr', 'low_fpr_fpr']
display(main_metrics[main_metrics.method.isin(core_methods)][low_fpr_columns])
semantic_scores = scores.query("dataset == 'gsm8k' and epoch == 5 and variant == 'semantic' and partition == 'evaluation'")
matched_original = evaluation.set_index('example_id').loc[semantic_scores.example_id]
assert np.array_equal(matched_original.label, semantic_scores.label)
y = semantic_scores.label.to_numpy()
before = matched_original.neg_nll.to_numpy()
after = semantic_scores.neg_nll.to_numpy()
rng = np.random.default_rng(44)
groups = [np.flatnonzero(y == label) for label in [0, 1]]
bootstrap_differences = []
for replicate in range(1000):
    indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
    difference = roc_auc_score(y[indices], after[indices]) - roc_auc_score(y[indices], before[indices])
    bootstrap_differences.append(difference)
print('Paired NLL AUC change:', roc_auc_score(y, after) - roc_auc_score(y, before))
print('95% paired bootstrap CI:', np.quantile(bootstrap_differences, [.025, .975]))
display(pd.read_csv(RESULTS / 'ensemble_paired.csv'))''')
md('''## Prevalence adjustment

The balanced detector experiment has 50% membership. Precision at another
prevalence is a theoretical adjustment of measured TPR/FPR, assuming their
conditional error rates remain stable. These are not five independently run
prevalence experiments. An observed zero FPR is especially uncertain with a
small number of controls.''')
code('''prevalence_rows = []
for row in main_metrics[main_metrics.method.isin(core_methods)].itertuples():
    for prevalence in [.01, .05, .10, .20, .50]:
        adjusted = precision_at_prevalence(row.operating_tpr, row.operating_fpr, prevalence)
        prevalence_rows.append({'dataset': row.dataset, 'method': row.method,
                                'prevalence': prevalence, 'precision': adjusted})
prevalence_table = pd.DataFrame(prevalence_rows)
display(prevalence_table.query("dataset == 'gsm8k'").pivot(index='method', columns='prevalence', values='precision'))
fig, ax = plt.subplots(figsize=(8, 3.5))
for method in ['NLL', 'Min-K%', 'Ensemble reference-free']:
    curve = prevalence_table.query("dataset == 'gsm8k' and method == @method")
    ax.plot(curve.prevalence * 100, curve.precision, 'o-', label=method)
ax.set(xlabel='Assumed member prevalence (%)', ylabel='Theoretical precision', ylim=(0, 1))
ax.legend()
plt.show()''')
md('''## Output-only reconstruction and downstream task performance

The prefix experiment gives the first half of each tokenized example and asks
for the next 20 tokens with greedy decoding. Exact match, multiset token F1 and
normalized token edit similarity measure reconstruction. This is a lightweight
adaptation motivated by memorization and Testset Slot Guessing, not an exact
reproduction of the published masked-slot protocol. It uses no token probabilities
as detector inputs.

Downstream GSM8K generation receives only the question and uses a fixed 128-token
budget. We normalize the final number after `####`, or the final numeric token
when no delimiter is generated. This imperfect extraction and the generation cap
are reported. AG News chooses the maximum summed conditional log probability
among World/Sports/Business/Science. Science maps to the original Sci/Tech class;
the same labels and prompt are used before and after training.''')
code('''output_metrics = metrics[metrics.scenario == 'output_cohort']
display(output_metrics[['dataset', 'epoch', 'method', 'n_evaluation', 'roc_auc', 'f1']])
task_metrics = pd.read_csv(RESULTS / 'downstream_metrics.csv')
task_paired = pd.read_csv(RESULTS / 'downstream_paired.csv')
inflation = pd.read_csv(RESULTS / 'performance_inflation.csv')
display(task_metrics)
display(task_paired)
display(inflation)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for ax, name in zip(axes, frames):
    data = task_metrics[task_metrics.dataset == name].copy()
    data['condition'] = data.epoch.astype(str) + '/' + data.variant
    data.pivot(index='condition', columns='label', values='accuracy').rename(columns={0: 'Control', 1: 'Member'}).plot.bar(ax=ax, rot=20)
    ax.set(title=name.upper(), xlabel='Epoch/input', ylabel='Task accuracy', ylim=(0, 1))
plt.tight_layout()
plt.show()
gsm_accuracy = task_metrics.query("dataset == 'gsm8k'").accuracy.max()
display(Markdown(f'The largest GSM8K subgroup accuracy is **{gsm_accuracy:.1%}**. This is a floor effect; membership detection success does not imply reliable mathematical reasoning.'))''')
md('''## Cross-task interpretation, length and predictability

Task type is not isolated experimentally: datasets differ in text length, answer
length, format, sample size and number of optimizer updates. Both runs use five
passes and the same learning rate, but total predicted tokens differ. The tables
below make these confounds visible. Original loss and target loss are analyzed
separately rather than interpreting every loss decrease as memorization.''')
code('''cross_task = main_metrics[main_metrics.method.isin(core_methods)].pivot(index='method', columns='dataset', values='roc_auc')
display(cross_task)
exposure = training_history.groupby('dataset').agg(predicted_tokens=('tokens', 'sum'), optimizer_updates=('optimizer_steps', 'sum'))
display(exposure)
length_performance = pd.read_csv(RESULTS / 'length_analysis.csv')
display(length_performance[length_performance.method.isin(['NLL', 'Min-K%', 'Reference'])])
loss_summary = scores.query("epoch == 5 and variant == 'original' and partition == 'evaluation'").copy()
loss_summary['base_nll'] = -loss_summary.reference_neg_nll
loss_summary['target_nll'] = -loss_summary.neg_nll
display(loss_summary.groupby(['dataset', 'label'])[['base_nll', 'target_nll', 'reference', 'n_tokens', 'answer_tokens']].mean())
k_sensitivity = pd.read_csv(ROOT / 'results/main/k_sensitivity.csv')
display(k_sensitivity.query("epoch == 5 and mode == 'full'")[['method', 'score_column', 'calibration_auc', 'roc_auc']])
calibration_curve = pd.read_csv(RESULTS / 'ensemble_calibration.csv')
display(calibration_curve.query("method == 'Ensemble reference-free'"))''')
md('''## Qualitative errors and detector disagreement

Examples are selected transparently: for each confusion-matrix category, choose
the closest and furthest examples from the reference-free ensemble threshold,
with stable-ID tie breaking. Only short excerpts are displayed. Length, base loss,
loss change and corpus similarity are observed evidence; any explanation based
on formulaic wording or lexical rarity remains a hypothesis. Disagreement rates
use all held-out examples, not just selected cases.''')
code('''selected_errors = pd.read_csv(RESULTS / 'qualitative_selection.csv')
qualitative_rows = []
calibration_word_counts = {name: Counter(token for text in frame.loc[frame.partition == 'calibration', 'question'] for token in words(text))
                           for name, frame in frames.items()}
for row in selected_errors.itertuples():
    source = frames[row.dataset].set_index('example_id').loc[row.example_id]
    measured = loss_summary[(loss_summary.dataset == row.dataset) & (loss_summary.example_id == row.example_id)].iloc[0]
    tokens = words(source.question)
    rare_fraction = np.mean([calibration_word_counts[row.dataset][token] <= 1 for token in tokens])
    qualitative_rows.append({'dataset': row.dataset, 'example_id': row.example_id, 'outcome': row.outcome,
                             'selection': row.selection_rule, 'score': row.score, 'threshold': row.threshold,
                             'tokens': measured.n_tokens, 'base_nll': measured.base_nll,
                             'loss_improvement': measured.reference, 'semantic_match': measured.semantic,
                             'rare_word_fraction': rare_fraction,
                             'excerpt': source.question[:140]})
qualitative = pd.DataFrame(qualitative_rows)
with pd.option_context('display.max_colwidth', 140):
    display(qualitative)
disagreements = pd.read_csv(RESULTS / 'disagreements.csv')
display(disagreements.query("dataset == 'gsm8k'").pivot(index='method_a', columns='method_b', values='disagreement_fraction'))
disagreement_examples = pd.read_csv(RESULTS / 'disagreement_examples.csv')
disagreement_examples['excerpt'] = [frames[row.dataset].set_index('example_id').loc[row.example_id, 'question'][:120]
                                    for row in disagreement_examples.itertuples()]
display(disagreement_examples)
correlations = pd.read_csv(RESULTS / 'correlations.csv')
selected_methods = ['NLL', 'Min-K%', 'Min-K%++', 'Reference', 'Conditional mean', 'Ensemble reference-free']
correlation_matrix = correlations.query("dataset == 'gsm8k'").pivot(index='method_a', columns='method_b', values='spearman')
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(correlation_matrix.loc[selected_methods, selected_methods], annot=True, fmt='.2f', vmin=-1, vmax=1, cmap='vlag', ax=ax)
ax.set(xlabel='', ylabel='', title='Held-out score correlations')
plt.tight_layout()
plt.show()''')
md('''## Independent training seeds

Seeds 42, 123 and 2026 vary dropout and minibatch order while preserving the data
sample, membership labels and detector partitions. The two additional seeds use
the same pretrained initialization. These are independent optimization runs on
the same treatment assignment, not independent samples of benchmarks. The table
reports the individual results and sample standard deviation across three runs;
it should not be confused with the example-bootstrap intervals above.''')
code('''seed_metrics = pd.read_csv(RESULTS / 'seed_metrics.csv')
seed_summary = pd.read_csv(RESULTS / 'seed_summary.csv')
seed_final = seed_metrics[seed_metrics.epoch == 5]
assert set(seed_final.training_seed) == {42, 123, 2026}
display(seed_final.pivot(index=['dataset', 'method'], columns='training_seed', values='roc_auc'))
display(seed_summary[seed_summary.epoch == 5][['dataset', 'method', 'n_training_runs', 'auc_mean', 'auc_std', 'f1_mean', 'f1_std']])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for ax, name in zip(axes, frames):
    data = seed_final[seed_final.dataset == name]
    for method, group in data.groupby('method'):
        ax.plot(group.training_seed.astype(str), group.roc_auc, 'o-', label=method)
    ax.set(title=name.upper(), xlabel='Training seed (assignment fixed)', ylabel='ROC-AUC', ylim=(.4, 1))
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()''')
md('''## Reproducibility checks and scope

The repository preserves original results, stores new configurations and
per-example scores, and excludes raw datasets and weights. Run the tests and
submission audit from README.md after any edit. Corpus matching assumes privileged
access; before/after reference detection assumes the original model is available.
The rewriting experiment is limited to automatically accepted local syntactic
changes. No claim is made about unknown original pretraining membership,
translation robustness, or equal mathematical difficulty.

Primary sources and asset licenses are linked in SOURCES.md, including the
Min-K / Min-K++ papers and implementations, rephrased contamination study, and
Testset Slot Guessing paper.''')
code('''required_tables = ['metrics.csv', 'predictions.csv', 'paired_transformations.csv', 'prevalence.csv',
                   'downstream_metrics.csv', 'performance_inflation.csv', 'qualitative_selection.csv']
for name in required_tables:
    table = pd.read_csv(RESULTS / name)
    assert not table.empty, name
    print(name, ':', len(table), 'rows')
assert not metrics[['roc_auc', 'average_precision', 'f1']].isna().any().any()
assert metrics.roc_auc.between(0, 1).all()
assert predictions.groupby(['dataset', 'epoch', 'variant', 'scenario', 'method']).example_id.apply(lambda x: x.is_unique).all()
print('Notebook computations and saved-result consistency checks passed.')''')
notebook = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                                   'language_info': {'name': 'python', 'version': '3.12.2'}})
nbf.write(notebook, ROOT / 'Project.ipynb')
meaningful = sum(bool(line.strip()) and not line.lstrip().startswith('#') for cell in cells if cell.cell_type == 'code' for line in cell.source.splitlines())
print(f'Built {sum(c.cell_type == "code" for c in cells)} code cells with {meaningful} nonblank, noncomment Python lines.')
