# Execution notes

The project was first inspected in its original PyCharm folder. The 11 executed
exploratory code cells and saved outputs were preserved byte-for-byte in an ignored
local backup before building the extended notebook in this repository.

## Resolved environment issues

- The shell's default Homebrew Python had none of the required ML libraries.
  The PyCharm configuration identified the existing Miniconda Python 3.12.2,
  which supplied the tested environment. No existing environment was overwritten.
- MPS reported unavailable inside the application filesystem/process sandbox.
  A permitted host execution confirmed MPS and ran the actual experiments there.
  CPU fallback was independently tested against saved baseline MPS scores.
- Network name resolution was blocked in the sandbox. A permitted Hugging Face
  download retrieved the pinned public DistilGPT2 revision into the ignored cache.
- Hugging Face emitted an unauthenticated-download rate-limit warning. The public
  download completed without an API token.
- Transformers selected its standard causal LM loss after a missing loss-type
  configuration warning. An independent next-token/padding test checked the loss.
- Matplotlib initially emitted a font-cache warning under sandboxing. Figures
  rendered successfully; cache locations are now explicitly inside `.local/`.

No numerical or training failure occurred in the completed smoke/main experiment.
The result audit recomputed metrics from saved scores and checked split/training
IDs, finite values, perplexity identities, and reference-score direction.

## Reproducibility limits

CPU and MPS baseline scores on four fixed examples agree within 0.00004 absolute
error for the checked likelihood/Min-K scores. This is a numerical spot check,
not an independent repeat of the entire training run. Hardware differences and
training nondeterminism may produce different results on another system.

All 512-token scoring caps retained every original example in full. Individual
score tables contain truncation flags, lengths, calibration partitions and IDs.
The main run's elapsed time excludes later analysis and artifact generation.

## Final experimental extension (11 December 2026)

The existing local repository, all requested modules, notebooks, configuration,
results and tests were inspected before extension work. Existing results under
`results/main`, `results/smoke` and the original figures were preserved. The
notebook and technical documentation were backed up under the ignored
`.local/extension_baseline/`; no Git commit, push, tag or publication was performed.
The original eight tests passed and the saved baseline metrics were recomputed
before new experiments. The original validation file was restored byte-for-byte
after that audit to preserve the published baseline artifact.

The extension implements conditional answer scores, n-gram/Jaccard and MiniLM
corpus matching, calibration-only ensembles, output-only prefix reconstruction,
paired transformations, downstream task evaluation, cross-task analysis,
prevalence adjustment, error analysis, and independent optimization seeds.
AG News smoke training and GSM8K measurement smoke checks completed before full
runs. Seeds 123 and 2026 preserve the assignment seed 42. Checkpoints at epochs
1/3/5 and the shared epoch-0 measurements are recorded for each repeated run.

The initial sandbox could not resolve the public asset download host or access
MPS. Authorized host execution downloaded pinned assets and used MPS. A sandboxed
Jupyter attempt failed because local sockets were blocked; a fresh host kernel
then executed the notebook successfully. These were environment restrictions,
not model failures. The plotting cache location is configured locally.

Actual output files, training histories, environment versions, weight hashes in
measurement sidecars, and derived metric tables are retained. The final validation
script checks split identity, transformation hashes, conditional score identities,
all saved detector metrics, downstream metrics, and preservation of original
artifacts. `results/extension/validation.json` records its actual latest outcome.

The initial structural rules matched 210 GSM8K questions; the fixed embedding and
length screens accepted 190, including 127 evaluation questions. Only a narrow
syntactic rewrite is supported. Numbers and reference answers are unchanged, but
no independent human semantic/difficulty validation has been claimed. Both
membership groups use identical transformation code. Selection effects are handled
by comparing original and modified scores on the same accepted IDs.

GSM8K downstream accuracy has a floor effect and generated solutions often reach
the fixed 128-token cap. AG News improves strongly on both members and controls;
the measured difference in their gains does not establish preferential member
inflation. Corpus-based perfect original AUCs reflect access to exact member
texts, not a powerful external contamination detector.

A second causal LM, SQuAD, translation, additional exposure counts, question-only
or answer-only training, and training on paraphrases were not run. The extension
prioritized complete paired experiments and three training seeds on two tasks.
The original report and presentation were left unchanged.

## AI assistance disclosure record

AI assistance was used to inspect and validate existing code, implement the new
Python modules and tests, configure and execute local experiments, build and
execute the notebook, generate figures from real measurements, and update the
technical documentation and source attributions. The record describes actions
actually performed by the assistant. It does not claim independent human
implementation, human review of all rewrites, a month of elapsed work, or an
unverified division of contributions. The author should review these artifacts
and adapt the course disclosure to the institution's required format.

Final verification passed: 21 automated tests; 20 notebook code cells executed
in a clean kernel with saved outputs; 375 nonblank, noncomment Python lines;
11 new figure files visually inspected; all extension detector and downstream
metrics recomputed; original results/figures matched to Git byte-for-byte; pinned
dependency versions matched the active environment. An auxiliary disagreement-
example export initially failed because of variable shadowing; it was corrected,
covered by a regression test, and the complete analysis and notebook were rerun.
The failed sandbox notebook process was terminated; an unrelated pre-existing
Jupyter kernel was not touched. See the saved validation JSON and reproducible
commands rather than treating this note as a substitute for revalidation.
