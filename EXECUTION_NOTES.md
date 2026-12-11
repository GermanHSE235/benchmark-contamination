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
