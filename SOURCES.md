# Sources

## Research papers

### Min-K% Prob

Shi et al. (2024). *Detecting Pretraining Data from Large Language Models*. ICLR 2024.

- [Paper](https://arxiv.org/abs/2310.16789)
- [GitHub](https://github.com/swj0419/detect-pretrain-code)
- License: Apache-2.0

We used this method to detect contamination by averaging the log probabilities of the least likely tokens in a text.

### Min-K%++

Zhang et al. (2025). *Min-K%++: Improved Baseline for Detecting Pre-Training Data from Large Language Models*. ICLR 2025.

- [Paper](https://arxiv.org/abs/2404.02936)
- [GitHub](https://github.com/zjysteven/mink-plus-plus)
- License: MIT

We used this method to improve Min-K% Prob by standardizing token log probabilities before selecting the lowest values.

### Membership inference

Duan et al. (2024). *Do Membership Inference Attacks Work on Large Language Models?* COLM 2024.

- [Paper](https://arxiv.org/abs/2402.07841)

This paper helped us understand the limitations of contamination detection and the effects of text length and data distribution.

### Benchmark paraphrasing

Yang et al. (2023). *Rethinking Benchmark and Contamination for Language Models with Rephrased Samples*.

- [Paper](https://arxiv.org/abs/2311.04850)

Based on this paper, we tested whether contamination could still be detected after rewriting benchmark questions. We used simple syntactic transformations and checked that the numbers and answers remained unchanged.

### Output-based detection

Deng et al. (2024). *Investigating Data Contamination in Modern Benchmarks for Large Language Models*. NAACL 2024.

- [Paper](https://aclanthology.org/2024.naacl-long.482/)

Inspired by this paper, we tested whether the model could reconstruct missing parts of previously seen examples. Our experiment uses prefix completion rather than the original Testset Slot Guessing method.

## Models

| Model | Purpose | License |
|---|---|---|
| [DistilGPT2](https://huggingface.co/distilbert/distilgpt2) | Language model used for fine-tuning and contamination detection | Apache-2.0 |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Text embeddings and semantic similarity | Apache-2.0 |

## Datasets

| Dataset | Purpose | License |
|---|---|---|
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Mathematical reasoning | MIT |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | News classification | Unknown |

We used 600 GSM8K examples and 400 AG News examples.

## Additional methods

We also used the following methods in our experiments:

- Negative log-likelihood and perplexity to measure how predictable a text is for the model.
- Reference-model scores to compare DistilGPT2 before and after fine-tuning.
- Zlib compression as an additional detection baseline.
- N-gram overlap and Jaccard similarity to compare texts with the known fine-tuning dataset.
- Cosine similarity to compare text embeddings.
- Conditional answer likelihood to measure answer probabilities given a question.
- Logistic regression to combine individual detection scores.

Corpus-based methods require access to the fine-tuning dataset. They are therefore evaluated separately from methods that use model probabilities or generated text.

Logistic regression, feature scaling and cross-validation were implemented using [scikit-learn](https://scikit-learn.org/).

## Model and dataset versions

The following revisions were used for reproducibility:

| Resource | Revision |
|---|---|
| DistilGPT2 | `2290a62682d06624634c1f46a6ad5be0f47f38aa` |
| GSM8K | `740312add88f781978c0658806c59bc2815b98636` |
| MiniLM | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| AG News | `eb185aade064a813bc0b7f42de02595523103ca4` |

## Licenses

The detection methods were implemented using the mathematical definitions from the referenced papers.

Model weights and raw datasets are downloaded separately and are not included in the repository. Raw AG News articles are not redistributed because the dataset card does not specify a license.

All external libraries retain their original licenses.
