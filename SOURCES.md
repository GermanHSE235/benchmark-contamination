# Sources, formulas, and licenses

Verified against the linked papers and author repositories on 11 December 2026.
This project contains an independently written batched implementation of the
mathematical scoring rules, not a vendored copy of either research repository.

## Min-K% Prob

Shi et al., *Detecting Pretraining Data from Large Language Models*, ICLR 2024.
[Paper](https://arxiv.org/abs/2310.16789),
[author implementation](https://github.com/swj0419/detect-pretrain-code/blob/main/src/run.py),
[Apache-2.0 license](https://github.com/swj0419/detect-pretrain-code/blob/main/LICENSE).

For observed tokens after the unscored first token, let
`l_t = log p(x_t | x_<t)`. Sort these values and average the lowest
`max(1, floor(K*T/100))` values. Larger scores indicate membership here.
The original repository uses the opposite sign in some exported scores;
this project consistently uses a membership-positive orientation.

## Min-K%++

Zhang et al., *Min-K%++: Improved Baseline for Detecting Pre-Training Data from
Large Language Models*, ICLR 2025.
[Paper](https://arxiv.org/abs/2404.02936),
[author implementation](https://github.com/zjysteven/mink-plus-plus/blob/main/run.py),
[MIT license, copyright 2024 Jingyang Zhang](https://github.com/zjysteven/mink-plus-plus/blob/main/LICENSE).

At each context, compute `mu_t = sum_v p_t(v) log p_t(v)` and
`var_t = sum_v p_t(v) log(p_t(v))**2 - mu_t**2` over the entire vocabulary.
Then `z_t = (l_t - mu_t) / sqrt(max(var_t, 1e-8))`.
Sort the standardized values themselves and average the lowest K%.
Standardizing only the tokens selected by Min-K% is a different method.

## Baselines

The above author implementations also provide NLL, reference, and zlib baselines.
Here `NLL = -mean(l_t)`, `PPL = exp(NLL)` and detection score is `-NLL`.
Ranking by negative PPL is equivalent to ranking by negative NLL.

Reference score is `NLL_reference - NLL_target`. The untouched initial DistilGPT2
is the reference. This is a privileged before/after detector; it is not an
independently trained matched reference and is not always available in practice.

Zlib score is `-NLL / len(zlib.compress(text.encode('utf-8')))`. This follows
the author baseline's mean-NLL convention, not a total-description-length ratio.
Compression length uses exactly the decoded tokens retained for scoring.

## Evaluation limitations

Duan et al., *Do Membership Inference Attacks Work on Large Language Models?*,
COLM 2024. [Paper](https://arxiv.org/abs/2402.07841).
Its evaluation motivates distinguishing controlled fine-tuning membership from
real pretraining membership, and checking distribution/length confounds.
No code from this work is included.

## Assets and dependencies

- [DistilGPT2 model card](https://huggingface.co/distilbert/distilgpt2): Apache-2.0.
  Revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`.
- [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k): MIT.
  Revision `740312add88f781978c0658806c59bc2815b9866`.
- External model weights and raw datasets are downloaded separately and are
  excluded from Git. Dependencies retain their respective licenses.
- No code from a source without a verified license was incorporated.
