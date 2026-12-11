"""Scientific correctness checks, independent of the actual experiment results."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from src.config import Config
from src.data_preparation import make_split, validate_split
from src.detectors import token_statistics, summarize, add_reference
from src.evaluate import calibrate, metrics, evaluate_file, FAMILIES
from src.train import train_epoch


class PipelineTests(unittest.TestCase):
    def test_statistics_against_hand_calculation(self):
        probabilities = np.array([.1, .2, .7])
        observed, mean, variance = token_statistics(
            torch.tensor(np.log(probabilities)).reshape(1, 1, 3), torch.tensor([[1]]))
        expected_mean = np.dot(probabilities, np.log(probabilities))
        expected_variance = np.dot(probabilities, (np.log(probabilities) - expected_mean) ** 2)
        self.assertAlmostEqual(observed.item(), np.log(.2), places=6)
        self.assertAlmostEqual(mean.item(), expected_mean, places=6)
        self.assertAlmostEqual(variance.item(), expected_variance, places=6)

    def test_min_k_and_standardize_before_selecting(self):
        logp = np.array([-4., -2., -1., -.5])
        mean = np.array([-4., 0., -5., -1.])
        variance = np.ones(4)
        result = summarize(logp, mean, variance, 10, [10, 50])
        self.assertEqual(result['mink_10'], -4.)
        self.assertEqual(result['mink_50'], -3.)
        self.assertEqual(result['minkpp_50'], -1.)
        self.assertAlmostEqual(result['zlib'], -1.875 / 10)

    def test_splits_are_disjoint_reproducible_and_preserve_original_sample(self):
        source = pd.DataFrame({'question': [f'Question {i}?' for i in range(1319)],
                               'answer': [f'Answer {i}' for i in range(1319)]})
        dataset = {'test': Dataset.from_pandas(source)}
        config = Config()
        first = make_split(dataset, config)
        pd.testing.assert_frame_equal(first, make_split(dataset, config))
        self.assertEqual(first.example_id.tolist(), source.sample(n=600, random_state=42).index.tolist())
        self.assertEqual(first.groupby(['partition', 'label']).size().tolist(), [100, 100, 200, 200])
        broken = first.copy()
        broken.loc[0, 'example_id'] = broken.loc[1, 'example_id']
        with self.assertRaises(AssertionError):
            validate_split(broken, config)

    def test_constant_reference_is_chance(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.zeros(4)
        threshold, low = calibrate(labels, scores)
        result = metrics(labels, scores, threshold, low)
        self.assertEqual(result['roc_auc'], .5)
        self.assertEqual(result['average_precision'], .5)
        self.assertEqual(result['tpr_at_5pct_fpr'], 0.)
        self.assertEqual(result['calibrated_low_fpr_fpr'], 0.)

    def test_reference_join_checks_identity_and_direction(self):
        base = pd.DataFrame({'example_id': [1, 2], 'mode': ['full'] * 2,
                             'variant': ['original'] * 2, 'neg_nll': [-5., -4.]})
        target = base.copy()
        target.neg_nll = [-2., -3.]
        self.assertEqual(add_reference(target, base).reference.tolist(), [3., 1.])
        with self.assertRaises(AssertionError):
            add_reference(target, base.iloc[:1])

    def test_evaluation_labels_cannot_change_detector_choices(self):
        rng = np.random.default_rng(42)
        data = pd.DataFrame({'epoch': [1] * 40, 'mode': ['full'] * 40,
                             'variant': ['original'] * 40,
                             'partition': ['calibration'] * 20 + ['evaluation'] * 20,
                             'label': np.tile([0, 1], 20)})
        for candidates in FAMILIES.values():
            for candidate in candidates:
                data[candidate] = rng.normal(size=40)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scores.csv'
            data.to_csv(path, index=False)
            original, _ = evaluate_file(path, 0)
            data.loc[data.partition == 'evaluation', 'label'] = 1 - data.loc[data.partition == 'evaluation', 'label']
            data.to_csv(path, index=False)
            changed, _ = evaluate_file(path, 0)
        columns = ['method', 'score_column', 'threshold', 'low_fpr_threshold', 'calibration_auc']
        pd.testing.assert_frame_equal(original[columns], changed[columns])

    def test_training_rejects_controls(self):
        with self.assertRaises(AssertionError):
            train_epoch(None, None, pd.DataFrame({'label': [1, 0]}), Config(), 'cpu', None, 1)

    def test_next_token_shift_and_padding(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        torch.manual_seed(0)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=11, n_positions=8, n_embd=12,
                                         n_layer=1, n_head=2, pad_token_id=0,
                                         bos_token_id=1, eos_token_id=2)).eval()
        ids = torch.tensor([[1, 2, 3, 0], [1, 4, 5, 6]])
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
        labels = ids.clone()
        labels[mask == 0] = -100
        with torch.no_grad():
            output = model(ids, attention_mask=mask, labels=labels)
            observed, _, _ = token_statistics(output.logits[:, :-1], ids[:, 1:])
            expected = -observed[mask[:, 1:].bool()].mean()
        self.assertAlmostEqual(output.loss.item(), expected.item(), places=6)


if __name__ == '__main__':
    unittest.main()
