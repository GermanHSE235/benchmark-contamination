"""Tests for additional detection methods."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel
from src.config import LOCAL
from src.extension_data import make_ag_split, structural_rewrite, numerical_tokens, transform_frame
from src.extension_methods import (conditional_encoding, conditional_scores, lexical_scores,
                                   fit_ensemble, edit_similarity, completion_metrics, numeric_answer)
from src.extension_experiment import cached_scores, select_output_cohort
from src.extension_analysis import metric_values, precision_at_prevalence, paired_auc


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Download-free integration test using the pinned local tokenizer.
        cls.tokenizer = AutoTokenizer.from_pretrained(LOCAL / 'base_model', local_files_only=True)
        cls.tokenizer.pad_token = cls.tokenizer.eos_token

    def test_conditional_boundary_matches_full_encoding(self):
        ids, mask, truncated = conditional_encoding(self.tokenizer, 'How many: 2+3?', 'Five. #### 5')
        expected = self.tokenizer.encode('Question: How many: 2+3?\nAnswer: Five. #### 5')
        self.assertEqual(ids, expected)
        first = mask.index(True)
        self.assertEqual(self.tokenizer.decode(ids[first:]), ' Five. #### 5')
        self.assertFalse(any(mask[:first]))
        self.assertFalse(truncated)
        with self.assertRaises(ValueError):
            conditional_encoding(self.tokenizer, 'Long ' * 50, '5', max_length=4)

    def test_conditional_shift_padding_and_sum_against_explicit_loop(self):
        torch.manual_seed(0)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(self.tokenizer), n_positions=64,
                                         n_embd=12, n_layer=1, n_head=2)).eval()
        frame = pd.DataFrame({'example_id': [1, 2], 'label': [1, 0], 'partition': ['evaluation']*2,
                              'question': ['2+3?', 'What is the sum of 12 and 7?'], 'answer': ['5', 'It is 19.']})
        batched = conditional_scores(model, self.tokenizer, frame, torch.device('cpu')).set_index('example_id')
        for row in frame.itertuples():
            ids, mask, _ = conditional_encoding(self.tokenizer, row.question, row.answer)
            with torch.inference_mode():
                values = model(torch.tensor([ids])).logits[0].log_softmax(-1)
            expected = sum(values[i-1, ids[i]].item() for i in range(1, len(ids)) if mask[i])
            self.assertAlmostEqual(batched.loc[row.example_id, 'conditional_sum'], expected, places=4)
            self.assertAlmostEqual(batched.loc[row.example_id, 'conditional_mean'], expected / sum(mask), places=5)

    def test_ngram_definitions(self):
        result = lexical_scores(['a b c', 'd e'], ['a b x']).iloc[0]
        self.assertAlmostEqual(result.overlap_1, 2/3)
        self.assertEqual(result.overlap_2, .5)
        self.assertEqual(result.overlap_3, 0)
        self.assertEqual(result.jaccard, .5)
        exact = lexical_scores(['a b c d e'], ['a b c d e']).iloc[0]
        self.assertTrue((exact == 1).all())
        self.assertTrue((lexical_scores([''], ['a']).iloc[0] == 0).all())

    def test_ag_balanced_disjoint_reproducible_duplicates(self):
        source = pd.DataFrame({'text': [f'Topic {c} article {i}' for c in range(4) for i in range(16)],
                               'label': np.repeat(range(4), 16)})
        source = pd.concat([source, source.iloc[[0]]], ignore_index=True)
        first = make_ag_split(source, 8, 2)
        pd.testing.assert_frame_equal(first, make_ag_split(source, 8, 2))
        self.assertTrue(first.question.is_unique)
        self.assertEqual(first.groupby(['topic', 'label', 'partition']).size().tolist(), [2]*16)
        self.assertFalse(set(first.loc[first.label == 1, 'example_id']) & set(first.loc[first.label == 0, 'example_id']))

    def test_structural_paraphrase_preserves_tense_conditions_numbers(self):
        original = 'Alice had 12 coins. If she lost 3, how many coins does Alice have now?'
        changed, rule = structural_rewrite(original)
        self.assertEqual(changed, 'Alice had 12 coins. If she lost 3, determine how many coins Alice has now.')
        self.assertEqual(numerical_tokens(original), numerical_tokens(changed))
        self.assertEqual(rule, 'embedded_question')
        changed, _ = structural_rewrite('How much did Bob pay for 4 books?')
        self.assertEqual(changed, 'determine how much Bob paid for 4 books.'.capitalize().replace('bob', 'Bob'))
        unsupported = 'What is 2 + 3?'
        self.assertEqual(structural_rewrite(unsupported), (unsupported, 'unsupported_syntax'))

    def test_transform_keeps_assignments_and_answer(self):
        frame = pd.DataFrame({'example_id': [8], 'label': [0], 'partition': ['evaluation'],
                              'question': ['How many books does Alice have?'], 'answer': ['#### 4'], 'text': ['unused']})
        changed, audit = transform_frame(frame, 'gsm8k', 'semantic')
        pd.testing.assert_frame_equal(frame[['example_id', 'label', 'partition', 'answer']],
                                      changed[['example_id', 'label', 'partition', 'answer']])
        self.assertTrue(audit.accepted.all())
        self.assertTrue(audit.answer_unchanged.all())

    def test_ensemble_rejects_evaluation_rows_and_ignores_their_labels(self):
        rng = np.random.default_rng(42)
        data = pd.DataFrame({'label': np.tile([0, 1], 40), 'partition': ['calibration']*40 + ['evaluation']*40,
                             'x': rng.normal(size=80), 'y': rng.normal(size=80)})
        with self.assertRaises(ValueError):
            fit_ensemble(data, ['x', 'y'])
        first, probabilities, c = fit_ensemble(data[data.partition == 'calibration'], ['x', 'y'])
        data.loc[data.partition == 'evaluation', 'label'] = 1 - data.loc[data.partition == 'evaluation', 'label']
        second, other, other_c = fit_ensemble(data[data.partition == 'calibration'], ['x', 'y'])
        np.testing.assert_array_equal(probabilities, other)
        np.testing.assert_array_equal(first.predict_proba(data[['x', 'y']]), second.predict_proba(data[['x', 'y']]))
        self.assertEqual(c, other_c)

    def test_output_metrics_and_answer_normalization(self):
        self.assertEqual(edit_similarity([1, 2, 3], [1, 3]), 1 - 1/3)
        self.assertEqual(completion_metrics([1, 1, 2], [1, 2, 2])['suffix_overlap'], 2/3)
        self.assertEqual(completion_metrics([1], [1])['suffix_exact'], 1)
        self.assertEqual(numeric_answer('Work 3 * 4 = 12. #### 1,200.00'), '1.2E+3')
        self.assertIsNone(numeric_answer('No numerical answer.'))
        with self.assertRaises(ValueError):
            numeric_answer('12', gold=True)

    def test_persistence_checks_inputs_and_does_not_repeat(self):
        frame = pd.DataFrame({'example_id': [1], 'label': [0], 'partition': ['evaluation'], 'text': ['x']})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scores.csv'
            cached_scores(path, lambda: frame.copy(), frame, {'method': 'test'})
            cached_scores(path, lambda: self.fail('Should reuse cache'), frame, {'method': 'test'})
            changed = frame.copy()
            changed.text = 'y'
            with self.assertRaises(ValueError):
                cached_scores(path, lambda: frame, changed, {'method': 'test'})

    def test_output_cohort_has_stable_assignments(self):
        frame = pd.DataFrame({'example_id': range(80), 'label': np.tile([0, 1], 40),
                              'partition': ['calibration']*40 + ['evaluation']*40})
        first = select_output_cohort(frame, 10)
        pd.testing.assert_frame_equal(first, select_output_cohort(frame, 10))
        self.assertEqual(first.groupby(['partition', 'label']).size().tolist(), [10]*4)

    def test_prevalence_and_low_fpr_operating_points(self):
        self.assertAlmostEqual(precision_at_prevalence(.8, .1, .01), .008 / (.008 + .099))
        self.assertTrue(np.isnan(precision_at_prevalence(0., 0., .1)))
        labels = np.array([0, 0, 1, 1])
        scores = np.array([.1, .4, .3, .8])
        values = metric_values(labels, scores, .5, .5)
        self.assertEqual(values['fpr_resolution'], .5)
        self.assertEqual(values['operating_fpr'], 0.)
        self.assertEqual(values['operating_tpr'], .5)
        self.assertEqual(values['tpr_at_1pct_fpr'], .5)

    def test_paired_bootstrap_identical_scores_has_zero_difference(self):
        labels = np.tile([0, 1], 10)
        scores = np.linspace(0, 1, 20)
        comparison = paired_auc(labels, scores, scores, count=20)
        self.assertEqual(comparison['auc_difference'], 0.)
        self.assertEqual(comparison['difference_ci_low'], 0.)
        self.assertEqual(comparison['difference_ci_high'], 0.)

    def test_analysis_emits_disagreement_examples_for_both_datasets(self):
        from src.extension_analysis import OUTPUT, additional_tables
        measurements = pd.read_csv(OUTPUT / 'metrics.csv')
        predictions = pd.read_csv(OUTPUT / 'predictions.csv')
        with tempfile.TemporaryDirectory() as folder:
            with patch('src.extension_analysis.OUTPUT', Path(folder)):
                additional_tables(measurements, predictions, pd.DataFrame(), count=10)
            examples = pd.read_csv(Path(folder) / 'disagreement_examples.csv')
            self.assertEqual(set(examples.dataset), {'gsm8k', 'ag_news'})
            self.assertTrue(examples.minority_votes.gt(0).all())
            self.assertFalse(examples.duplicated(['dataset', 'example_id']).any())


if __name__ == '__main__':
    unittest.main()
