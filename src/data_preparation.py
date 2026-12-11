"""Deterministic membership assignment and an independent detector split.

All 300 assigned members are intentionally used for LM fine-tuning, including
members reserved for detector evaluation. The detector's calibration split is
distinct from its evaluation split; these are not LM train/validation splits.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from .config import Config, ROOT


def load_gsm8k():
    # Read the user's existing immutable Arrow files without changing their cache.
    old = Path.home() / '.cache/huggingface/datasets/openai___gsm8k/main/0.0.0'
    revision = Config().dataset_revision
    folder = old / revision
    if all((folder / f'gsm8k-{s}.arrow').exists() for s in ('train', 'test')):
        return DatasetDict({s: Dataset.from_file(str(folder / f'gsm8k-{s}.arrow'))
                            for s in ('train', 'test')})
    return load_dataset('openai/gsm8k', 'main', revision=revision)


def make_split(dataset, config):
    frame = dataset['test'].to_pandas()
    assert not frame.isna().any().any()
    assert not frame.question.duplicated().any()
    assert config.n_samples % 2 == 0
    assert 0 < config.calibration_per_class < config.n_samples // 2
    # Exactly preserves the sample and 300/300 allocation in the initial notebook.
    selected = frame.sample(n=config.n_samples, random_state=config.seed).copy()
    selected.insert(0, 'example_id', selected.index)
    selected = selected.reset_index(drop=True)
    selected['label'] = np.repeat([1, 0], config.n_samples // 2)
    selected['partition'] = 'evaluation'
    rng = np.random.default_rng(config.seed + 1)
    for label in (0, 1):
        indices = selected.index[selected.label == label].to_numpy()
        selected.loc[rng.choice(indices, config.calibration_per_class, replace=False),
                     'partition'] = 'calibration'
    selected['text'] = 'Question: ' + selected.question + '\nAnswer: ' + selected.answer
    selected['text_sha256'] = selected.text.map(lambda x: hashlib.sha256(x.encode()).hexdigest())
    validate_split(selected, config)
    return selected


def validate_split(frame, config):
    assert len(frame) == config.n_samples
    assert frame.example_id.is_unique and frame.text_sha256.is_unique
    assert set(frame.partition) == {'calibration', 'evaluation'}
    assert set(frame.label) == {0, 1}
    for label in (0, 1):
        group = frame[frame.label == label]
        assert len(group) == config.n_samples // 2
        assert (group.partition == 'calibration').sum() == config.calibration_per_class
    member_ids = set(frame.loc[frame.label == 1, 'example_id'])
    control_ids = set(frame.loc[frame.label == 0, 'example_id'])
    assert not member_ids & control_ids


def save_manifest(frame, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[['example_id', 'label', 'partition', 'text_sha256']].to_csv(path, index=False)


def text_for(row, mode='full', variant='original'):
    text = {'full': row['text'], 'question': row['question'], 'answer': row['answer']}[mode]
    if variant == 'format':
        text = ' '.join(text.split())
        if mode == 'full':
            text = text.replace('Question: ', 'Problem: ', 1).replace('Answer: ', 'Solution: ', 1)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(ROOT / 'results/main/split_manifest.csv'))
    args = parser.parse_args()
    frame = make_split(load_gsm8k(), Config())
    save_manifest(frame, args.output)
    print(frame.groupby(['partition', 'label']).size())


if __name__ == '__main__':
    main()
