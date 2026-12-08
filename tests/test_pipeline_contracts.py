"""Regression checks for notebook inputs, training results and saved artifacts."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from vigoemotions_classifications.evaluation import (
    compute_metrics, compute_per_label_metrics, select_threshold,
)
from vigoemotions_classifications.preprocessing import load_mapping, multi_hot
from vigoemotions_classifications.trainer import fit, run_epoch, set_seed


class MappingTests(unittest.TestCase):
    def test_mapping_rejects_invalid_names_ids_and_structure(self):
        invalid = [
            {'a': 0.0, 'b': 1.0}, {'a': False, 'b': True},
            {'a': 0, 'b': 0}, {'a': 1}, {' ': 0}, {}, [0, 1], None,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'mapping.json'
            for mapping in invalid:
                with self.subTest(mapping=mapping):
                    path.write_text(json.dumps(mapping), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        load_mapping(path)

    def test_valid_mapping_and_raw_labels_preserve_id_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'mapping.json'
            path.write_text('{"b": 1, "a": 0}', encoding='utf-8')
            mapping = load_mapping(path)
        self.assertEqual(multi_hot(['b', 'b'], mapping), [0, 1])
        self.assertEqual(multi_hot('[0, 1]', mapping), [1, 1])
        with self.assertRaises(ValueError):
            multi_hot(['a'], {'a': 0.0})


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.targets = np.array([[1, 0], [0, 1], [1, 0]])
        self.probabilities = np.array([[.9, .1], [.2, .8], [.7, .3]])

    def test_known_metrics_and_mapping_order(self):
        metrics = compute_metrics(self.targets, self.probabilities)
        self.assertEqual(metrics['macro_f1'], 1.0)
        self.assertEqual(metrics['micro_f1'], 1.0)
        self.assertEqual(metrics['hamming_loss'], 0.0)
        per_label = compute_per_label_metrics(
            self.targets, self.probabilities, {'b': 1, 'a': 0},
        )
        self.assertEqual([row['label'] for row in per_label], ['a', 'b'])
        self.assertEqual([row['support'] for row in per_label], [2, 1])

    def test_incomplete_or_invalid_mapping_is_rejected(self):
        for mapping in ({'a': 0}, {'a': 0, 'b': 2}, {'a': 0.0, 'b': 1.0}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                compute_per_label_metrics(self.targets, self.probabilities, mapping)

    def test_shapes_targets_and_probabilities_are_validated(self):
        invalid = [
            ([1, 0], [.8, .1]), ([], []),
            (self.targets, [[.5, .5]]),
            ([[2, 0]], [[.8, .1]]),
            ([[1, 0]], [[np.nan, .1]]),
            ([[1, 0]], [[np.inf, .1]]),
            ([[1, 0]], [[1.2, -.1]]),
            ([[1, 0]], [['.8', '.1']]),
        ]
        for targets, probabilities in invalid:
            with self.subTest(targets=targets, probabilities=probabilities):
                with self.assertRaises(ValueError):
                    compute_metrics(targets, probabilities)

    def test_threshold_shapes_and_values(self):
        self.assertEqual(
            compute_metrics(self.targets, self.probabilities, [.5, .6])['macro_f1'],
            1.0,
        )
        for threshold in (np.nan, -0.1, 1.1, [.5], [[.5, .5]]):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                compute_metrics(self.targets, self.probabilities, threshold)

    def test_threshold_selection_and_invalid_candidates(self):
        self.assertEqual(select_threshold(self.targets, self.probabilities), .5)
        for candidates in ([], [.5, np.nan], [-.1], [1.1], [[.5]], ['.5']):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                select_threshold(self.targets, self.probabilities, candidates)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(.2)
        self.classifier = nn.Linear(2, 2)

    def forward(self, input_ids, attention_mask):
        return self.classifier(self.dropout(input_ids.float() * attention_mask))


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = {'epochs': 2, 'lr': .05, 'device': 'cpu', 'seed': 17}
        self.mapping = {'a': 0, 'b': 1}
        self.rows = [
            {'input_ids': torch.tensor(values), 'attention_mask': torch.ones(2),
             'labels': torch.tensor(labels, dtype=torch.float32), 'id': str(i)}
            for i, (values, labels) in enumerate([
                ([1, 0], [1, 0]), ([0, 1], [0, 1]),
                ([1, 1], [1, 1]), ([0, 0], [0, 0]),
            ])
        ]
        set_seed(self.config['seed'])
        self.model = TinyModel()

    def tearDown(self):
        self.tmp.cleanup()

    def loaders(self):
        return [DataLoader(self.rows, batch_size=2, shuffle=shuffle,
                           generator=torch.Generator().manual_seed(42))
                for shuffle in (True, False)]

    def train(self, model, loaders, out):
        with redirect_stdout(io.StringIO()):
            return fit(model, *loaders, self.config, out, mapping=self.mapping)

    def test_fit_returns_metadata_and_saves_consistent_validation_artifacts(self):
        initial = copy.deepcopy(self.model.state_dict())
        loaders = self.loaders()
        out = self.root / 'run'
        result = self.train(self.model, loaders, out)
        saved = json.loads((out / 'validation_metrics.json').read_text())
        thresholds = json.loads((out / 'thresholds.json').read_text())
        config = json.loads((out / 'config.json').read_text())
        self.assertEqual(result['threshold'], saved['threshold'])
        self.assertEqual(result['threshold'], thresholds['threshold'])
        self.assertIn(result['threshold'], thresholds['candidates'])
        self.assertEqual(thresholds['selected_on'], 'validation')
        self.assertEqual(config['seed'], 17)
        self.assertEqual(config['patience'], 3)
        self.assertEqual(config['weight_decay'], .01)
        self.assertTrue(Path(result['checkpoint_path']).is_file())
        self.assertEqual(Path(result['output_dir']), out)
        self.assertIn(result['best_epoch'], (1, 2))
        self.assertFalse(torch.equal(initial['classifier.weight'], self.model.classifier.weight))
        checkpoint = torch.load(result['checkpoint_path'], weights_only=True)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, checkpoint[key])
        _, targets, probabilities, ids = run_epoch(self.model, loaders[1], 'cpu')
        self.assertEqual(result['macro_f1'], compute_metrics(
            targets, probabilities, result['threshold'])['macro_f1'])
        predictions = [json.loads(line) for line in
                       (out / 'validation_predictions.jsonl').read_text().splitlines()]
        self.assertEqual([row['id'] for row in predictions], ids)
        self.assertEqual([row['predictions'] for row in predictions],
                         (probabilities >= result['threshold']).astype(int).tolist())
        self.assertEqual(len(json.loads((out / 'per_label_metrics.json').read_text())), 2)

    def test_existing_outputs_are_preserved(self):
        out = self.root / 'existing'
        out.mkdir()
        marker = out / 'config.json'
        marker.write_text('original experiment')
        with self.assertRaises(FileExistsError):
            self.train(self.model, self.loaders(), out)
        self.assertEqual(marker.read_text(), 'original experiment')
        self.assertEqual(list(out.iterdir()), [marker])

    def test_empty_existing_directory_is_allowed(self):
        out = self.root / 'empty'
        out.mkdir()
        self.train(self.model, self.loaders(), out)
        self.assertTrue((out / 'best_model.pt').exists())

    def test_seed_reproduces_training_despite_prior_rng_and_loader_use(self):
        other_model = copy.deepcopy(self.model)
        first_loaders, second_loaders = self.loaders(), self.loaders()
        next(iter(second_loaders[0]))
        self.train(self.model, first_loaders, self.root / 'first')
        torch.rand(50)
        self.train(other_model, second_loaders, self.root / 'second')
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, other_model.state_dict()[key], rtol=0, atol=0)
        self.assertEqual((self.root / 'first/history.json').read_text(),
                         (self.root / 'second/history.json').read_text())

    def test_invalid_config_does_not_create_output_directory(self):
        for changes in ({'epochs': 1.5}, {'patience': 0}, {'seed': True},
                        {'monitor_threshold': float('nan')}):
            with self.subTest(changes=changes):
                config = {**self.config, **changes}
                out = self.root / 'invalid'
                with self.assertRaises(ValueError):
                    fit(self.model, *self.loaders(), config, out, mapping=self.mapping)
                self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
