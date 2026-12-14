"""Known-answer Pearson, signed normalization, label identity and artifact checks.

All source files are temporary fixtures. No real dataset, encoder, network or
official correlation output is needed to run these tests.
"""
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from vigoemotions_classifications.paper_s1.correlation import (
    CORRELATION_VERSION, REFERENCE_REVISION, build_correlation_artifact,
    compute_pearson, load_label_correlation, normalize_signed_rows,
    save_label_correlation, validate_correlation_artifact,
)

MODULE = 'vigoemotions_classifications.paper_s1.correlation'


def sha256(content):
    return hashlib.sha256(content).hexdigest()


class PearsonTests(unittest.TestCase):
    def test_perfect_positive_negative_and_constant_labels_have_known_answers(self):
        labels = [[0, 0, 1, 0, 1], [0, 0, 1, 0, 1],
                  [1, 1, 0, 0, 1], [1, 1, 0, 0, 1]]
        expected = torch.tensor([
            [1, 1, -1, 0, 0], [1, 1, -1, 0, 0], [-1, -1, 1, 0, 0],
            [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
        ], dtype=torch.float64)
        actual = compute_pearson(labels)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual.dtype, torch.float64)
        self.assertEqual(actual.device.type, 'cpu')
        self.assertFalse(actual.requires_grad)
        self.assertTrue(torch.isfinite(actual).all())

    def test_unequal_support_has_nonperfect_correlations_with_known_magnitude(self):
        # Supports are 2, 3, 1; the last two columns are complements.
        labels = [[0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 0]]
        coefficient = 1 / math.sqrt(3)
        expected = torch.tensor([
            [1, coefficient, -coefficient],
            [coefficient, 1, -1], [-coefficient, -1, 1],
        ], dtype=torch.float64)
        torch.testing.assert_close(compute_pearson(labels), expected, rtol=1e-10, atol=1e-12)

    def test_independent_nonconstant_labels_have_zero_off_diagonal(self):
        labels = [[0, 0], [0, 1], [1, 0], [1, 1]]
        torch.testing.assert_close(compute_pearson(labels), torch.eye(2, dtype=torch.float64),
                                   rtol=0, atol=0)
        torch.testing.assert_close(normalize_signed_rows(compute_pearson(labels)),
                                   torch.zeros((2, 2)), rtol=0, atol=0)

    def test_single_label_and_all_constant_inputs(self):
        for labels, diagonal in (([[0], [1]], 1), ([[0], [0]], 0), ([[1], [1]], 0)):
            with self.subTest(labels=labels):
                pearson = compute_pearson(labels)
                torch.testing.assert_close(pearson, torch.tensor([[diagonal]], dtype=torch.float64),
                                           rtol=0, atol=0)
                torch.testing.assert_close(normalize_signed_rows(pearson), torch.zeros((1, 1)),
                                           rtol=0, atol=0)
        all_constant = compute_pearson([[0, 1], [0, 1], [0, 1]])
        torch.testing.assert_close(all_constant, torch.zeros((2, 2), dtype=torch.float64),
                                   rtol=0, atol=0)

    def test_matches_numpy_on_nonconstant_columns(self):
        labels = np.random.default_rng(2026).integers(0, 2, size=(41, 7))
        self.assertTrue(np.all(labels.min(axis=0) != labels.max(axis=0)))
        expected = np.corrcoef(labels, rowvar=False, dtype=np.float64)
        np.testing.assert_allclose(compute_pearson(labels).numpy(), expected,
                                   rtol=1e-10, atol=1e-12)

    def test_array_and_tensor_inputs_are_unchanged_and_do_not_create_gradients(self):
        array = np.array([[0, 1], [1, 0], [0, 1]], dtype=np.int64)
        tensor = torch.tensor(array, dtype=torch.float64, requires_grad=True)
        for labels in (array, tensor):
            with self.subTest(type=type(labels).__name__):
                before = labels.copy() if isinstance(labels, np.ndarray) else labels.detach().clone()
                actual = compute_pearson(labels)
                torch.testing.assert_close(actual, torch.tensor([[1, -1], [-1, 1]],
                                                                dtype=torch.float64))
                self.assertFalse(actual.requires_grad)
                if isinstance(labels, np.ndarray):
                    np.testing.assert_array_equal(labels, before)
                else:
                    torch.testing.assert_close(labels.detach(), before, rtol=0, atol=0)
                    self.assertIsNone(labels.grad)

    def test_invalid_multihot_inputs_are_rejected(self):
        invalid = [[], [0, 1], [[0, 1]], [[], []], [[0], [1, 0]],
                   [[0.5], [1]], [[-1], [0]], [[0], [2]],
                   [[float('nan')], [1]], [[0], [float('inf')]],
                   [['0'], ['1']], np.ones((2, 1), dtype=complex),
                   np.zeros((2, 1, 1))]
        for labels in invalid:
            with self.subTest(labels=repr(labels)), self.assertRaises(ValueError):
                compute_pearson(labels)


class SignedNormalizationTests(unittest.TestCase):
    def test_known_row_l1_values_keep_signs_and_can_be_asymmetric(self):
        # Absolute off-diagonal row sums are 3/4, 1/2, 1/4, 0.
        pearson = torch.tensor([
            [1, .5, -.25, 0], [.5, 1, 0, 0], [-.25, 0, 1, 0], [0, 0, 0, 1],
        ], dtype=torch.float64)
        before = pearson.clone()
        expected = torch.tensor([
            [0, 2 / 3, -1 / 3, 0], [1, 0, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 0],
        ], dtype=torch.float32)
        normalized = normalize_signed_rows(pearson)
        torch.testing.assert_close(normalized, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(normalized.abs().sum(dim=1), torch.tensor([1., 1., 1., 0.]))
        torch.testing.assert_close(normalized.diag(), torch.zeros(4), rtol=0, atol=0)
        torch.testing.assert_close(pearson, before, rtol=0, atol=0)
        self.assertFalse(torch.allclose(normalized, normalized.T))
        self.assertEqual(normalized.dtype, torch.float32)
        self.assertEqual(normalized.device.type, 'cpu')
        self.assertFalse(normalized.requires_grad)
        self.assertTrue(torch.isfinite(normalized).all())

    def test_zero_signed_sum_still_normalizes_by_absolute_sum(self):
        # Row 0 sums to zero after removing its diagonal, but its L1 sum is 1.
        pearson = np.array([[1, .5, -.5], [.5, 1, 0], [-.5, 0, 1]], dtype=np.float64)
        before = pearson.copy()
        expected = torch.tensor([[0, .5, -.5], [1, 0, 0], [-1, 0, 0]])
        torch.testing.assert_close(normalize_signed_rows(pearson), expected, rtol=0, atol=0)
        np.testing.assert_array_equal(pearson, before)

    def test_zero_and_diagonal_only_matrices_remain_zero(self):
        for matrix in (torch.zeros((3, 3)), torch.eye(3), [[0]], [[1]]):
            with self.subTest(matrix=matrix):
                normalized = normalize_signed_rows(matrix)
                torch.testing.assert_close(normalized, torch.zeros_like(normalized), rtol=0, atol=0)

    def test_invalid_pearson_matrices_are_rejected(self):
        invalid = [[], [1, 0], [[1, 0]], [[1, .2], [.1, 1]],
                   [[1, 1.01], [1.01, 1]], [[1, -1.01], [-1.01, 1]],
                   [[float('nan')]], [[float('inf')]], [['1']], [[1j]]]
        for matrix in invalid:
            with self.subTest(matrix=repr(matrix)), self.assertRaises(ValueError):
                normalize_signed_rows(matrix)


class CorrelationArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train = self.root / 'train.jsonl'
        self.mapping_path = self.root / 'label_mapping.json'
        self.manifest = self.root / 'manifest.json'
        self.sources = self.root / 'sources.md'
        self.output = self.root / 'correlation.pt'
        # Insertion order and alphabetic order both differ from label-ID order.
        self.mapping = {'one': 4, 'inverse': 2, 'zero': 3, 'z_first': 0, 'a_second': 1}
        self.labels = [[0, 0, 1, 0, 1], [0, 0, 1, 0, 1],
                       [1, 1, 0, 0, 1], [1, 1, 0, 0, 1]]
        self.sources.write_text('Synthetic correlation fixture.\n', encoding='utf-8')
        self.write_inputs()

    def write_inputs(self):
        rows = [dict(id=str(i), split='train', labels=vector)
                for i, vector in enumerate(self.labels)]
        self.train.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        self.mapping_path.write_text(json.dumps(self.mapping), encoding='utf-8')
        manifest = {
            'scenario': 1, 'reference_revision': REFERENCE_REVISION,
            'normalization': 'author_cell_15', 'segmentation': 'pyvi.ViTokenizer.tokenize',
            'deduplication': False, 'splits': {'train': {'rows': len(self.labels)}},
            'files_sha256': {'train.jsonl': sha256(self.train.read_bytes()),
                             'label_mapping.json': sha256(self.mapping_path.read_bytes()),
                             'validation.jsonl': '0' * 64, 'test.jsonl': '0' * 64},
        }
        self.manifest.write_text(json.dumps(manifest), encoding='utf-8')

    def build(self):
        return build_correlation_artifact(self.train, self.mapping_path,
                                          manifest_path=self.manifest, sources_path=self.sources)

    def load(self, **overrides):
        arguments = dict(mapping=self.mapping, train_path=self.train,
                         mapping_path=self.mapping_path, manifest_path=self.manifest,
                         sources_path=self.sources)
        arguments.update(overrides)
        return load_label_correlation(self.output, **arguments)

    def test_builder_records_known_support_constants_order_and_sources(self):
        artifact = self.build()
        self.assertEqual(artifact['label_names'], ['z_first', 'a_second', 'inverse', 'zero', 'one'])
        self.assertEqual(artifact['label_mapping'], self.mapping)
        self.assertEqual(artifact['support'], [2, 2, 2, 0, 4])
        self.assertEqual(artifact['metadata']['num_samples'], 4)
        self.assertEqual(artifact['metadata']['constant_label_ids'], [3, 4])
        self.assertEqual(artifact['metadata']['zero_row_ids'], [3, 4])
        self.assertEqual(artifact['metadata']['computed_on'], 'train')
        self.assertEqual(artifact['metadata']['correlation_version'], CORRELATION_VERSION)
        for field, path in (('train', self.train), ('mapping', self.mapping_path),
                            ('manifest', self.manifest), ('sources', self.sources)):
            self.assertEqual(artifact['metadata'][f'{field}_sha256'], sha256(path.read_bytes()))
        self.assertFalse(self.output.exists())
        # The manifest mentions evaluation files, but none exist or are read.
        self.assertFalse((self.root / 'validation.jsonl').exists())
        self.assertFalse((self.root / 'test.jsonl').exists())

    def test_asymmetric_normalized_artifact_is_valid_and_roundtrips(self):
        self.labels = [[0, 0, 0], [0, 0, 0], [1, 1, 0], [1, 1, 1]]
        self.mapping = {'third': 2, 'first': 0, 'second': 1}
        self.write_inputs()
        artifact = self.build()
        coefficient = 1 / math.sqrt(3)
        expected = torch.tensor([
            [0, 1 / (1 + coefficient), coefficient / (1 + coefficient)],
            [1 / (1 + coefficient), 0, coefficient / (1 + coefficient)],
            [.5, .5, 0],
        ])
        torch.testing.assert_close(artifact['normalized'], expected)
        self.assertFalse(torch.allclose(artifact['normalized'], artifact['normalized'].T))
        save_label_correlation(artifact, self.output, mapping=self.mapping)
        torch.testing.assert_close(self.load()['normalized'], expected)

    def test_independent_labels_record_zero_rows_without_constant_labels(self):
        self.labels = [[0, 0], [0, 1], [1, 0], [1, 1]]
        self.mapping = {'left': 0, 'right': 1}
        self.write_inputs()
        artifact = self.build()
        self.assertEqual(artifact['metadata']['constant_label_ids'], [])
        self.assertEqual(artifact['metadata']['zero_row_ids'], [0, 1])
        torch.testing.assert_close(artifact['normalized'], torch.zeros((2, 2)), rtol=0, atol=0)

    def test_cpu_weights_only_roundtrip_is_exact_and_portable(self):
        artifact = self.build()
        save_label_correlation(artifact, self.output, mapping=self.mapping)
        with patch(f'{MODULE}.torch.load', wraps=torch.load) as load:
            restored = self.load(artifact_sha256=sha256(self.output.read_bytes()))
        self.assertEqual(load.call_args.kwargs, {'map_location': 'cpu', 'weights_only': True})
        self.assertEqual(restored['metadata'], artifact['metadata'])
        for key in ('pearson', 'normalized'):
            torch.testing.assert_close(restored[key], artifact[key], rtol=0, atol=0)
        for path in (self.train, self.mapping_path, self.manifest, self.sources):
            path.unlink()
        moved = self.root / 'moved.pt'
        self.output.rename(moved)
        restored = load_label_correlation(moved, mapping=self.mapping)
        torch.testing.assert_close(restored['normalized'], artifact['normalized'], rtol=0, atol=0)

    def test_swapped_missing_and_malformed_mapping_are_rejected(self):
        artifact = self.build()
        invalid = [
            {**self.mapping, 'z_first': 1, 'a_second': 0},
            {'z_first': 0}, {**self.mapping, 'z_first': True},
            {**self.mapping, 'z_first': 99}, {**self.mapping, '': 0},
        ]
        for mapping in invalid:
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                validate_correlation_artifact(artifact, mapping=mapping)
        for field, value in (('label_names', list(reversed(artifact['label_names']))),
                              ('label_mapping', {**self.mapping, 'z_first': 1, 'a_second': 0})):
            changed = copy.deepcopy(artifact)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_correlation_artifact(changed, mapping=self.mapping)

    def test_config_version_reference_and_label_count_must_match(self):
        artifact = self.build()
        for config in ({'num_labels': 4}, {'correlation_version': 'other'},
                       {'reference_revision': 'a' * 40}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_correlation_artifact(artifact, mapping=self.mapping, config=config)

    def test_changed_tensor_and_file_hashes_are_rejected(self):
        artifact = self.build()
        save_label_correlation(artifact, self.output, mapping=self.mapping)
        with self.assertRaisesRegex(ValueError, 'file hash mismatch'):
            self.load(artifact_sha256='0' * 64)
        for key in ('pearson', 'normalized'):
            changed = copy.deepcopy(artifact)
            changed[key][0, 1] += .1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'tensor hash mismatch'):
                validate_correlation_artifact(changed, mapping=self.mapping)

    def test_bad_normalization_with_refreshed_hash_still_fails_math_checks(self):
        artifact = self.build()
        for problem in ('sign', 'diagonal', 'row_sum'):
            changed = copy.deepcopy(artifact)
            normalized = changed['normalized']
            if problem == 'sign':
                normalized[0, 1] *= -1
            elif problem == 'diagonal':
                normalized[0, 0] = .1
            else:
                normalized[0] *= .5
            changed['metadata']['normalized_sha256'] = sha256(normalized.numpy().tobytes())
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, 'Normalized correlation'):
                validate_correlation_artifact(changed, mapping=self.mapping)

    def test_constant_and_zero_row_metadata_must_match_the_matrices(self):
        artifact = self.build()
        for field in ('constant_label_ids', 'zero_row_ids'):
            changed = copy.deepcopy(artifact)
            changed['metadata'][field] = []
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                validate_correlation_artifact(changed, mapping=self.mapping)

    def test_changed_source_files_are_rejected_when_requested(self):
        save_label_correlation(self.build(), self.output, mapping=self.mapping)
        for path in (self.train, self.mapping_path, self.manifest, self.sources):
            original = path.read_bytes()
            path.write_bytes(original + b'\n')
            try:
                with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, 'source hash mismatch'):
                    self.load()
            finally:
                path.write_bytes(original)

    def test_builder_rejects_changed_train_bytes_and_wrong_manifest_count(self):
        original = self.train.read_bytes()
        self.train.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'checksum differs'):
            self.build()
        self.train.write_bytes(original)
        manifest = json.loads(self.manifest.read_text())
        manifest['splits']['train']['rows'] += 1
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'row count differs'):
            self.build()

    def test_save_never_overwrites_existing_artifact(self):
        artifact = self.build()
        self.output.write_bytes(b'keep original')
        with self.assertRaises(FileExistsError):
            save_label_correlation(artifact, self.output, mapping=self.mapping)
        self.assertEqual(self.output.read_bytes(), b'keep original')


if __name__ == '__main__':
    unittest.main()
