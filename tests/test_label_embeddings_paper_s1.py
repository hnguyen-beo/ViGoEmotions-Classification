"""Embedding identity, provenance, frozen inference, and failure-path checks."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from vigoemotions_classifications.paper_s1.label_embeddings import (
    DEFAULT_CONFIG, build_label_embeddings, load_label_descriptions, load_label_embeddings,
    validate_embedding_artifact,
)

MODULE = 'vigoemotions_classifications.paper_s1.label_embeddings'


class Tokenizer:
    is_fast = False

    def __init__(self):
        self.ids = {}
        self.overlength = False

    def __call__(self, texts, **kwargs):
        values = []
        for text in texts:
            label_id = self.ids.setdefault(text, len(self.ids))
            values.append([0, label_id + 4, 2] + ([5] * 20 if self.overlength else []))
        if 'return_tensors' not in kwargs:
            return {'input_ids': values}
        size = kwargs['max_length']
        return {'input_ids': torch.tensor([v + [1] * (size - len(v)) for v in values]),
                'attention_mask': torch.tensor([[1] * len(v) + [0] * (size - len(v)) for v in values])}


class Encoder(nn.Module):
    def __init__(self, revision):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4, _commit_hash=revision)
        self.weight = nn.Parameter(torch.randn(4))
        self.dropout = nn.Dropout(0.9)
        self.calls = []
        self.no_pooler = False

    def forward(self, input_ids, attention_mask, return_dict):
        self.calls.append((self.training, torch.is_grad_enabled()))
        pool = self.dropout(input_ids[:, 1, None].float() * self.weight)
        return SimpleNamespace(pooler_output=None if self.no_pooler else pool,
                               last_hidden_state=torch.full((*input_ids.shape, 4), 999.))


class LabelEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mapping = {'happy': 0, 'sad': 1}
        self.mapping_path = self.root / 'mapping.json'
        self.mapping_path.write_text(json.dumps(self.mapping))
        self.descriptions = self.root / 'descriptions.csv'
        self.write_csv([['0', 'happy', 'Cảm thấy vui vẻ.'], ['1', 'sad', 'Cảm thấy buồn bã.']])
        self.config = json.loads(DEFAULT_CONFIG.read_text())
        self.config.update(num_labels=2, max_length=8)
        self.config_path = self.root / 'config.json'
        self.config_path.write_text(json.dumps(self.config))
        self.sources = self.root / 'sources.md'
        self.sources.write_text('Test source fixture.\n')
        self.output = self.root / 'embeddings.pt'
        self.tokenizer = Tokenizer()
        self.models = []
        self.no_pooler = False

    def write_csv(self, rows, header=None):
        with self.descriptions.open('w', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(header or ['label_id', 'label_name', 'description_vi'])
            writer.writerows(rows)

    def build(self, **overrides):
        def model_factory(*args, **kwargs):
            model = Encoder(self.config['model_revision'])
            model.no_pooler = self.no_pooler
            self.models.append(model)
            return model, {'missing_keys': ['pooler.dense.weight'], 'unexpected_keys': [],
                           'mismatched_keys': [], 'error_msgs': []}

        with patch(f'{MODULE}.AutoTokenizer.from_pretrained', return_value=self.tokenizer), \
                patch(f'{MODULE}.AutoConfig.from_pretrained'), \
                patch(f'{MODULE}.AutoModel.from_pretrained', side_effect=model_factory):
            return build_label_embeddings(
                self.mapping_path, self.descriptions, overrides.pop('output_path', self.output),
                config_path=self.config_path, sources_path=self.sources,
                batch_size=1, local_files_only=True, **overrides,
            )

    def test_frozen_pooler_inference_and_weights_only_roundtrip(self):
        artifact = self.build()
        model = self.models[0]
        self.assertEqual(model.calls, [(False, False), (False, False)])
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        torch.testing.assert_close(artifact['embeddings'][0], model.weight.detach() * 4)
        self.assertFalse(artifact['embeddings'].requires_grad)
        self.assertEqual(artifact['metadata']['loading_info']['missing_keys'], ['pooler.dense.weight'])
        loaded = load_label_embeddings(self.output, mapping=self.mapping, config=self.config,
                                       descriptions_path=self.descriptions)
        torch.testing.assert_close(loaded['embeddings'], artifact['embeddings'], rtol=0, atol=0)
        self.assertEqual(loaded['label_names'], ['happy', 'sad'])
        self.assertEqual(loaded['metadata']['token_lengths'], [3, 3])

    def test_seeded_initialization_reproduces_embeddings(self):
        first = self.build(seed=42)
        second = self.build(output_path=self.root / 'second.pt', seed=42)
        third = self.build(output_path=self.root / 'third.pt', seed=43)
        torch.testing.assert_close(first['embeddings'], second['embeddings'], rtol=0, atol=0)
        self.assertFalse(torch.equal(first['embeddings'], third['embeddings']))

    def test_csv_rejects_missing_duplicate_reordered_and_malformed_labels(self):
        bad_rows = [
            [['0', 'happy', 'Vui.']],
            [['0', 'happy', 'Vui.'], ['0', 'happy', 'Buồn.']],
            [['1', 'sad', 'Buồn.'], ['0', 'happy', 'Vui.']],
            [['0', 'happy', 'Vui.'], ['1', 'other', 'Buồn.']],
            [['0', 'happy', 'Vui.'], ['1', 'sad', 'Vui.']],
            [['0', 'happy', ''], ['1', 'sad', 'Buồn.']],
            [['0', 'happy', 'Vui.', 'extra'], ['1', 'sad', 'Buồn.']],
        ]
        for rows in bad_rows:
            with self.subTest(rows=rows):
                self.write_csv(rows)
                with self.assertRaises(ValueError):
                    load_label_descriptions(self.mapping_path, self.descriptions)

    def test_duplicates_after_normalization_fail_before_loading_model(self):
        self.write_csv([['0', 'happy', 'VUI!!!'], ['1', 'sad', 'vui!!!']])
        with self.assertRaisesRegex(ValueError, 'Duplicate normalized_texts'):
            self.build()
        self.assertEqual(self.models, [])

    def test_long_descriptions_and_fast_tokenizer_fail_before_loading_model(self):
        self.tokenizer.overlength = True
        with self.assertRaisesRegex(ValueError, 'would be truncated'):
            self.build()
        self.tokenizer.overlength = False
        self.tokenizer.is_fast = True
        with self.assertRaisesRegex(ValueError, 'slow tokenizer'):
            self.build()
        self.assertEqual(self.models, [])
        self.assertFalse(self.output.exists())

    def test_existing_artifact_is_never_overwritten(self):
        self.output.write_bytes(b'existing artifact')
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(self.output.read_bytes(), b'existing artifact')
        self.assertEqual(self.models, [])

    def test_missing_pooler_is_not_silently_replaced_by_first_token(self):
        self.no_pooler = True
        with self.assertRaisesRegex(ValueError, 'requires pooler_output'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_wrong_mapping_and_revision_are_rejected_on_load(self):
        self.build()
        with self.assertRaisesRegex(ValueError, 'mapping/order'):
            load_label_embeddings(self.output, mapping={'happy': 1, 'sad': 0}, config=self.config)
        for override in ({'model_revision': 'a' * 40}, {'max_length': 9}, {'backbone': 'other'}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                load_label_embeddings(self.output, mapping=self.mapping, config={**self.config, **override})

    def test_changed_csv_and_corrupt_artifact_are_rejected(self):
        artifact = self.build()
        with self.descriptions.open('a') as file:
            file.write('\n')
        with self.assertRaisesRegex(ValueError, 'CSV differs'):
            load_label_embeddings(self.output, mapping=self.mapping, config=self.config,
                                  descriptions_path=self.descriptions)
        for problem in ('row_order', 'tensor_hash', 'nan', 'zero', 'dtype', 'pooling', 'text_hash'):
            changed = copy.deepcopy(artifact)
            if problem == 'row_order':
                changed['label_names'].reverse()
            elif problem == 'tensor_hash':
                changed['embeddings'][0, 0] += 1
            elif problem == 'nan':
                changed['embeddings'][0, 0] = float('nan')
            elif problem == 'zero':
                changed['embeddings'][0].zero_()
            elif problem == 'dtype':
                changed['embeddings'] = changed['embeddings'].double()
            elif problem == 'pooling':
                changed['metadata']['pooling'] = 'cls'
            else:
                changed['model_texts'][0] += ' changed'
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                validate_embedding_artifact(changed, mapping=self.mapping, config=self.config)


if __name__ == '__main__':
    unittest.main()
