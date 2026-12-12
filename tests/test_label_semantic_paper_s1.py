"""Check the cosine equation, fixed E, fine-tuning gradients, and checkpoint state."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import XLMRobertaConfig, XLMRobertaModel

from vigoemotions_classifications.paper_s1.label_embeddings import (
    DEFAULT_CONFIG, tensor_sha256, texts_sha256,
)
from vigoemotions_classifications.paper_s1.label_semantic import LabelSemanticHead, LabelSemanticModel
from vigoemotions_classifications.paper_s1.trainer import make_pos_weight, set_seed

MODULE = 'vigoemotions_classifications.paper_s1.label_semantic'


class SemanticHeadTests(unittest.TestCase):
    def test_equation_matches_hand_calculation_and_returns_logits(self):
        head = LabelSemanticHead(2, torch.eye(2), initial_scale=2.)
        with torch.no_grad():
            head.text_projection.weight.copy_(torch.eye(2))
            head.label_projection.weight.copy_(torch.eye(2))
            head.bias.copy_(torch.tensor([0.2, -0.3]))
        actual = head(torch.tensor([[1., 1.], [1., -1.]]))
        root_two = math.sqrt(2)
        expected = torch.tensor([[root_two + 0.2, root_two - 0.3],
                                 [root_two + 0.2, -root_two - 0.3]])
        torch.testing.assert_close(actual, expected)
        self.assertGreater(actual.max().item(), 1)
        self.assertLess(actual.min().item(), 0)
        self.assertIsNone(head.text_projection.bias)
        self.assertIsNone(head.label_projection.bias)

    def test_e_is_a_persistent_buffer_and_does_not_alias_the_input(self):
        source = torch.eye(3, requires_grad=True)
        head = LabelSemanticHead(3, source)
        expected = source.detach().clone()
        with torch.no_grad():
            source.add_(1)
        torch.testing.assert_close(head.label_embeddings, expected, rtol=0, atol=0)
        self.assertIn('label_embeddings', dict(head.named_buffers()))
        self.assertNotIn('label_embeddings', dict(head.named_parameters()))
        self.assertIn('label_embeddings', head.state_dict())
        self.assertFalse(head.label_embeddings.requires_grad)
        head(torch.randn(2, 3)).sum().backward()
        self.assertIsNone(source.grad)
        self.assertIsNone(head.label_embeddings.grad)

    def test_rejects_invalid_dimensions_scale_and_vectors(self):
        for kwargs in ({'hidden_size': 0}, {'projection_dim': 0}, {'projection_dim': True},
                       {'initial_scale': 0}, {'initial_scale': -1}, {'initial_scale': True},
                       {'initial_scale': float('nan')}, {'initial_scale': float('inf')},
                       {'initial_scale': 1e-100}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LabelSemanticHead(label_embeddings=torch.eye(2), **{'hidden_size': 2, **kwargs})
        for embeddings in (torch.zeros(2, 2), torch.ones(2, 3),
                           torch.full((2, 2), float('nan')), torch.ones(2, 2, dtype=torch.int64)):
            with self.subTest(embeddings=embeddings), self.assertRaises(ValueError):
                LabelSemanticHead(2, embeddings)
        head = LabelSemanticHead(2, torch.eye(2))
        with self.assertRaises(ValueError):
            head(torch.ones(2, 3))

    def test_overflowed_or_underflowed_scale_is_rejected_without_clamping(self):
        head = LabelSemanticHead(2, torch.eye(2))
        for value in (-1000., 1000., float('nan')):
            with torch.no_grad():
                head.log_scale.fill_(value)
            with self.subTest(log_scale=value), self.assertRaisesRegex(ValueError, 'finite and positive'):
                head(torch.ones(1, 2))


class SemanticModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        set_seed(42)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = json.loads(DEFAULT_CONFIG.read_text())
        self.config.update(num_labels=3, head_dropout=0.2, projection_dim=6, initial_scale=10.)
        self.mapping = {'happy': 0, 'sad': 1, 'calm': 2}
        vectors = torch.randn(3, 8)
        texts = ['Vui vẻ.', 'Buồn bã.', 'Bình thản.']
        metadata = {
            'format_version': 1, 'experiment': 'E2_paper_s1', 'descriptions_version': 'fixture',
            'backbone': self.config['backbone'], 'model_revision': self.config['model_revision'],
            'tokenizer_revision': self.config['model_revision'], 'tokenizer_use_fast': False,
            'pooling': 'pooler_output', 'num_labels': 3, 'max_length': 200,
            'padding': 'max_length', 'normalization': 'author_cell_15',
            'segmentation': 'pyvi.ViTokenizer.tokenize', 'dtype': 'float32', 'frozen': True,
            'truncated_label_ids': [], 'hidden_size': 8, 'seed': 42, 'token_lengths': [5, 5, 5],
            **{key: '0' * 64 for key in ('config_sha256', 'mapping_sha256',
                                       'descriptions_sha256', 'sources_sha256')},
            'embeddings_sha256': tensor_sha256(vectors),
            **{f'{key}_sha256': texts_sha256(texts) for key in
               ('descriptions_vi', 'normalized_texts', 'model_texts')},
        }
        self.artifact_path = self.root / 'labels.pt'
        torch.save({'embeddings': vectors, 'label_mapping': self.mapping,
                    'label_names': list(self.mapping), 'descriptions_vi': texts,
                    'normalized_texts': texts, 'model_texts': texts,
                    'metadata': metadata}, self.artifact_path)
        self.inputs = {'input_ids': torch.tensor([[0, 4, 5, 2, 1], [0, 6, 7, 2, 1], [0, 8, 9, 2, 1]]),
                       'attention_mask': torch.tensor([[1, 1, 1, 1, 0]] * 3)}

    def encoder(self, hidden_size=8):
        return XLMRobertaModel(XLMRobertaConfig(
            vocab_size=20, hidden_size=hidden_size, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=16, max_position_embeddings=32,
            pad_token_id=1, hidden_dropout_prob=0., attention_probs_dropout_prob=0.,
        ))

    def model(self, encoder=None, **config):
        return LabelSemanticModel({**self.config, **config}, mapping=self.mapping,
                                  embeddings_path=self.artifact_path,
                                  encoder=self.encoder() if encoder is None else encoder)

    def test_gradients_and_adamw_update_backbone_and_entire_head_but_not_e(self):
        model = self.model().train()
        targets = torch.tensor([[1, 0, 1], [0, 1, 0], [1, 1, 0]], dtype=torch.float64)
        criterion = nn.BCEWithLogitsLoss(pos_weight=make_pos_weight(targets))
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        e_before = model.head.label_embeddings.clone()
        output = model(**self.inputs)
        self.assertEqual(output.shape, (3, 3))
        loss = criterion(output, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        for prefix in ('bert.encoder.', 'bert.pooler.', 'head.text_projection.',
                       'head.label_projection.', 'head.log_scale', 'head.bias'):
            self.assertTrue(any(p.grad.norm() > 0 for name, p in model.named_parameters()
                                if name.startswith(prefix)), prefix)
        optimizer.step()
        for name, parameter in model.head.named_parameters():
            self.assertFalse(torch.equal(parameter.detach(), before[f'head.{name}']), name)
        self.assertFalse(torch.equal(model.bert.pooler.dense.weight,
                                     before['bert.pooler.dense.weight']))
        self.assertFalse(torch.equal(model.bert.encoder.layer[0].attention.self.query.weight,
                                     before['bert.encoder.layer.0.attention.self.query.weight']))
        self.assertFalse(any(p is model.head.label_embeddings for group in optimizer.param_groups
                             for p in group['params']))
        self.assertIsNone(model.head.label_embeddings.grad)
        torch.testing.assert_close(model.head.label_embeddings, e_before, rtol=0, atol=0)
        self.assertGreater(model.head.log_scale.exp().item(), 0)

    def test_pooler_and_text_dropout_are_used(self):
        class Encoder(nn.Module):
            config = SimpleNamespace(hidden_size=8)

            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(pooler_output=torch.ones(len(input_ids), 8),
                                       last_hidden_state=torch.full((*input_ids.shape, 8), 999.))

        model = self.model(encoder=Encoder()).eval()
        torch.testing.assert_close(model(**self.inputs), model.head(torch.ones(3, 8)))
        model.drop.p = 1.
        model.train()
        torch.testing.assert_close(model(**self.inputs), model.head.bias.expand(3, -1))

    def test_weights_only_checkpoint_restores_e_and_eval_predictions(self):
        model = self.model().eval()
        with torch.no_grad():
            expected = model(**self.inputs)
        path = self.root / 'checkpoint.pt'
        torch.save(model.state_dict(), path)
        restored = self.model().eval()
        with torch.no_grad():
            restored.head.label_embeddings.add_(5)
        self.artifact_path.unlink()
        restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.assertIn('head.label_embeddings', restored.state_dict())
        torch.testing.assert_close(restored.head.label_embeddings, model.head.label_embeddings,
                                   rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(restored(**self.inputs), expected, rtol=0, atol=0)

    def test_wrong_mapping_dimensions_revision_and_options_are_rejected(self):
        with patch(f'{MODULE}.AutoModel.from_pretrained') as download:
            with self.assertRaisesRegex(ValueError, 'mapping/order'):
                LabelSemanticModel(self.config, mapping={'happy': 1, 'sad': 0, 'calm': 2},
                                   embeddings_path=self.artifact_path)
            for options in ({'projection_dim': -1}, {'initial_scale': 0}, {'head_dropout': 1.}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    LabelSemanticModel({**self.config, **options}, mapping=self.mapping,
                                       embeddings_path=self.artifact_path)
            download.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'hidden_size'):
            self.model(encoder=self.encoder(hidden_size=4))
        encoder = self.encoder()
        encoder.config._commit_hash = 'a' * 40
        with self.assertRaisesRegex(ValueError, 'revision'):
            self.model(encoder=encoder)

    def test_missing_pooler_is_rejected(self):
        class Encoder(nn.Module):
            config = SimpleNamespace(hidden_size=8)

            def forward(self, **kwargs):
                return SimpleNamespace(pooler_output=None)

        with self.assertRaisesRegex(ValueError, 'requires pooler_output'):
            self.model(encoder=Encoder())(**self.inputs)

    def test_encoder_initialization_precedes_random_head_initialization(self):
        seen = []

        def factory(*args, **kwargs):
            seen.append(torch.randn(4))
            return self.encoder(), {'missing_keys': ['pooler.dense.weight']}

        set_seed(42)
        expected = torch.randn(4)
        set_seed(42)
        with patch(f'{MODULE}.AutoConfig.from_pretrained'), \
                patch(f'{MODULE}.AutoModel.from_pretrained', side_effect=factory):
            model = LabelSemanticModel(self.config, mapping=self.mapping,
                                       embeddings_path=self.artifact_path, local_files_only=True)
        torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)
        self.assertEqual(model.encoder_loading_info['missing_keys'], ['pooler.dense.weight'])


if __name__ == '__main__':
    unittest.main()
