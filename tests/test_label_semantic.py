"""Offline E2 checks using a real, small XLM-R encoder saved in a temporary folder."""
import copy
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import XLMRobertaConfig, XLMRobertaModel

from vigoemotions_classifications.models.label_semantic import (
    LabelSemanticHead, LabelSemanticModel,
)
from vigoemotions_classifications.trainer import fit, set_seed


class SemanticHeadTests(unittest.TestCase):
    def test_cosine_scale_and_bias_return_logits(self):
        head = LabelSemanticHead(2, torch.tensor([[2., 0.], [0., 3.]]), initial_scale=2)
        with torch.no_grad():
            head.text_projection.weight.copy_(torch.eye(2))
            head.label_projection.weight.copy_(torch.eye(2))
            head.bias.copy_(torch.tensor([.5, -.5]))
        actual = head(torch.tensor([[2., 0.], [1., 1.]]))
        expected = torch.tensor([[2.5, -.5], [math.sqrt(2) + .5, math.sqrt(2) - .5]])
        torch.testing.assert_close(actual, expected)

    def test_embeddings_are_an_independent_buffer_and_follow_dtype(self):
        source = torch.eye(2, requires_grad=True)
        head = LabelSemanticHead(2, source)
        with torch.no_grad():
            source.zero_()
        torch.testing.assert_close(head.label_embeddings, torch.eye(2))
        self.assertIn('label_embeddings', dict(head.named_buffers()))
        self.assertNotIn('label_embeddings', dict(head.named_parameters()))
        self.assertFalse(head.label_embeddings.requires_grad)
        head.double()
        self.assertEqual(head.label_embeddings.dtype, torch.float64)
        self.assertTrue(torch.isfinite(head(torch.ones(1, 2, dtype=torch.float64))).all())

    def test_invalid_embeddings_and_head_settings_are_rejected(self):
        for embeddings in (torch.ones(2), torch.ones(2, 3), torch.ones(2, 2, dtype=torch.int64),
                           torch.zeros(2, 2), torch.full((2, 2), float('nan')),
                           torch.full((2, 2), float('inf'))):
            with self.subTest(embeddings=embeddings), self.assertRaises(ValueError):
                LabelSemanticHead(2, embeddings)
        for options in ({'projection_dim': 0}, {'projection_dim': True},
                        {'initial_scale': 0}, {'initial_scale': float('inf')}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                LabelSemanticHead(2, torch.eye(2), **options)


class SemanticModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.backbone = str(cls.root / 'encoder')
        set_seed(42)
        encoder = XLMRobertaModel(XLMRobertaConfig(
            vocab_size=32, hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
            hidden_dropout_prob=.2, attention_probs_dropout_prob=.2,
        ))
        encoder.save_pretrained(cls.backbone)
        cls.mapping = {'joy': 0, 'sadness': 1, 'neutral': 2}
        cls.artifact = {
            'embeddings': torch.randn(3, 16, requires_grad=True),
            'label_mapping': cls.mapping,
            'label_names': list(cls.mapping),
            'metadata': {'backbone': cls.backbone, 'pooling': 'cls',
                         'num_labels': 3, 'hidden_size': 16,
                         'resolved_revision': None, 'requested_revision': 'local-test-revision'},
        }
        cls.artifact_path = cls.root / 'embeddings.pt'
        torch.save(cls.artifact, cls.artifact_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def model(self, **options):
        kwargs = {'backbone': self.backbone, 'num_labels': 3,
                  'embeddings_path': self.artifact_path, 'mapping': self.mapping,
                  'projection_dim': 8}
        return LabelSemanticModel(**(kwargs | options))

    def batch(self):
        return {'input_ids': torch.tensor([[0, 4, 5, 2, 1], [0, 6, 7, 8, 2]]),
                'attention_mask': torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])}

    def test_removing_pooler_preserves_pretrained_cls_and_logits(self):
        model = self.model().eval()
        reference = XLMRobertaModel.from_pretrained(self.backbone).eval()
        self.assertIsNone(model.encoder.pooler)
        self.assertFalse(any(name.startswith('encoder.pooler.') for name in model.state_dict()))
        with torch.no_grad():
            original_cls = reference(**self.batch()).last_hidden_state[:, 0, :]
            actual_cls = model.encoder(**self.batch()).last_hidden_state[:, 0, :]
            torch.testing.assert_close(actual_cls, original_cls, rtol=0, atol=0)
            torch.testing.assert_close(model(**self.batch()), model.head(original_cls),
                                       rtol=0, atol=0)

    def test_backward_updates_encoder_and_head_but_keeps_E_fixed(self):
        set_seed(7)
        model = self.model()
        self.assertEqual(model.revision, 'local-test-revision')
        fixed_E = model.head.label_embeddings.clone()
        before = model.head.text_projection.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        logits = model(**self.batch())
        self.assertEqual(tuple(logits.shape), (2, 3))
        loss = nn.BCEWithLogitsLoss()(logits, torch.tensor([[1., 0., 0.], [0., 1., 1.]]))
        loss.backward()
        for parameter in (model.encoder.embeddings.word_embeddings.weight,
                          model.head.text_projection.weight, model.head.label_projection.weight,
                          model.head.log_scale, model.head.bias):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertIsNone(model.head.label_embeddings.grad)
        optimizer.step()
        torch.testing.assert_close(model.head.label_embeddings, fixed_E, rtol=0, atol=0)
        self.assertFalse(torch.equal(before, model.head.text_projection.weight))

    def test_checkpoint_restores_embeddings_and_eval_predictions(self):
        model = self.model().eval()
        with torch.no_grad():
            expected = model(**self.batch())
            torch.testing.assert_close(model(**self.batch()), expected, rtol=0, atol=0)
        checkpoint = self.root / 'checkpoint.pt'
        torch.save(model.state_dict(), checkpoint)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.assertIn('head.label_embeddings', state)
        restored = self.model().eval()
        restored.load_state_dict(state)
        with torch.no_grad():
            torch.testing.assert_close(restored(**self.batch()), expected, rtol=0, atol=0)

    def test_artifact_mismatches_are_rejected(self):
        bad_path = self.root / 'bad_embeddings.pt'
        for key, value in (
            ('label_names', ['sadness', 'joy', 'neutral']),
            ('label_mapping', {'sadness': 0, 'joy': 1, 'neutral': 2}),
            ('embeddings', torch.ones(2, 16)),
            ('embeddings', torch.zeros(3, 16)),
            ('embeddings', torch.full((3, 16), float('nan'))),
            ('metadata', {**self.artifact['metadata'], 'pooling': 'mean'}),
        ):
            artifact = copy.deepcopy(self.artifact)
            artifact[key] = value
            torch.save(artifact, bad_path)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.model(embeddings_path=bad_path)
        for options in ({'mapping': {'joy': 1, 'sadness': 0, 'neutral': 2}},
                        {'backbone': 'different-backbone'}, {'revision': 'different-revision'},
                        {'num_labels': 2}, {'projection_dim': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.model(**options)

    def test_shared_trainer_completes_and_saves_fixed_embeddings(self):
        model = self.model()
        fixed_E = model.head.label_embeddings.clone()
        batch = self.batch()
        rows = [
            {'input_ids': batch['input_ids'][i], 'attention_mask': batch['attention_mask'][i],
             'labels': torch.tensor(labels), 'id': str(i)}
            for i, labels in enumerate([[1., 0., 0.], [0., 1., 1.]])
        ]
        train, val = (DataLoader(rows, batch_size=2) for _ in range(2))
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            result = fit(model, train, val,
                         {'epochs': 1, 'lr': .001, 'seed': 42, 'device': 'cpu'},
                         directory, mapping=self.mapping)
            self.assertTrue(math.isfinite(result['val_loss']))
            state = torch.load(result['checkpoint_path'], map_location='cpu', weights_only=True)
            torch.testing.assert_close(state['head.label_embeddings'], fixed_E, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
