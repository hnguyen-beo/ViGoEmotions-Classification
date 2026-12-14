"""E3 residual equation, E2 equivalence, fixed buffers and fine-tuning gradients.

All artifacts are temporary fixtures and the encoder is a tiny local XLM-R;
these tests require neither downloads nor the real train/validation/test data.
"""
import copy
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

from vigoemotions_classifications.paper_s1.correlation import (
    CORRELATION_VERSION, build_correlation_artifact, save_label_correlation,
)
from vigoemotions_classifications.paper_s1.correlation_semantic import (
    CorrelationSemanticHead, CorrelationSemanticModel,
)
from vigoemotions_classifications.paper_s1.label_embeddings import (
    DEFAULT_CONFIG, tensor_sha256, texts_sha256,
)
from vigoemotions_classifications.paper_s1.label_semantic import LabelSemanticHead, LabelSemanticModel
from vigoemotions_classifications.paper_s1.preprocessing import sha256_file
from vigoemotions_classifications.paper_s1.trainer import make_pos_weight, set_seed

MODULE = 'vigoemotions_classifications.paper_s1.correlation_semantic'


class CorrelationSemanticHeadTests(unittest.TestCase):
    def test_signed_residual_precedes_projection_and_matches_hand_calculation(self):
        embeddings = torch.tensor([[2., 0.], [0., 3.], [1., 1.]])
        # Asymmetric, signed, row-L1 matrix: catches transposing or clipping C.
        correlation = torch.tensor([[0., 2 / 3, -1 / 3], [1., 0., 0.], [-1., 0., 0.]])
        head = CorrelationSemanticHead(2, embeddings, correlation, .5,
                                       projection_dim=3, initial_scale=2.)
        with torch.no_grad():
            head.text_projection.weight.copy_(torch.tensor([[1., 0.], [0., 2.], [1., 1.]]))
            head.label_projection.weight.copy_(torch.tensor([[2., 0.], [0., 1.], [1., -1.]]))
            head.bias.copy_(torch.tensor([.2, -.3, .4]))
        enhanced = torch.tensor([[11 / 6, 5 / 6], [1., 3.], [0., 1.]])
        torch.testing.assert_close(head.effective_label_embeddings(), enhanced)
        seen = []
        hook = head.label_projection.register_forward_pre_hook(
            lambda module, args: seen.append(args[0].detach().clone()))
        self.addCleanup(hook.remove)
        actual = head(torch.tensor([[1., 2.], [-1., .5]]))
        # Independently calculate projected vectors and scalar cosine products.
        text_vectors = [[1., 4., 3.], [-1., 1., -.5]]
        label_vectors = [[11 / 3, 5 / 6, 1.], [2., 3., -2.], [0., 1., -1.]]
        expected = torch.tensor([
            [2 * sum(x * y for x, y in zip(t, q))
             / math.sqrt(sum(x * x for x in t) * sum(y * y for y in q)) + bias
             for q, bias in zip(label_vectors, [.2, -.3, .4])]
            for t in text_vectors])
        torch.testing.assert_close(seen[0], enhanced)
        torch.testing.assert_close(actual, expected)
        self.assertGreater(actual.max().item(), 1.)
        self.assertLess(actual.min().item(), 0.)
        self.assertIsNone(head.text_projection.bias)
        self.assertIsNone(head.label_projection.bias)
        torch.testing.assert_close(head.label_embeddings, embeddings, rtol=0, atol=0)

    def test_alpha_zero_uses_original_e_and_matches_e2_exactly(self):
        set_seed(42)
        embeddings = torch.randn(3, 8)
        e2 = LabelSemanticHead(8, embeddings, projection_dim=5).eval()
        e3 = CorrelationSemanticHead(8, embeddings, torch.tensor(
            [[0., .5, -.5], [1., 0., 0.], [-1., 0., 0.]]), 0., projection_dim=5).eval()
        result = e3.load_state_dict(e2.state_dict(), strict=False)
        self.assertEqual(set(result.missing_keys), {'label_correlation', 'correlation_alpha'})
        self.assertFalse(result.unexpected_keys)
        self.assertIs(e3.effective_label_embeddings(), e3.label_embeddings)
        features = torch.randn(4, 8)
        with torch.no_grad():
            torch.testing.assert_close(e3(features), e2(features), rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in e2.parameters()),
                         sum(p.numel() for p in e3.parameters()))

    def test_buffers_are_cloned_persistent_and_detached_from_inputs(self):
        embeddings = torch.eye(2, requires_grad=True)
        correlation = torch.tensor([[0., 1.], [-1., 0.]], requires_grad=True)
        head = CorrelationSemanticHead(2, embeddings, correlation, .1)
        before = {name: value.clone() for name, value in head.named_buffers()}
        with torch.no_grad():
            embeddings.add_(3)
            correlation.zero_()
        for name, value in head.named_buffers():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            self.assertIn(name, head.state_dict())
            self.assertNotIn(name, dict(head.named_parameters()))
            self.assertFalse(value.requires_grad)
            self.assertEqual(value.dtype, torch.float32)
        self.assertEqual(set(before), {'label_embeddings', 'label_correlation', 'correlation_alpha'})
        self.assertEqual(head.correlation_alpha.ndim, 0)
        self.assertEqual(head.correlation_alpha.item(), torch.tensor(.1).item())
        features = torch.tensor([[1., 2.], [-2., 1.]], requires_grad=True)
        head(features).sum().backward()
        self.assertGreater(features.grad.norm().item(), 0)
        self.assertIsNone(embeddings.grad)
        self.assertIsNone(correlation.grad)
        for value in head.buffers():
            self.assertIsNone(value.grad)

    def test_invalid_alpha_and_normalized_correlation_are_rejected(self):
        for alpha in (None, True, -.1, 1.01, '0.1', float('nan'), float('inf')):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(ValueError, 'correlation_alpha'):
                CorrelationSemanticHead(2, torch.eye(2), torch.zeros(2, 2), alpha)
        invalid = [torch.zeros(3, 3), torch.zeros(2), torch.eye(2),
                   torch.zeros(2, 2, dtype=torch.int64), torch.full((2, 2), float('nan')),
                   torch.tensor([[0., float('inf')], [1., 0.]]),
                   torch.tensor([[0., .5], [1., 0.]]), torch.zeros(2, 2).to_sparse()]
        for correlation in invalid:
            with self.subTest(correlation=correlation), self.assertRaises(ValueError):
                CorrelationSemanticHead(2, torch.eye(2), correlation, .1)
        # Zero rows and L=1 are valid, including both alpha endpoints.
        for alpha in (0., 1.):
            head = CorrelationSemanticHead(2, torch.ones(1, 2), torch.zeros(1, 1), alpha)
            torch.testing.assert_close(head.effective_label_embeddings(), torch.ones(1, 2))

    def test_zero_or_nonfinite_residual_is_rejected_without_changing_alpha(self):
        correlation = torch.tensor([[0., -1.], [-1., 0.]])
        with self.assertRaisesRegex(ValueError, "E' must be finite and nonzero"):
            CorrelationSemanticHead(2, torch.ones(2, 2), correlation, 1.)
        huge = torch.full((2, 2), torch.finfo(torch.float32).max)
        with self.assertRaisesRegex(ValueError, "E' must be finite and nonzero"):
            CorrelationSemanticHead(2, huge, -correlation, 1.)

    def test_forward_rejects_invalid_features_scale_and_logits(self):
        head = CorrelationSemanticHead(2, torch.eye(2), torch.zeros(2, 2), .1)
        with self.assertRaisesRegex(ValueError, 'shape'):
            head(torch.ones(1, 3))
        with self.assertRaisesRegex(ValueError, 'logits must be finite'):
            head(torch.full((1, 2), float('nan')))
        for scale in (-1000., 1000., float('nan')):
            with torch.no_grad():
                head.log_scale.fill_(scale)
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, 'finite and positive'):
                head(torch.ones(1, 2))


class CorrelationSemanticModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        set_seed(42)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mapping = {'calm': 2, 'happy': 0, 'sad': 1}
        self.config = json.loads(DEFAULT_CONFIG.read_text())
        self.config.update(experiment='E3_paper_s1', model_type='correlation_semantic',
                           num_labels=3, projection_dim=6, correlation_alpha=.1,
                           correlation_version=CORRELATION_VERSION, descriptions_version='fixture')
        vectors = torch.randn(3, 8)
        texts = ['Vui vẻ.', 'Buồn bã.', 'Bình thản.']
        metadata = {
            'format_version': 1, 'experiment': 'E2_paper_s1',
            'descriptions_version': self.config['descriptions_version'],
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
        self.embeddings_path = self.root / 'labels.pt'
        torch.save({'embeddings': vectors, 'label_mapping': self.mapping,
                    'label_names': ['happy', 'sad', 'calm'], 'descriptions_vi': texts,
                    'normalized_texts': texts, 'model_texts': texts,
                    'metadata': metadata}, self.embeddings_path)
        self.sources_path = self.root / 'sources.md'
        self.sources_path.write_text('Synthetic correlation fixture.\n')
        train = self.root / 'train.jsonl'
        labels = [[0, 0, 1], [0, 1, 1], [1, 1, 0], [1, 1, 0]]
        train.write_text(''.join(json.dumps(dict(id=str(i), split='train', labels=row)) + '\n'
                                 for i, row in enumerate(labels)))
        mapping_path = self.root / 'mapping.json'
        mapping_path.write_text(json.dumps(self.mapping))
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({
            'scenario': 1, 'reference_revision': self.config['reference_revision'],
            'normalization': 'author_cell_15', 'segmentation': 'pyvi.ViTokenizer.tokenize',
            'deduplication': False, 'splits': {'train': {'rows': len(labels)}},
            'files_sha256': {'train.jsonl': sha256_file(train),
                             'label_mapping.json': sha256_file(mapping_path)},
        }))
        artifact = build_correlation_artifact(train, mapping_path, manifest_path=manifest,
                                              sources_path=self.sources_path)
        self.correlation_path = self.root / 'correlation.pt'
        save_label_correlation(artifact, self.correlation_path, mapping=self.mapping)
        self.inputs = {'input_ids': torch.tensor([[0, 4, 5, 2, 1], [0, 6, 7, 2, 1],
                                                  [0, 8, 9, 2, 1]]),
                       'attention_mask': torch.tensor([[1, 1, 1, 1, 0]] * 3)}

    def encoder(self, hidden_size=8):
        return XLMRobertaModel(XLMRobertaConfig(
            vocab_size=20, hidden_size=hidden_size, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=16, max_position_embeddings=32,
            pad_token_id=1, hidden_dropout_prob=0., attention_probs_dropout_prob=0.,
        ))

    def model(self, encoder=None, **config):
        return CorrelationSemanticModel(
            {**self.config, **config}, mapping=self.mapping, embeddings_path=self.embeddings_path,
            correlation_path=self.correlation_path, correlation_sources_path=self.sources_path,
            encoder=self.encoder() if encoder is None else encoder)

    def test_alpha_zero_model_logits_match_e2_with_shared_weights_in_eval(self):
        e2 = LabelSemanticModel(self.config, mapping=self.mapping,
                                embeddings_path=self.embeddings_path, encoder=self.encoder()).eval()
        e3 = self.model(correlation_alpha=0.).eval()
        result = e3.load_state_dict(e2.state_dict(), strict=False)
        self.assertEqual(set(result.missing_keys),
                         {'head.label_correlation', 'head.correlation_alpha'})
        self.assertFalse(result.unexpected_keys)
        with torch.no_grad():
            torch.testing.assert_close(e3(**self.inputs), e2(**self.inputs), rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in e3.parameters()),
                         sum(p.numel() for p in e2.parameters()))
        self.assertEqual(e3.model_type, 'correlation_semantic')
        self.assertEqual(e3.model_config['experiment'], 'E3_paper_s1')

    def test_adamw_updates_encoder_and_entire_head_but_preserves_all_three_buffers(self):
        model = self.model().train()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        buffers = {name: b.clone() for name, b in model.head.named_buffers()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.01)
        targets = torch.tensor([[1, 0, 1], [0, 1, 0], [1, 1, 0]], dtype=torch.float64)
        output = model(**self.inputs)
        self.assertEqual(output.shape, (3, 3))
        loss = nn.BCEWithLogitsLoss(pos_weight=make_pos_weight(targets))(output, targets)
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
        for name in ('bert.pooler.dense.weight',
                     'bert.encoder.layer.0.attention.self.query.weight'):
            self.assertFalse(torch.equal(dict(model.named_parameters())[name], before[name]), name)
        for name, value in model.head.named_buffers():
            torch.testing.assert_close(value, buffers[name], rtol=0, atol=0)
            self.assertIsNone(value.grad)
            self.assertFalse(value.requires_grad)
            self.assertFalse(any(p is value for group in optimizer.param_groups for p in group['params']))

    def test_state_dict_restores_separate_buffers_and_eval_logits_without_original_artifacts(self):
        model = self.model().eval()
        expected = model(**self.inputs).detach()
        path = self.root / 'checkpoint.pt'
        torch.save(model.state_dict(), path)
        restored = self.model().eval()
        with torch.no_grad():
            for buffer in restored.head.buffers():
                buffer.zero_()
        self.embeddings_path.unlink()
        self.correlation_path.unlink()
        restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        for name, value in model.head.named_buffers():
            torch.testing.assert_close(dict(restored.head.named_buffers())[name], value, rtol=0, atol=0)
            self.assertIn(f'head.{name}', restored.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(restored(**self.inputs), expected, rtol=0, atol=0)

    def test_artifacts_options_and_degenerate_e_prime_fail_before_backbone_loading(self):
        arguments = dict(mapping=self.mapping, embeddings_path=self.embeddings_path,
                         correlation_path=self.correlation_path,
                         correlation_sources_path=self.sources_path)
        with patch(f'{MODULE}.AutoConfig.from_pretrained') as auto_config, \
                patch(f'{MODULE}.AutoModel.from_pretrained') as download:
            for config in ({'correlation_alpha': None}, {'correlation_alpha': True},
                           {'correlation_alpha': 1.1}, {'correlation_version': 'wrong'},
                           {'projection_dim': 0}, {'head_dropout': 1.}, {'initial_scale': 0}):
                with self.subTest(config=config), self.assertRaises(ValueError):
                    CorrelationSemanticModel({**self.config, **config}, **arguments)
            with self.assertRaisesRegex(ValueError, 'mapping/order'):
                CorrelationSemanticModel(self.config, **{**arguments,
                    'mapping': {'happy': 1, 'sad': 0, 'calm': 2}})
            artifact = torch.load(self.correlation_path, weights_only=True)
            original = copy.deepcopy(artifact)
            artifact['label_mapping'] = {'happy': 1, 'sad': 0, 'calm': 2}
            torch.save(artifact, self.correlation_path)
            with self.assertRaisesRegex(ValueError, 'mapping/order'):
                CorrelationSemanticModel(self.config, **arguments)
            torch.save(original, self.correlation_path)
            artifact = torch.load(self.embeddings_path, weights_only=True)
            artifact['embeddings'] = torch.arange(1., 25.).reshape(3, 8)
            artifact['embeddings'][2] = -(original['normalized'] @ artifact['embeddings'])[2]
            artifact['metadata']['embeddings_sha256'] = tensor_sha256(artifact['embeddings'])
            torch.save(artifact, self.embeddings_path)
            with self.assertRaisesRegex(ValueError, "E' must be finite and nonzero"):
                CorrelationSemanticModel({**self.config, 'correlation_alpha': 1.}, **arguments)
            auto_config.assert_not_called()
            download.assert_not_called()

    def test_correlation_preserves_e2_rng_and_encoder_before_head_initialization(self):
        def factory(*args, **kwargs):
            return self.encoder(), {'missing_keys': ['pooler.dense.weight']}

        with patch(f'{MODULE}.AutoConfig.from_pretrained'), \
                patch(f'{MODULE}.AutoModel.from_pretrained', side_effect=factory):
            set_seed(42)
            e2 = LabelSemanticModel(self.config, mapping=self.mapping,
                                    embeddings_path=self.embeddings_path, local_files_only=True)
            e2_rng = torch.get_rng_state().clone()
            set_seed(42)
            e3 = CorrelationSemanticModel(
                self.config, mapping=self.mapping, embeddings_path=self.embeddings_path,
                correlation_path=self.correlation_path, local_files_only=True)
            torch.testing.assert_close(torch.get_rng_state(), e2_rng, rtol=0, atol=0)
        self.assertEqual(e3.encoder_loading_info, e2.encoder_loading_info)
        for name, parameter in e2.named_parameters():
            torch.testing.assert_close(dict(e3.named_parameters())[name], parameter, rtol=0, atol=0)

    def test_pooler_dropout_and_encoder_validation_follow_e2(self):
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
        with self.assertRaisesRegex(ValueError, 'hidden_size'):
            self.model(encoder=self.encoder(hidden_size=4))
        encoder = self.encoder()
        encoder.config._commit_hash = 'a' * 40
        with self.assertRaisesRegex(ValueError, 'revision'):
            self.model(encoder=encoder)
        with patch.object(model.bert, 'forward', return_value=SimpleNamespace(pooler_output=None)), \
                self.assertRaisesRegex(ValueError, 'E3 requires pooler_output'):
            model(**self.inputs)


if __name__ == '__main__':
    unittest.main()
