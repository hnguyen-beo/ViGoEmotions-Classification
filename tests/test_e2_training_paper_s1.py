"""Exercise shared E1/E2 training, portable run inputs and test-only restoration."""
import csv
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import XLMRobertaConfig, XLMRobertaModel

from vigoemotions_classifications.paper_s1.dataset import build_loaders
from vigoemotions_classifications.paper_s1.label_embeddings import (
    load_label_embeddings, tensor_sha256, texts_sha256,
)
from vigoemotions_classifications.paper_s1.model import build_model
from vigoemotions_classifications.paper_s1.preprocessing import ROOT, sha256_file, verify_data
from vigoemotions_classifications.paper_s1.trainer import evaluate_saved, fit, set_seed

SEMANTIC = 'vigoemotions_classifications.paper_s1.label_semantic'
TRAINER = 'vigoemotions_classifications.paper_s1.trainer'


class Tokenizer:
    is_fast = False

    def encode_plus(self, text, **kwargs):
        ids = [0, 4 + int(text), 2] + [1] * (kwargs['max_length'] - 3)
        return {'input_ids': torch.tensor([ids]),
                'attention_mask': torch.tensor([[1, 1, 1] + [0] * (len(ids) - 3)])}


class E2TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        set_seed(42)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / 'inputs'
        self.inputs.mkdir()
        self.data = self.root / 'data'
        self.data.mkdir()
        self.mapping = {'happy': 0, 'sad': 1, 'calm': 2}
        self.config = json.loads((ROOT / 'configs/e2_paper_s1.json').read_text())
        self.config.update(num_labels=3, max_length=8, batch_size=2, num_workers=0,
                           epochs=2, device='cpu', projection_dim=None, head_dropout=0.)
        descriptions = ['Vui vẻ.', 'Buồn bã.', 'Bình thản.']
        self.csv = self.inputs / 'descriptions.csv'
        with self.csv.open('w', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['label_id', 'label_name', 'description_vi'])
            writer.writerows((i, name, text) for i, (name, text) in
                             enumerate(zip(self.mapping, descriptions)))
        self.sources = self.inputs / 'sources.md'
        self.sources.write_text('Fixture source.\n')
        vectors = torch.randn(3, 8)
        metadata = {
            'format_version': 1, 'experiment': 'E2_paper_s1', 'descriptions_version': 'descriptions_v1',
            'backbone': self.config['backbone'], 'model_revision': self.config['model_revision'],
            'tokenizer_revision': self.config['model_revision'], 'tokenizer_use_fast': False,
            'pooling': 'pooler_output', 'num_labels': 3, 'max_length': 8, 'padding': 'max_length',
            'normalization': 'author_cell_15', 'segmentation': 'pyvi.ViTokenizer.tokenize',
            'dtype': 'float32', 'frozen': True, 'truncated_label_ids': [], 'hidden_size': 8,
            'seed': 42, 'token_lengths': [5, 5, 5], 'config_sha256': '0' * 64,
            'mapping_sha256': '0' * 64, 'descriptions_sha256': sha256_file(self.csv),
            'sources_sha256': sha256_file(self.sources), 'embeddings_sha256': tensor_sha256(vectors),
            **{f'{key}_sha256': texts_sha256(descriptions) for key in
               ('descriptions_vi', 'normalized_texts', 'model_texts')},
        }
        self.artifact = self.inputs / 'labels.pt'
        torch.save({'embeddings': vectors, 'label_mapping': self.mapping,
                    'label_names': list(self.mapping), 'descriptions_vi': descriptions,
                    'normalized_texts': descriptions, 'model_texts': descriptions,
                    'metadata': metadata}, self.artifact)
        self.config.update(embeddings_path=str(self.artifact), descriptions_path=str(self.csv),
                           sources_path=str(self.sources))
        labels = [[1, 0, 1], [0, 1, 0], [1, 1, 0], [1, 0, 0]]
        for split in ('train', 'validation', 'test'):
            rows = [dict(id=f'{split}-{i}', model_text=str(i), labels=y) for i, y in enumerate(labels)]
            (self.data / f'{split}.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
        (self.data / 'label_mapping.json').write_text(json.dumps(self.mapping))
        manifest = {'scenario': 1, 'reference_revision': self.config['reference_revision'],
                    'files_sha256': {p.name: sha256_file(p) for p in self.data.iterdir()}}
        (self.data / 'manifest.json').write_text(json.dumps(manifest))
        self.manifest = verify_data(self.data)
        self.addCleanup(patch.stopall)
        patch('vigoemotions_classifications.paper_s1.dataset.AutoTokenizer.from_pretrained',
              return_value=Tokenizer()).start()
        patch(f'{SEMANTIC}.AutoConfig.from_pretrained').start()
        self.encoders = []

        def encoder(*args, **kwargs):
            model = XLMRobertaModel(XLMRobertaConfig(
                vocab_size=20, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                intermediate_size=16, max_position_embeddings=32, pad_token_id=1,
                hidden_dropout_prob=0., attention_probs_dropout_prob=0.))
            self.encoders.append(model)
            return model, {'missing_keys': ['pooler.dense.weight', 'pooler.dense.bias']}

        self.encoder_factory = patch(f'{SEMANTIC}.AutoModel.from_pretrained', side_effect=encoder).start()
        self.run = self.root / 'run'

    def train(self):
        loaders = build_loaders(self.data, self.config, splits=('train', 'validation'))
        model = build_model(self.config, mapping=self.mapping, local_files_only=True)
        self.original_e = model.head.label_embeddings.clone()
        with redirect_stdout(io.StringIO()):
            result = fit(model, loaders['train'], loaders['validation'], self.config, self.run,
                         self.mapping, data_manifest=self.manifest)
        torch.testing.assert_close(model.head.label_embeddings, self.original_e, rtol=0, atol=0)
        return model, result

    def test_first_run_config_preserves_every_e1_protocol_setting(self):
        e1 = json.loads((ROOT / 'configs/e1_paper_s1.json').read_text())
        e2 = json.loads((ROOT / 'configs/e2_paper_s1.json').read_text())
        for key, value in e1.items():
            if key != 'experiment':
                self.assertEqual(e2[key], value, key)
        self.assertIsNone(e2['projection_dim'])
        self.assertEqual(e2['initial_scale'], 10.)

    def test_fit_saves_semantic_config_sources_and_frozen_e(self):
        model, result = self.train()
        saved = json.loads((self.run / 'config.json').read_text())
        self.assertEqual(saved['model_type'], 'label_semantic')
        self.assertEqual(saved['projection_dim'], 8)
        self.assertEqual(saved['threshold'], .5)
        for key in ('embeddings_path', 'descriptions_path', 'sources_path'):
            self.assertFalse(Path(saved[key]).is_absolute())
            self.assertTrue((self.run / saved[key]).is_file())
        provenance = json.loads((self.run / 'embedding_provenance.json').read_text())
        self.assertEqual(provenance['artifact_sha256'], sha256_file(self.artifact))
        state = torch.load(self.run / 'best_model.pt', weights_only=True)
        torch.testing.assert_close(state['head.label_embeddings'], self.original_e, rtol=0, atol=0)
        self.assertEqual(len(json.loads((self.run / 'history.json').read_text())), 2)
        self.assertTrue(1 <= result['best_epoch'] <= 2)
        self.assertFalse((self.run / 'test_evaluation').exists())
        self.assertIn('uv.lock', json.loads((self.run / 'code_sha256.json').read_text()))
        self.assertTrue((self.run / 'uv.lock').is_file())
        self.assertEqual(json.loads((self.run / 'model_summary.json').read_text())['parameters'],
                         sum(p.numel() for p in model.parameters()))
        with self.assertRaises(FileExistsError):
            self.train()

    def test_moved_run_evaluates_without_original_inputs_or_training(self):
        _, result = self.train()
        moved = self.root / 'another_machine' / 'run'
        moved.parent.mkdir()
        shutil.move(self.run, moved)
        shutil.rmtree(self.inputs)
        with patch(f'{TRAINER}.fit') as training, patch(f'{TRAINER}.get_scheduler') as scheduler, \
                patch('vigoemotions_classifications.paper_s1.dataset.build_loaders',
                      wraps=build_loaders) as loaders, \
                patch(f'{SEMANTIC}.load_label_embeddings', wraps=load_label_embeddings) as load_e:
            tested = evaluate_saved(moved, self.data, local_files_only=True)
            training.assert_not_called()
            scheduler.assert_not_called()
            self.assertEqual(loaders.call_args.kwargs['splits'], ('test',))
            self.assertEqual(load_e.call_count, 1)
        self.assertFalse(self.encoders[-1].training)
        self.assertTrue(all(p.grad is None for p in self.encoders[-1].parameters()))
        self.assertEqual(tested['best_epoch'], result['best_epoch'])
        self.assertEqual(tested['macro_f1'], result['macro_f1'])
        val = [json.loads(row)['probabilities'] for row in
               (moved / 'validation_predictions.jsonl').read_text().splitlines()]
        test = [json.loads(row)['probabilities'] for row in
                (moved / 'test_evaluation/test_predictions.jsonl').read_text().splitlines()]
        np.testing.assert_array_equal(val, test)
        self.assertEqual(json.loads((moved / 'test_evaluation/checkpoint.json').read_text())['model_type'],
                         'label_semantic')
        with self.assertRaises(FileExistsError):
            evaluate_saved(moved, self.data)

    def test_checkpoint_with_changed_e_is_rejected_before_evaluation(self):
        self.train()
        state = torch.load(self.run / 'best_model.pt', weights_only=True)
        state['head.label_embeddings'][0, 0] += 1
        torch.save(state, self.run / 'best_model.pt')
        with patch(f'{TRAINER}.run_epoch') as epoch, self.assertRaisesRegex(ValueError, 'Checkpoint label'):
            evaluate_saved(self.run, self.data)
        epoch.assert_not_called()
        self.assertFalse((self.run / 'test_evaluation').exists())

    def test_changed_artifact_is_rejected_before_evaluation(self):
        self.train()
        with (self.run / 'label_embeddings.pt').open('ab') as file:
            file.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'artifact/provenance'):
            evaluate_saved(self.run, self.data)

    def test_validation_tie_keeps_the_earlier_checkpoint(self):
        with patch(f'{TRAINER}.paper_metrics', return_value={'macro_f1': .25, 'weighted_f1': .3}):
            _, result = self.train()
        self.assertEqual(result['best_epoch'], 1)
        self.assertEqual(len(json.loads((self.run / 'history.json').read_text())), 2)

    def test_changed_threshold_or_warmup_is_rejected_before_writing_run(self):
        model = build_model(self.config, mapping=self.mapping)
        loaders = build_loaders(self.data, self.config)
        for change in ({'threshold': .6}, {'warmup_epochs': 0}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'Paper protocol'):
                fit(model, loaders['train'], loaders['validation'], {**self.config, **change},
                    self.run, self.mapping, data_manifest=self.manifest)
        self.assertFalse(self.run.exists())

    def test_changed_sources_or_description_version_fail_before_encoder_load(self):
        for change in ({'descriptions_version': 'other'}, {'sources_path': str(self.csv)},
                       {'descriptions_path': str(self.sources)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_model({**self.config, **change}, mapping=self.mapping)
        self.encoder_factory.assert_not_called()

    def test_unknown_type_and_mismatched_training_mapping_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown model_type'):
            build_model({**self.config, 'model_type': 'typo'}, mapping=self.mapping)
        model = build_model(self.config, mapping=self.mapping)
        loaders = build_loaders(self.data, self.config)
        with self.assertRaisesRegex(ValueError, 'mapping'):
            fit(model, loaders['train'], loaders['validation'], self.config, self.run,
                {'happy': 1, 'sad': 0, 'calm': 2}, data_manifest=self.manifest)
        self.assertFalse(self.run.exists())


if __name__ == '__main__':
    unittest.main()
