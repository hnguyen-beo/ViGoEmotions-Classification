"""E3 shared pipeline, portable provenance, tamper rejection and script entry points."""
import copy
import io
import json
import runpy
import shutil
import sys
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import test_e2_training_paper_s1 as e2_fixtures
from vigoemotions_classifications.paper_s1.correlation import (
    CORRELATION_VERSION, build_correlation_artifact, save_label_correlation,
)
from vigoemotions_classifications.paper_s1.dataset import build_loaders
from vigoemotions_classifications.paper_s1.model import build_model
from vigoemotions_classifications.paper_s1.preprocessing import ROOT, sha256_file, verify_data
from vigoemotions_classifications.paper_s1.trainer import evaluate_saved, fit, run_epoch

TRAINER = 'vigoemotions_classifications.paper_s1.trainer'
DATASET = 'vigoemotions_classifications.paper_s1.dataset'


class E3TrainingTests(unittest.TestCase):
    def setUp(self):
        # Reuse E2's CSV, fixed E and tiny encoder fixtures, without inheriting its tests.
        e2_fixtures.E2TrainingTests.setUp(self)
        self.config.update(experiment='E3_paper_s1', model_type='correlation_semantic',
                           correlation_version=CORRELATION_VERSION, correlation_alpha=.1)
        train = self.data / 'train.jsonl'
        rows = [json.loads(line) for line in train.read_text().splitlines()]
        for row in rows:
            row['split'] = 'train'
        train.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        self.manifest.update(normalization='author_cell_15', segmentation='pyvi.ViTokenizer.tokenize',
                             deduplication=False, splits={'train': {'rows': len(rows)}})
        self.manifest['files_sha256']['train.jsonl'] = sha256_file(train)
        (self.data / 'manifest.json').write_text(json.dumps(self.manifest))
        self.correlation_sources = self.inputs / 'correlation_sources.md'
        self.correlation_sources.write_text('Synthetic correlation fixture.\n')
        artifact = build_correlation_artifact(
            train, self.data / 'label_mapping.json', manifest_path=self.data / 'manifest.json',
            sources_path=self.correlation_sources)
        self.correlation_path = self.inputs / 'correlation.pt'
        save_label_correlation(artifact, self.correlation_path, mapping=self.mapping)
        self.config.update(correlation_path=str(self.correlation_path),
                           correlation_sources_path=str(self.correlation_sources))

    def train(self):
        loaders = build_loaders(self.data, self.config)
        model = build_model(self.config, mapping=self.mapping, local_files_only=True)
        before = {name: value.clone() for name, value in model.head.named_buffers()}
        with redirect_stdout(io.StringIO()):
            result = fit(model, loaders['train'], loaders['validation'], self.config, self.run,
                         self.mapping, data_manifest=self.manifest)
        for name, value in model.head.named_buffers():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        return model, result

    def cli(self, script, arguments):
        output = io.StringIO()
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]), \
                patch.object(sys, 'argv', [script, *map(str, arguments)]), redirect_stdout(output):
            runpy.run_path(str(ROOT / 'scripts' / script), run_name='__main__')
        return output.getvalue()

    def test_fit_saves_both_artifacts_sources_provenance_and_original_buffers(self):
        model, _ = self.train()
        saved = json.loads((self.run / 'config.json').read_text())
        self.assertEqual(saved['model_type'], 'correlation_semantic')
        self.assertEqual(saved['correlation_alpha'], .1)
        self.assertEqual(saved['correlation_version'], CORRELATION_VERSION)
        for key in ('embeddings_path', 'descriptions_path', 'sources_path',
                    'correlation_path', 'correlation_sources_path'):
            self.assertFalse(Path(saved[key]).is_absolute())
            self.assertEqual(sha256_file(self.run / saved[key]), sha256_file(self.config[key]))
        provenance = json.loads((self.run / 'correlation_provenance.json').read_text())
        self.assertEqual(provenance['artifact_sha256'], sha256_file(self.correlation_path))
        self.assertEqual(provenance['alpha'], .1)
        self.assertEqual(provenance['alpha_float32'], torch.tensor(.1).item())
        self.assertEqual(provenance['specification_sha256'], sha256_file(ROOT / 'docs/e3_paper_s1/README.md'))
        self.assertEqual(provenance['metadata']['train_sha256'], sha256_file(self.data / 'train.jsonl'))
        state = torch.load(self.run / 'best_model.pt', weights_only=True)
        for name, value in model.head.named_buffers():
            torch.testing.assert_close(state[f'head.{name}'], value, rtol=0, atol=0)
        self.assertTrue((self.run / 'embedding_provenance.json').is_file())
        self.assertFalse((self.run / 'test_evaluation').exists())
        with self.assertRaises(FileExistsError):
            self.train()

    def test_moved_run_restores_logits_without_sources_retraining_or_recomputing_pearson(self):
        source_config = self.inputs / 'config.json'
        source_config.write_text(json.dumps(self.config))
        self.config.update(source_config_path=str(source_config),
                           source_config_sha256=sha256_file(source_config))
        model, selected = self.train()
        probe = next(iter(build_loaders(self.data, self.config, splits=('validation',))['validation']))
        with torch.no_grad():
            expected_logits = model(input_ids=probe['input_ids'], attention_mask=probe['attention_mask'])
        destination = self.root / 'another_machine'
        destination.mkdir()
        moved = destination / 'moved_run'
        shutil.move(self.run, moved)
        moved_data = destination / 'data'
        shutil.move(self.data, moved_data)
        shutil.rmtree(self.inputs)
        self.assertFalse(source_config.exists())
        self.assertFalse(self.run.exists())
        self.assertFalse(self.data.exists())
        with patch(f'{TRAINER}.fit') as training, patch(f'{TRAINER}.get_scheduler') as scheduler, \
                patch(f'{DATASET}.build_loaders', wraps=build_loaders) as loaders, \
                patch('vigoemotions_classifications.paper_s1.correlation.compute_pearson',
                      side_effect=AssertionError('Do not recompute Pearson during evaluation')), \
                patch('vigoemotions_classifications.paper_s1.label_embeddings.build_label_embeddings',
                      side_effect=AssertionError('Do not encode descriptions during evaluation')), \
                chdir(destination):
            result = evaluate_saved('moved_run', 'data', local_files_only=True)
        training.assert_not_called()
        scheduler.assert_not_called()
        self.assertEqual(loaders.call_args.kwargs['splits'], ('test',))
        self.assertEqual(result['best_epoch'], selected['best_epoch'])
        self.assertEqual(result['macro_f1'], selected['macro_f1'])
        saved = json.loads((moved / 'config.json').read_text())
        restored = build_model(saved, mapping=self.mapping, base_dir=moved,
                               local_files_only=True).eval()
        restored.load_state_dict(torch.load(moved / 'best_model.pt', weights_only=True))
        with torch.no_grad():
            actual_logits = restored(input_ids=probe['input_ids'], attention_mask=probe['attention_mask'])
        torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)
        validation = [json.loads(row)['probabilities'] for row in
                      (moved / 'validation_predictions.jsonl').read_text().splitlines()]
        test = [json.loads(row)['probabilities'] for row in
                (moved / 'test_evaluation/test_predictions.jsonl').read_text().splitlines()]
        np.testing.assert_array_equal(test, validation)
        self.assertTrue(all(parameter.grad is None for parameter in self.encoders[-1].parameters()))
        checkpoint = json.loads((moved / 'test_evaluation/checkpoint.json').read_text())
        self.assertEqual(checkpoint['model_type'], 'correlation_semantic')
        self.assertEqual(checkpoint['correlation_alpha'], .1)
        self.assertEqual(checkpoint['correlation_artifact_sha256'], sha256_file(moved / 'label_correlation.pt'))
        with self.assertRaises(FileExistsError):
            evaluate_saved(moved, moved_data)

    def test_short_training_updates_weights_and_restores_selected_checkpoint_logits(self):
        loaders = build_loaders(self.data, self.config)
        model = build_model(self.config, mapping=self.mapping, local_files_only=True)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        with redirect_stdout(io.StringIO()):
            selected = fit(model, loaders['train'], loaders['validation'], self.config, self.run,
                           self.mapping, data_manifest=self.manifest)
        for name in ('bert.encoder.layer.0.attention.self.query.weight', 'bert.pooler.dense.weight',
                     'head.text_projection.weight', 'head.label_projection.weight', 'head.log_scale',
                     'head.bias'):
            self.assertFalse(torch.equal(dict(model.named_parameters())[name], before[name]), name)
        history = json.loads((self.run / 'history.json').read_text())
        self.assertEqual(len(history), self.config['epochs'])
        self.assertEqual(selected['best_epoch'], max(history, key=lambda row: row['macro_f1'])['epoch'])
        self.assertTrue(all(np.isfinite(row['train_loss']) and np.isfinite(row['val_loss'])
                            for row in history))
        saved = json.loads((self.run / 'config.json').read_text())
        restored = build_model(saved, mapping=self.mapping, base_dir=self.run,
                               local_files_only=True).eval()
        restored.load_state_dict(torch.load(self.run / 'best_model.pt', map_location='cpu', weights_only=True))
        probe = next(iter(loaders['validation']))
        inputs = {key: probe[key] for key in ('input_ids', 'attention_mask')}
        with torch.no_grad():
            expected, actual = model(**inputs), restored(**inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual.sigmoid(), expected.sigmoid(), rtol=0, atol=0)
        self.assertEqual(actual.shape, (self.config['batch_size'], self.config['num_labels']))

    def test_changed_or_missing_checkpoint_buffers_are_rejected_before_test_loading(self):
        self.train()
        original = torch.load(self.run / 'best_model.pt', weights_only=True)
        for name in ('label_embeddings', 'label_correlation', 'correlation_alpha'):
            for action in ('modify', 'remove', 'dtype'):
                with self.subTest(name=name, action=action):
                    state = copy.deepcopy(original)
                    key = f'head.{name}'
                    if action == 'modify':
                        state[key].add_(.2)
                    elif action == 'remove':
                        del state[key]
                    else:
                        state[key] = state[key].double()
                    torch.save(state, self.run / 'best_model.pt')
                    with patch(f'{DATASET}.build_loaders') as loaders, \
                            patch(f'{TRAINER}.run_epoch') as epoch, self.assertRaises(ValueError):
                        evaluate_saved(self.run, self.data)
                    loaders.assert_not_called()
                    epoch.assert_not_called()
                    self.assertFalse((self.run / 'test_evaluation').exists())

    def test_changed_run_correlation_sources_artifact_or_alpha_fail_before_encoder_loading(self):
        self.train()
        for filename in ('label_correlation.pt', 'correlation_sources.md', 'config.json'):
            with self.subTest(filename=filename):
                path = self.run / filename
                original = path.read_bytes()
                if filename == 'config.json':
                    config = json.loads(original)
                    config['correlation_alpha'] = .3
                    path.write_text(json.dumps(config))
                else:
                    path.write_bytes(original + b'changed')
                self.encoder_factory.reset_mock()
                with self.assertRaises(ValueError):
                    evaluate_saved(self.run, self.data)
                self.encoder_factory.assert_not_called()
                path.write_bytes(original)

    def test_training_rejects_correlation_from_a_different_train_manifest(self):
        model = build_model(self.config, mapping=self.mapping)
        train = self.data / 'train.jsonl'
        # Preserve supports while changing which labels co-occur in each row.
        rows = [json.loads(line) for line in train.read_text().splitlines()]
        rows[0]['labels'], rows[1]['labels'] = rows[1]['labels'], rows[0]['labels']
        train.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        self.manifest['files_sha256']['train.jsonl'] = sha256_file(train)
        (self.data / 'manifest.json').write_text(json.dumps(self.manifest))
        loaders = build_loaders(self.data, self.config)
        with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
            fit(model, loaders['train'], loaders['validation'], self.config, self.run,
                self.mapping, data_manifest=self.manifest)
        self.assertFalse(self.run.exists())

    def test_training_rejects_changed_alpha_version_and_buffers_before_creating_run(self):
        model = build_model(self.config, mapping=self.mapping)
        loaders = build_loaders(self.data, self.config)
        for change in ({'correlation_alpha': .3}, {'correlation_version': 'wrong'}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'config differ'):
                fit(model, loaders['train'], loaders['validation'], {**self.config, **change},
                    self.run, self.mapping, data_manifest=self.manifest)
            self.assertFalse(self.run.exists())
        with torch.no_grad():
            model.head.label_correlation.add_(.1)
        with self.assertRaisesRegex(ValueError, 'correlation buffer'):
            fit(model, loaders['train'], loaders['validation'], self.config, self.run,
                self.mapping, data_manifest=self.manifest)
        self.assertFalse(self.run.exists())

    def test_buffer_drift_during_training_is_rejected_before_checkpoint_save(self):
        def corrupt(model, *args, **kwargs):
            result = run_epoch(model, *args, **kwargs)
            if kwargs.get('optimizer') is not None:
                model.head.correlation_alpha.add_(.1)
            return result

        with patch(f'{TRAINER}.run_epoch', side_effect=corrupt), \
                self.assertRaisesRegex(ValueError, 'alpha buffer'):
            self.train()
        self.assertFalse((self.run / 'best_model.pt').exists())

    def test_e3_scripts_train_and_evaluate_with_alpha_override(self):
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(self.config))
        output = self.cli('train_e3_paper_s1.py', [
            '--config', config_path, '--data-dir', self.data, '--output-dir', self.run,
            '--device', 'cpu', '--local-files-only', '--alpha', '.3'])
        self.assertIn('Run saved:', output)
        saved = json.loads((self.run / 'config.json').read_text())
        self.assertEqual(saved['correlation_alpha'], .3)
        self.assertEqual(json.loads((self.run / 'source_config.json').read_text())['correlation_alpha'], .1)
        output = self.cli('evaluate_e3_paper_s1.py', [
            '--run-dir', self.run, '--data-dir', self.data, '--device', 'cpu', '--local-files-only'])
        self.assertIn('"split": "test"', output)
        self.assertTrue((self.run / 'test_evaluation/test_metrics.json').is_file())

    def test_e3_smoke_reads_only_train_and_writes_no_run(self):
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(self.config))
        with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]), \
                patch('train_paper_s1.build_loaders', wraps=build_loaders) as loaders:
            output = self.cli('train_e3_paper_s1.py', [
                '--config', config_path, '--data-dir', self.data, '--output-dir', self.run,
                '--device', 'cpu', '--local-files-only', '--smoke-test', '--alpha', '0'])
        self.assertIn('E3_paper_s1 smoke test passed', output)
        self.assertEqual(loaders.call_args.kwargs['splits'], ('train',))
        self.assertFalse(self.run.exists())

    def test_e1_e2_entry_points_still_smoke_train_and_evaluate(self):
        original_factory = self.encoder_factory.side_effect

        def factory(*args, **kwargs):
            result = original_factory(*args, **kwargs)
            return result if kwargs.get('output_loading_info') else result[0]

        self.encoder_factory.side_effect = factory
        for number, script, model_type in ((1, 'train_paper_s1.py', 'linear'),
                                            (2, 'train_e2_paper_s1.py', 'label_semantic')):
            config_path = self.root / f'e{number}.json'
            config_path.write_text(json.dumps({**self.config, 'experiment': f'E{number}_paper_s1',
                                               'model_type': model_type}))
            with self.subTest(script=script):
                output = self.cli(script, ['--config', config_path, '--data-dir', self.data,
                                           '--device', 'cpu', '--local-files-only', '--smoke-test'])
                self.assertIn(f'E{number}_paper_s1 smoke test passed', output)
                run = self.root / f'e{number}_run'
                self.cli(script, ['--config', config_path, '--data-dir', self.data,
                                  '--output-dir', run, '--device', 'cpu', '--local-files-only'])
                evaluate_script = 'evaluate_paper_s1.py' if number == 1 else 'evaluate_e2_paper_s1.py'
                output = self.cli(evaluate_script, ['--run-dir', run, '--data-dir', self.data,
                                                    '--device', 'cpu', '--local-files-only'])
                self.assertIn('"split": "test"', output)
                checkpoint = json.loads((run / 'test_evaluation/checkpoint.json').read_text())
                self.assertEqual(checkpoint['model_type'], model_type)

    def test_e3_entry_points_reject_e2_runs_and_invalid_alpha(self):
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(self.config))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli('train_e3_paper_s1.py', ['--config', config_path, '--data-dir', self.data,
                                             '--alpha', 'nan'])
        self.encoder_factory.assert_not_called()
        self.run.mkdir()
        (self.run / 'config.json').write_text(json.dumps({**self.config,
            'experiment': 'E2_paper_s1', 'model_type': 'label_semantic'}))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli('evaluate_e3_paper_s1.py', ['--run-dir', self.run])


if __name__ == '__main__':
    unittest.main()
