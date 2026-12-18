"""Strict runtime settings and E2/E3 parity through real optimizer updates."""
import importlib.util
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import torch

import test_e3_training_paper_s1 as fixtures
from vigoemotions_classifications.paper_s1.preprocessing import ROOT
from vigoemotions_classifications.paper_s1.trainer import (
    expected_reproducibility_settings, reproducibility_settings, set_seed,
)

spec = importlib.util.spec_from_file_location(
    'parity_check', ROOT / 'scripts/check_e2_e3_determinism_paper_s1.py')
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class DeterministicSettingsTests(unittest.TestCase):
    def test_e2_notebook_passes_workspace_config_to_training_process(self):
        notebook = json.loads((ROOT / 'notebooks/03b_training_semantic_paper_s1.ipynb').read_text())
        self.assertTrue(notebook['metadata']['kaggle']['isGpuEnabled'])
        sources = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        namespace = {}
        exec(next(source for source in sources if 'run_env = dict(os.environ,' in source), namespace)
        self.assertEqual(namespace['run_env']['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
        training = next(source for source in sources if 'scripts/train_e2_paper_s1.py' in source)
        self.assertIn('env=run_env', training)

    def test_seed_enables_strict_algorithms_and_default_workspace_before_cuda(self):
        with patch.dict(os.environ):
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
            with patch('torch.cuda.is_initialized', return_value=False):
                set_seed(42)
            self.assertEqual(reproducibility_settings(), expected_reproducibility_settings())
            self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())

    def test_late_workspace_configuration_and_invalid_workspace_fail(self):
        with patch.dict(os.environ):
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
            with patch('torch.cuda.is_initialized', return_value=True):
                with self.assertRaisesRegex(RuntimeError, 'restart'):
                    set_seed(42)
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = 'invalid'
            with self.assertRaisesRegex(ValueError, 'CUBLAS_WORKSPACE_CONFIG'):
                set_seed(42)


class TrainingParityTests(unittest.TestCase):
    def setUp(self):
        fixtures.E3TrainingTests.setUp(self)
        self.config.update(correlation_alpha=0., correlation_head='embedding_residual',
                           correlation_graph='signed', correlation_top_k=None,
                           head_dropout=.2, batch_size=1)
        self.e2_config = {key: value for key, value in self.config.items()
                          if not key.startswith('correlation_')}
        self.e2_config.update(experiment='E2_paper_s1', model_type='label_semantic')
        # Exercise dropout inside the encoder as well as in the semantic head.
        original_factory = self.encoder_factory.side_effect

        def encoder(*args, **kwargs):
            model, info = original_factory(*args, **kwargs)
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = .1
            return model, info

        self.encoder_factory.side_effect = encoder

    def test_dropout_gradients_and_adamw_updates_match_at_alpha_zero(self):
        with redirect_stdout(io.StringIO()):
            e2 = checker.training_trace(self.e2_config, self.data, self.mapping, steps=4)
            e3 = checker.training_trace(self.config, self.data, self.mapping, steps=4)
            repeated = checker.training_trace(self.e2_config, self.data, self.mapping, steps=4)
            nonzero = checker.training_trace({**self.config, 'correlation_alpha': .1},
                                             self.data, self.mapping, steps=4)
        self.assertEqual(e2, e3)
        self.assertEqual(e2, repeated)
        self.assertNotEqual(e2['initial_parameters'], e2['steps'][-1]['parameters_after_step'])
        self.assertNotEqual(e2['steps'][0]['logits'], nonzero['steps'][0]['logits'])

    def test_cli_writes_report_and_environment_in_training_artifact(self):
        e2_path, e3_path = self.root / 'e2.json', self.root / 'e3.json'
        e2_path.write_text(json.dumps(self.e2_config))
        e3_path.write_text(json.dumps(self.config))
        report_path = self.root / 'parity.json'
        output = fixtures.E3TrainingTests.cli(self, 'check_e2_e3_determinism_paper_s1.py', [
            '--e2-config', e2_path, '--e3-config', e3_path,
            '--data-dir', self.data, '--device', 'cpu', '--steps', '4', '--num-workers', '0',
            '--output-path', report_path, '--local-files-only'])
        report = json.loads(report_path.read_text())
        self.assertIn('PASS', output)
        self.assertTrue(report['passed'])
        self.assertEqual(report['e2'], report['e3_alpha_zero'])
        self.assertEqual(report['reproducibility'], expected_reproducibility_settings())
        fixtures.E3TrainingTests.train(self)
        environment = json.loads((self.run / 'environment.json').read_text())
        self.assertEqual(environment['reproducibility'], expected_reproducibility_settings())


if __name__ == '__main__':
    unittest.main()
