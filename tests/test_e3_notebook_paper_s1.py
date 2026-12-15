"""Execute the Kaggle orchestration with tiny models, including deduplicated exports."""
import io
import json
import shutil
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import numpy as np

import test_e3_training_paper_s1 as e3_fixtures
from vigoemotions_classifications.paper_s1.preprocessing import ROOT
from vigoemotions_classifications.paper_s1.sweep import (
    repository_content_index, restore_run, select_alpha, sha256_file,
)
from vigoemotions_classifications.paper_s1.trainer import evaluate_saved

NOTEBOOK = ROOT / 'notebooks/03c_training_correlation_paper_s1.ipynb'


def cells():
    # Kaggle replaces cell IDs in downloaded executed notebooks. Preserve the
    # user's outputs and identify the six legacy code cells by their order.
    code = [cell for cell in json.loads(NOTEBOOK.read_text())['cells'] if cell['cell_type'] == 'code']
    return {name: ''.join(cell['source']) for name, cell in zip(
        ('configuration', 'setup', 'inputs', 'training', 'selection', 'evaluation'), code)}


class NotebookStructureTests(unittest.TestCase):
    def test_archived_notebook_retains_e2_dataset_and_legacy_protocol_defaults(self):
        notebook = json.loads(NOTEBOOK.read_text())
        e2 = json.loads((ROOT / 'notebooks/03b_training_semantic_paper_s1.ipynb').read_text())
        self.assertEqual(notebook['nbformat'], 4)
        self.assertEqual(notebook['metadata']['kaggle']['dataSources'], e2['metadata']['kaggle']['dataSources'])
        self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'nvidiaTeslaT4')
        self.assertTrue(notebook['metadata']['kaggle']['isInternetEnabled'])
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
        namespace = {}
        with redirect_stdout(io.StringIO()):
            exec(cells()['configuration'], namespace)
        self.assertEqual(namespace['SEED'], 42)
        self.assertEqual(namespace['ALPHAS'], (0., .1, .3, .5))
        with redirect_stdout(io.StringIO()):
            exec(cells()['evaluation'], namespace)
        self.assertFalse(namespace['EVALUATE_TEST'])
        self.assertEqual(len(notebook['cells']), len(e2['cells']))
        self.assertLessEqual(sum(len(cell['source']) for cell in notebook['cells']
                                 if cell['cell_type'] == 'code'), 110)
        self.assertEqual(namespace['DEVICE'], 'cuda')
        self.assertEqual(namespace['DATASET_URL'], 'https://www.kaggle.com/datasets/hgnyune/vigoemotions')
        for path in (namespace['repo_root'], namespace['train_python'],
                     Path(namespace['run_env']['HF_HOME']), Path(namespace['run_env']['UV_CACHE_DIR'])):
            self.assertTrue(path.is_relative_to('/tmp'))
            self.assertFalse(path.is_relative_to('/kaggle/working'))


class NotebookOrchestrationTests(unittest.TestCase):
    def setUp(self):
        e3_fixtures.E3TrainingTests.setUp(self)
        self.code = cells()
        self.namespace = {}
        with redirect_stdout(io.StringIO()):
            exec(self.code['configuration'], self.namespace)
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(self.config))
        self.output = self.root / 'output'
        self.output.mkdir()
        self.namespace.update(
            workspace=self.root / 'workspace', repo_root=ROOT, train_python=ROOT / '.venv/bin/python',
            config_path=config_path, DATA_DIR=self.data,
            EMBEDDINGS_PATH=self.artifact,
            OUTPUT_ROOT=self.output, DEVICE='cpu', NUM_WORKERS=0,
            source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        )
        self.repo_content = repository_content_index()
        self.calls = []

        def run_logged(arguments, log_path, **kwargs):
            arguments = list(map(str, arguments))
            script = Path(arguments[2]).name
            self.calls.append(arguments)
            output = e3_fixtures.E3TrainingTests.cli(self, script, arguments[3:])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(output)

        patch('vigoemotions_classifications.paper_s1.sweep.run_logged', side_effect=run_logged).start()
        real_run = subprocess.run

        def launch(arguments, **kwargs):
            arguments = list(map(str, arguments))
            if len(arguments) > 2 and Path(arguments[2]).name == 'run_e3_sweep_paper_s1.py':
                e3_fixtures.E3TrainingTests.cli(self, 'run_e3_sweep_paper_s1.py', arguments[3:])
                return subprocess.CompletedProcess(arguments, 0)
            return real_run(arguments, **kwargs)

        patch('subprocess.run', side_effect=launch).start()
        shared = self.namespace['workspace'] / 'shared/pearson_train_v1.pt'
        shared.parent.mkdir(parents=True)
        shutil.copyfile(self.correlation_path, shared)
        with patch('vigoemotions_classifications.paper_s1.sweep.E3Sweep.prepare'):
            exec(self.code['inputs'], self.namespace)

    def train_grid(self, alphas=(0., .1, .3, .5)):
        self.namespace['ALPHAS'] = alphas
        arguments = self.namespace['sweep_arguments']
        self.namespace['sweep_arguments'] = arguments[:arguments.index('--alphas') + 1] + list(map(str, alphas))
        with redirect_stdout(io.StringIO()):
            exec(self.code['training'], self.namespace)
        return json.loads((self.output / 'alpha_results.json').read_text())

    def test_four_alpha_grid_exports_complete_runs_and_validation_selection(self):
        results = self.train_grid()
        self.assertEqual(len(self.calls), 4)
        self.assertEqual([row['alpha'] for row in results], [0., .1, .3, .5])
        for row, arguments in zip(results, self.calls):
            self.assertEqual(arguments[arguments.index('--seed') + 1], '42')
            self.assertEqual(float(arguments[arguments.index('--alpha') + 1]), row['alpha'])
            exported = self.output / row['run_dir']
            saved = json.loads((exported / 'config.json').read_text())
            self.assertEqual(saved['epochs'], self.config['epochs'])
            self.assertEqual(saved['threshold'], .5)
            self.assertTrue((exported / 'best_model.pt').is_file())
            self.assertTrue((exported / 'validation_predictions.jsonl').is_file())
            self.assertTrue((exported / 'history.json').is_file())
            self.assertTrue((exported / 'embedding_provenance.json').is_file())
            self.assertTrue((exported / 'correlation_provenance.json').is_file())
        with redirect_stdout(io.StringIO()), patch('IPython.display.display'), patch('matplotlib.pyplot.show'):
            exec(self.code['selection'], self.namespace)
            exec(self.code['evaluation'], self.namespace)
        expected = min(results, key=lambda row: (-row['validation_macro_f1'], row['alpha']))
        selection = json.loads((self.output / 'selection.json').read_text())
        self.assertEqual(selection['alpha'], expected['alpha'])
        self.assertEqual(selection['selected_on'], 'validation')
        self.assertTrue(selection['full_grid_completed'])
        self.assertEqual(len(self.calls), 4)  # Test remains disabled.
        self.assertTrue((self.output / 'alpha_results.csv').is_file())
        self.assertTrue((self.output / 'alpha_comparison.png').is_file())
        with redirect_stdout(io.StringIO()), patch('IPython.display.display'):
            exec(self.code['evaluation'].replace('EVALUATE_TEST = False', 'EVALUATE_TEST = True'),
                 self.namespace)
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(Path(self.calls[-1][2]).name, 'evaluate_e3_paper_s1.py')
        tested = self.output / selection['run_dir'] / 'test_evaluation/test_metrics.json'
        self.assertEqual(json.loads(tested.read_text())['threshold'], .5)

    def test_export_omits_repo_files_and_restores_after_original_inputs_are_deleted(self):
        row = self.train_grid((.1,))[0]
        exported = self.output / row['run_dir']
        manifest = json.loads((exported / 'export_manifest.json').read_text())
        for name in ('pyproject.toml', 'uv.lock', '.python-version'):
            self.assertFalse((exported / name).exists())
            self.assertIn(name, manifest['repository_files'])
        for path in exported.rglob('*'):
            if path.is_file():
                self.assertNotIn(sha256_file(path), self.repo_content)
        expected = [json.loads(row)['probabilities'] for row in
                    (exported / 'validation_predictions.jsonl').read_text().splitlines()]
        shutil.rmtree(self.namespace['workspace'])
        shutil.rmtree(self.inputs)
        restored = restore_run(exported, self.root / 'another_machine/run')
        with redirect_stdout(io.StringIO()):
            result = evaluate_saved(restored, self.data, local_files_only=True)
        actual = [json.loads(row)['probabilities'] for row in
                  (restored / 'test_evaluation/test_predictions.jsonl').read_text().splitlines()]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(result['macro_f1'], row['validation_macro_f1'])

    def test_export_or_repository_reference_tampering_fails_before_restore(self):
        row = self.train_grid((.1,))[0]
        exported = self.output / row['run_dir']
        checkpoint = exported / 'best_model.pt'
        original_checkpoint = checkpoint.read_bytes()
        checkpoint.write_bytes(original_checkpoint + b'changed')
        target = self.root / 'restored'
        with self.assertRaisesRegex(ValueError, 'Hash'):
            restore_run(exported, target)
        self.assertFalse(target.exists())
        checkpoint.write_bytes(original_checkpoint)
        manifest_path = exported / 'export_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['repository_files']['pyproject.toml']['sha256'] = '0' * 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'Hash'):
            restore_run(exported, target)
        self.assertFalse(target.exists())

    def test_completed_runs_are_verified_and_skipped_without_retraining(self):
        original = self.train_grid((.1,))
        again = self.train_grid((.1,))
        once_more = self.train_grid((.1,))
        self.assertEqual(original, again)
        self.assertEqual(original, once_more)
        self.assertEqual(len(self.calls), 1)

    def test_selection_uses_full_precision_then_smallest_alpha_on_ties(self):
        common = dict(seed=42, best_epoch=1, validation_micro_f1=.6,
                      validation_loss=1., threshold=.5, checkpoint_sha256='0' * 64)
        for scores, expected in (((.6000000000002, .6000000000001, .6, .6), 0.),
                                 ((.6, .6, .7, .7), .3)):
            results = [{**common, 'alpha': alpha, 'validation_macro_f1': score,
                        'run_dir': f'runs/alpha_{alpha:g}'}
                       for alpha, score in zip((0., .1, .3, .5), scores)]
            selected = select_alpha(results, alphas=(0., .1, .3, .5), source_commit='fixture')
            self.assertEqual(selected['alpha'], expected)


if __name__ == '__main__':
    unittest.main()
