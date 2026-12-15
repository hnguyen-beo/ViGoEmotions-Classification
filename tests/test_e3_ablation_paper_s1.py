"""Execute graph/head comparisons, paired-seed selection and exported evaluation."""
import copy
import io
import json
import shutil
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import test_e3_training_paper_s1 as fixtures
from vigoemotions_classifications.paper_s1.preprocessing import ROOT
from vigoemotions_classifications.paper_s1.sweep import (
    E3AblationSweep, read_json, sha256_file, summarize_ablations,
)


class AblationSweepTests(unittest.TestCase):
    def setUp(self):
        fixtures.E3TrainingTests.setUp(self)
        self.config_path = self.root / 'v2.json'
        self.config_path.write_text(json.dumps(self.config))
        self.output = self.root / 'output'
        self.calls = []

        def run_logged(arguments, log_path, **kwargs):
            arguments = list(map(str, arguments))
            self.calls.append(arguments)
            output = fixtures.E3TrainingTests.cli(self, Path(arguments[2]).name, arguments[3:])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(output)

        patch('vigoemotions_classifications.paper_s1.sweep.run_logged', side_effect=run_logged).start()
        real_read = read_json

        def read(path):
            if Path(path) == ROOT / 'docs/e2_paper_s1/embedding_verification.json':
                return {'artifact_file_sha256': sha256_file(self.artifact)}
            return real_read(path)

        patch('vigoemotions_classifications.paper_s1.sweep.read_json', side_effect=read).start()

    def sweep(self, **kwargs):
        return E3AblationSweep(config_path=self.config_path, data_dir=self.data,
                               embeddings_path=self.artifact, correlation_path=self.correlation_path,
                               workspace=self.root / 'workspace', output_dir=self.output,
                               repo_root=ROOT, device='cpu', num_workers=0, **kwargs)

    def test_graph_stage_executes_four_distinct_variants_and_resumes_without_training(self):
        sweep = self.sweep()
        with redirect_stdout(io.StringIO()):
            sweep.prepare()
            results = sweep.train()
            again = sweep.train()
        self.assertEqual(results, again)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual([r['variant'] for r in results],
                         ['baseline', 'signed_residual', 'positive_residual', 'topk_residual'])
        self.assertEqual([r['correlation_graph'] for r in results],
                         ['signed', 'signed', 'positive', 'positive_topk'])
        self.assertEqual(results[0]['alpha'], 0.)
        self.assertTrue(all(r['alpha'] == .1 for r in results[1:]))
        for row in results:
            run = self.output / row['run_dir']
            self.assertFalse((run / 'test_evaluation').exists())
            self.assertTrue((run / 'export_manifest.json').exists())
            provenance = read_json(run / 'correlation_provenance.json')
            self.assertEqual(provenance['graph']['correlation_graph'], row['correlation_graph'])
        selected = read_json(self.output / 'selection.json')
        best = max(results, key=lambda r: r['validation_macro_f1'])
        self.assertEqual(selected['variant'], best['variant'])
        self.assertEqual(selected['criterion'], 'mean_macro_f1_across_seeds')
        self.assertTrue((self.output / 'ablation_results.csv').exists())
        self.assertIsNone(read_json(self.output / 'ablation_summary.json')[0]['macro_f1_std'])

    def test_head_stage_pairs_seeds_and_evaluates_all_selected_seed_checkpoints(self):
        sweep = self.sweep(stage='head', seeds=(42, 43), top_k=1)
        with redirect_stdout(io.StringIO()):
            sweep.prepare()
            rows = sweep.train()
        self.assertEqual(len(self.calls), 8)
        self.assertEqual(len(rows), 8)
        self.assertEqual({r['seed'] for r in rows}, {42, 43})
        summary = read_json(self.output / 'ablation_summary.json')
        self.assertTrue(all(row['num_seeds'] == 2 for row in summary))
        self.assertTrue(all(row['macro_f1_std'] is not None for row in summary))
        self.assertFalse(summary[-1]['selection_eligible'])
        for seed in (42, 43):
            def params(name):
                row = next(r for r in rows if r['variant'] == name and r['seed'] == seed)
                return read_json(self.output / row['run_dir'] / 'model_summary.json')['parameters']
            self.assertEqual(params('gated'), params('gated_shuffled'))
        selection = read_json(self.output / 'selection.json')
        self.assertNotEqual(selection['variant'], 'gated_shuffled')
        self.assertEqual(len(selection['runs']), 2)
        with redirect_stdout(io.StringIO()):
            metrics = sweep.evaluate()
        self.assertEqual(len(self.calls), 10)
        self.assertEqual([r['seed'] for r in metrics], [42, 43])
        self.assertTrue(all(r['split'] == 'test' and r['threshold'] == .5 for r in metrics))
        self.assertEqual(read_json(self.output / 'test_results.json'), metrics)

    def test_resume_rejects_changed_plan_and_evaluation_rejects_changed_selection(self):
        sweep = self.sweep()
        with redirect_stdout(io.StringIO()):
            sweep.prepare()
            sweep.train()
        with self.assertRaisesRegex(ValueError, 'plan changed'):
            self.sweep(top_k=1).train()
        selection_path = self.output / 'selection.json'
        selection = read_json(selection_path)
        selection['variant'] = 'unknown'
        selection_path.write_text(json.dumps(selection))
        with self.assertRaisesRegex(ValueError, 'Selection differs'):
            sweep.evaluate()
        self.assertEqual(len(self.calls), 4)

    def test_invalid_comparisons_fail_before_starting_training(self):
        for kwargs in ({'seeds': ()}, {'seeds': (42, 42)}, {'seeds': (True,)},
                       {'stage': 'unknown'}, {'head_graph': 'shuffled_positive_topk'},
                       {'top_k': 0}, {'gated_alpha': 0.}, {'residual_alpha': float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.sweep(**kwargs)
        self.assertEqual(self.calls, [])

    def test_v2_notebook_executes_graph_and_head_stages_without_test_by_default(self):
        notebook = read_json(ROOT / 'notebooks/03c_training_correlation_v2_paper_s1.ipynb')
        code = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']
                if cell['cell_type'] == 'code'}
        real_run = subprocess.run

        def launch(arguments, **kwargs):
            arguments = list(map(str, arguments))
            if len(arguments) > 2 and Path(arguments[2]).name == 'run_e3_ablation_paper_s1.py':
                fixtures.E3TrainingTests.cli(self, 'run_e3_ablation_paper_s1.py', arguments[3:])
                return subprocess.CompletedProcess(arguments, 0)
            return real_run(arguments, **kwargs)

        import matplotlib
        matplotlib.use('Agg')
        for stage in ('graph', 'head'):
            namespace = {}
            exec(code['configuration'], namespace)
            workspace = self.root / stage
            shared = workspace / 'shared/pearson_train_v1.pt'
            shared.parent.mkdir(parents=True)
            shutil.copyfile(self.correlation_path, shared)
            namespace.update(workspace=workspace, repo_root=ROOT,
                             train_python=ROOT / '.venv/bin/python', config_path=self.config_path,
                             DATA_DIR=self.data, EMBEDDINGS_PATH=self.artifact,
                             OUTPUT_ROOT=self.root / f'output_{stage}', DEVICE='cpu',
                             NUM_WORKERS=0, STAGE=stage)
            with patch('subprocess.run', side_effect=launch), redirect_stdout(io.StringIO()), \
                    patch('IPython.display.display'), patch('matplotlib.pyplot.show'):
                for name in ('inputs', 'training', 'selection', 'evaluation'):
                    exec(code[name], namespace)
            self.assertFalse(namespace['EVALUATE_TEST'])
            self.assertTrue((namespace['OUTPUT_ROOT'] / 'ablation_comparison.png').exists())
        self.assertEqual(len(self.calls), 8)


class AblationSelectionTests(unittest.TestCase):
    def setUp(self):
        self.variants = [('baseline', '', '', 0., True), ('gated', '', '', 1., True),
                         ('gated_shuffled', '', '', 1., False)]
        self.seeds = (42, 43)
        self.rows = []
        # The best single seed belongs to gated, but baseline has the better mean.
        for (name, _, _, _, eligible), scores in zip(self.variants, ((.61, .61), (.8, .4), (.9, .9))):
            for seed, score in zip(self.seeds, scores):
                self.rows.append({'variant': name, 'seed': seed, 'selection_eligible': eligible,
                                  'validation_macro_f1': score,
                                  **{f'validation_{key}': .5 for key in
                                     ('micro_f1', 'weighted_f1', 'macro_precision', 'macro_recall',
                                      'subset_accuracy', 'hamming_loss')}})

    def test_selects_configuration_mean_and_excludes_shuffled_control(self):
        _, selected = summarize_ablations(self.rows, self.variants, self.seeds)
        self.assertEqual(selected['variant'], 'baseline')
        self.assertEqual([r['seed'] for r in selected['runs']], [42, 43])

    def test_ties_prefer_baseline_and_missing_duplicate_nonfinite_runs_fail(self):
        tied = copy.deepcopy(self.rows)
        for row in tied:
            row['validation_macro_f1'] = .6
        _, selected = summarize_ablations(tied, self.variants, self.seeds)
        self.assertEqual(selected['variant'], 'baseline')
        invalid = [self.rows[:-1], [*self.rows, self.rows[0]]]
        nonfinite = copy.deepcopy(self.rows)
        nonfinite[0]['validation_macro_f1'] = float('nan')
        invalid.append(nonfinite)
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize_ablations(rows, self.variants, self.seeds)


if __name__ == '__main__':
    unittest.main()
