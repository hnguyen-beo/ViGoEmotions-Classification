"""Check the isolation and portability of the frozen correction experiment."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('probe', ROOT / 'scripts/run_frozen_correction_probe.py')
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(12, 4)

    def forward(self, input_ids, attention_mask, return_dict):
        mask = attention_mask.unsqueeze(-1)
        return SimpleNamespace(pooler_output=(self.embedding(input_ids) * mask).sum(1) / mask.sum(1))


class TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = TinyEncoder()
        self.drop = nn.Dropout(.9)
        self.head = nn.Linear(4, 3)


class FrozenProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_cache(self):
        generator = torch.Generator().manual_seed(9)
        return dict(features=torch.randn(32, 4, generator=generator),
                    base_logits=torch.randn(32, 3, generator=generator),
                    labels=torch.randint(0, 2, (32, 3), generator=generator).double(),
                    ids=list(range(32)))

    def test_caching_freezes_base_and_disables_dropout(self):
        model = TinyBase().train()
        rows = [dict(input_ids=torch.tensor([i % 10, (i + 1) % 10, 0]),
                     attention_mask=torch.tensor([1, 1, 0]), labels=torch.tensor([1., 0., 1.]), id=i)
                for i in range(7)]
        loader = DataLoader(rows, batch_size=3, shuffle=False)
        original = copy.deepcopy(model.state_dict())
        with contextlib.redirect_stdout(io.StringIO()):
            first = probe.cache_loader(model, loader, 'cpu')
            second = probe.cache_loader(model, loader, 'cpu')
        self.assertFalse(model.training)
        self.assertFalse(model.drop.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertEqual(first['ids'], list(range(7)))
        for key in ('features', 'base_logits', 'labels'):
            self.assertTrue(torch.equal(first[key], second[key]))
            self.assertFalse(first[key].requires_grad)
        for key in original:
            self.assertTrue(torch.equal(original[key], model.state_dict()[key]))

    def test_cached_branch_matches_existing_gated_head(self):
        from vigoemotions_classifications.paper_s1.correlation_semantic import GatedCorrelationSemanticHead
        from vigoemotions_classifications.paper_s1.label_semantic import LabelSemanticHead
        graph = torch.tensor([[0., 1., 0.], [.4, 0., .6], [0., 0., 0.]])
        embeddings = torch.randn(3, 4)
        head = GatedCorrelationSemanticHead(4, embeddings, graph, 1., graph=graph)
        correction = probe.FrozenCorrection(graph, 4)
        h = torch.randn(8, 4)
        with torch.no_grad():
            base = LabelSemanticHead.forward(head, h)
            self.assertTrue(torch.equal(correction(h, base), base))
            for key in ('edge_weights', 'gate_weight', 'gate_bias'):
                getattr(correction, key).copy_(torch.randn_like(getattr(correction, key)))
                getattr(head, key).copy_(getattr(correction, key))
            self.assertTrue(torch.equal(correction(h, base), head(h)))
            self.assertTrue(torch.equal(correction(h, base)[:, 2], base[:, 2]))

    def test_training_only_changes_branch_and_preserves_graph(self):
        cache = self.make_cache()
        original = {key: value.clone() for key, value in cache.items() if isinstance(value, torch.Tensor)}
        graph = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
        with contextlib.redirect_stdout(io.StringIO()):
            branch, best_epoch, history = probe.fit_branch(cache, cache, graph,
                lr=.01, seed=42, epochs=2, batch_size=4)
        self.assertEqual(len(history), 2)
        self.assertEqual(best_epoch, max(history, key=lambda r: r['macro_f1'])['epoch'])
        self.assertGreater(int(torch.count_nonzero(branch.edge_weights)), 0)
        self.assertTrue(torch.equal(graph, branch.graph))
        self.assertEqual(int(torch.count_nonzero(branch.edge_weights[graph == 0])), 0)
        for key, value in original.items():
            self.assertTrue(torch.equal(value, cache[key]))
        with torch.no_grad():
            final = branch(cache['features'], cache['base_logits'])
        self.assertAlmostEqual(probe.metrics(cache['labels'], final)['macro_f1'],
                               max(r['macro_f1'] for r in history))

    def test_identical_branch_seeds_reproduce_paired_batches(self):
        cache = self.make_cache()
        graph = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
        with contextlib.redirect_stdout(io.StringIO()):
            first, epoch_a, history_a = probe.fit_branch(cache, cache, graph, lr=.01, seed=43, epochs=2, batch_size=4)
            second, epoch_b, history_b = probe.fit_branch(cache, cache, graph, lr=.01, seed=43, epochs=2, batch_size=4)
        self.assertEqual(epoch_a, epoch_b)
        self.assertEqual(history_a, history_b)
        self.assertTrue(all(torch.equal(value, second.state_dict()[key]) for key, value in first.state_dict().items()))

    def test_modified_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, baseline, output = root / 'data', root / 'baseline', root / 'output'
            for path in (data, baseline, output):
                path.mkdir()
            (baseline / 'export_manifest.json').write_text('{}')
            (data / 'train.jsonl').write_text('fixture')
            (output / 'cache.pt').write_text('original')
            probe.write_json(output / 'cache_manifest.json', dict(
                runner_sha256=probe.sha(probe.__file__),
                baseline_export_manifest_sha256=probe.sha(baseline / 'export_manifest.json'),
                data_files={'train.jsonl': probe.sha(data / 'train.jsonl')},
                files={'cache.pt': probe.sha(output / 'cache.pt')}))
            args = SimpleNamespace(data_dir=data, baseline_source=baseline)
            probe.verify_cache(args, output)
            (output / 'cache.pt').write_text('modified')
            with self.assertRaisesRegex(ValueError, 'Cache changed'):
                probe.verify_cache(args, output)

    def test_notebook_contains_current_runner_and_clean_cells(self):
        notebook = json.loads((ROOT / 'notebooks/03d_frozen_correction_probe.ipynb').read_text())
        embedded = next(c for c in notebook['cells'] if 'embedded_runner' in c['metadata'].get('tags', []))
        source = ''.join(embedded['source'])
        assignment = source.split("runner_path =", 1)[0]
        scope = {}
        exec(assignment, scope)
        self.assertEqual(scope['RUNNER_SOURCE'].lstrip('\n'), Path(probe.__file__).read_text())
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<notebook>', 'exec')
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])

    def test_full_prepare_train_export_on_tiny_encoder_fixture(self):
        import test_e3_training_paper_s1 as fixtures
        from vigoemotions_classifications.paper_s1.dataset import build_loaders
        from vigoemotions_classifications.paper_s1.sweep import export_run
        fixture = fixtures.E3TrainingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.config.update(correlation_alpha=0., correlation_head='embedding_residual',
                              correlation_graph='signed', correlation_top_k=None)
        fixture.train()
        source = fixture.root / 'baseline_export'
        export_run(fixture.run, source, repo_root=ROOT)
        args = SimpleNamespace(repo_root=ROOT, baseline_source=source, data_dir=fixture.data,
                               workspace=fixture.root / 'probe_workspace', device='cpu', num_workers=0,
                               lrs=[.001, .003], seeds=[42, 43], epochs=2)
        output = fixture.root / 'probe_output'
        with contextlib.redirect_stdout(io.StringIO()), patch(
                'vigoemotions_classifications.paper_s1.dataset.build_loaders', wraps=build_loaders) as loaders:
            probe.prepare(args, output)
            self.assertEqual(loaders.call_args.kwargs['splits'], ('train', 'validation'))
            probe.prepare(args, output)
            self.assertEqual(loaders.call_count, 1)
            probe.train(args, output)
        rows = probe.read_json(output / 'results.json')
        summary = probe.read_json(output / 'summary.json')
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(summary), 4)
        self.assertTrue(all(r['num_seeds'] == 2 and r['macro_f1_std'] is not None for r in summary))
        selection = probe.read_json(output / 'selection.json')
        self.assertIn(selection['selected'], ('baseline', 'positive'))
        self.assertFalse(selection['shuffled_selection_eligible'])
        self.assertFalse(list(output.rglob('*test*')))
        cache = torch.load(output / 'shared/validation_cache.pt', weights_only=True)
        for target in (output / 'runs').iterdir():
            checkpoint = torch.load(target / 'best_correction.pt', weights_only=True)
            config = probe.read_json(target / 'config.json')
            branch = probe.FrozenCorrection(checkpoint['state_dict']['graph'], cache['features'].shape[1])
            branch.load_state_dict(checkpoint['state_dict'], strict=True)
            self.assertEqual(set(branch.state_dict()), {'graph', 'edge_weights', 'gate_weight', 'gate_bias'})
            self.assertEqual(config['seed'], int(target.name.split('_')[-1]))
            with torch.no_grad():
                restored = branch(cache['features'], cache['base_logits'])
            saved = probe.read_json(target / 'validation_metrics.json')
            self.assertEqual(probe.metrics(cache['labels'], restored)['macro_f1'], saved['macro_f1'])
        probe.verify_cache(args, output)


if __name__ == '__main__':
    unittest.main()
