"""E3 v2 graph filtering, bounded gated logits, gradients and portable provenance."""
import copy
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import test_e3_training_paper_s1 as fixtures
from vigoemotions_classifications.paper_s1.correlation import normalize_signed_rows
from vigoemotions_classifications.paper_s1.correlation_graph import (
    build_correlation_graph, correlation_options,
)
from vigoemotions_classifications.paper_s1.correlation_semantic import (
    GatedCorrelationSemanticHead,
)
from vigoemotions_classifications.paper_s1.label_semantic import LabelSemanticHead
from vigoemotions_classifications.paper_s1.model import build_model
from vigoemotions_classifications.paper_s1.preprocessing import ROOT
from vigoemotions_classifications.paper_s1.trainer import evaluate_saved, set_seed


class CorrelationGraphTests(unittest.TestCase):
    def setUp(self):
        self.pearson = torch.tensor([
            [1., .4, .4, -.2], [.4, 1., .2, -.1],
            [.4, .2, 1., -.3], [-.2, -.1, -.3, 1.]], dtype=torch.float64)
        self.artifact = {'pearson': self.pearson, 'normalized': normalize_signed_rows(self.pearson)}

    def graph(self, mode, **kwargs):
        return build_correlation_graph(self.artifact, {'correlation_graph': mode, **kwargs})[0]

    def test_signed_view_is_bitwise_legacy_without_aliasing(self):
        graph = self.graph('signed')
        torch.testing.assert_close(graph, self.artifact['normalized'], rtol=0, atol=0)
        graph.zero_()
        self.assertGreater(self.artifact['normalized'].abs().sum(), 0)

    def test_positive_graph_filters_signs_and_preserves_zero_rows(self):
        actual = self.graph('positive')
        expected = torch.tensor([[0., .5, .5, 0.], [2/3, 0., 1/3, 0.],
                                 [2/3, 1/3, 0., 0.], [0., 0., 0., 0.]])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.sum(1), torch.tensor([1., 1., 1., 0.]))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertFalse(actual.requires_grad)

    def test_topk_selects_strongest_with_id_tie_break_and_renormalizes(self):
        actual = self.graph('positive_topk', correlation_top_k=1)
        expected = torch.tensor([[0., 1., 0., 0.], [1., 0., 0., 0.],
                                 [1., 0., 0., 0.], [0., 0., 0., 0.]])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(self.graph('positive_topk', correlation_top_k=99),
                                   self.graph('positive'), rtol=0, atol=0)

    def test_shuffled_graph_preserves_per_row_degree_weights_and_zero_diagonal(self):
        for mode in ('signed', 'positive', 'positive_topk'):
            with self.subTest(mode=mode):
                graph = self.graph(mode)
                shuffled = self.graph(f'shuffled_{mode}')
                torch.testing.assert_close(shuffled.sort(1).values, graph.sort(1).values, rtol=0, atol=0)
                torch.testing.assert_close(shuffled.diag(), torch.zeros(4), rtol=0, atol=0)
                self.assertFalse(torch.equal(shuffled, graph))
                torch.testing.assert_close(shuffled, self.graph(f'shuffled_{mode}'), rtol=0, atol=0)

    def test_graph_building_preserves_training_rng_and_artifact(self):
        before = copy.deepcopy(self.artifact)
        np.random.seed(123)
        set_seed(42)
        rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        self.graph('shuffled_positive_topk')
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])
        for key in before:
            torch.testing.assert_close(self.artifact[key], before[key], rtol=0, atol=0)

    def test_single_label_or_all_negative_neighbors_have_zero_graph(self):
        for matrix in (torch.ones(1, 1, dtype=torch.float64),
                       torch.tensor([[1., -.5], [-.5, 1.]], dtype=torch.float64)):
            artifact = {'pearson': matrix, 'normalized': normalize_signed_rows(matrix)}
            graph, _ = build_correlation_graph(artifact, {'correlation_graph': 'shuffled_positive_topk'})
            torch.testing.assert_close(graph, torch.zeros_like(graph), rtol=0, atol=0)

    def test_invalid_options_are_rejected(self):
        for options in ({'correlation_head': 'unknown'}, {'correlation_graph': None},
                        {'correlation_graph_version': 'wrong'}, {'correlation_graph': 'positive_topk',
                                                               'correlation_top_k': True},
                        {'correlation_graph': 'positive_topk', 'correlation_top_k': 0},
                        {'correlation_top_k': 3}, {'correlation_graph_seed': -1},
                        {'correlation_gate_init': 0}, {'correlation_gate_init': 1},
                        {'correlation_gate_init': float('nan')}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                correlation_options(options)


class GatedHeadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        set_seed(42)
        self.embeddings = torch.eye(3)
        self.graph = torch.tensor([[0., 1., 0.], [0., 0., 0.], [.25, .75, 0.]])

    def head(self, alpha=1.):
        return GatedCorrelationSemanticHead(3, self.embeddings, self.graph, alpha,
                                            graph=self.graph, initial_scale=2., gate_init=.25)

    def test_initial_logits_and_rng_match_e2_and_alpha_zero_stays_e2(self):
        features = torch.tensor([[1., 2., -1.], [-1., 1., 3.]])
        set_seed(42)
        base = LabelSemanticHead(3, self.embeddings, initial_scale=2.)
        rng = torch.get_rng_state().clone()
        set_seed(42)
        gated = self.head()
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        torch.testing.assert_close(gated(features), base(features), rtol=0, atol=0)
        zero = self.head(0.)
        zero.load_state_dict(gated.state_dict())
        with torch.no_grad():
            zero.correlation_alpha.zero_()
            zero.edge_weights.fill_(10.)
        torch.testing.assert_close(zero(features), base(features), rtol=0, atol=0)

    def test_hand_calculation_checks_sender_direction_sigmoid_gate_and_residual(self):
        head = self.head(.5)
        with torch.no_grad():
            head.text_projection.weight.copy_(torch.eye(3))
            head.label_projection.weight.copy_(torch.eye(3))
            head.edge_weights.fill_(math.atanh(.5))
        features = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
        base = torch.tensor([[2., 0., 0.], [0., 2., 0.]])
        p = base.sigmoid()
        delta = torch.stack((.5*p[:, 1], torch.zeros(2),
                             .5*(.25*p[:, 0] + .75*p[:, 1])), dim=1)
        torch.testing.assert_close(head(features), base + .5*.25*delta)

    def test_bound_zero_rows_and_context_dependent_gate(self):
        head = self.head(.3)
        features = torch.tensor([[1., 2., 0.], [-1., 2., 0.]])
        with torch.no_grad():
            head.edge_weights.fill_(1e4)
            head.gate_weight[0, 0] = 2.
        base = LabelSemanticHead.forward(head, features)
        actual = head(features)
        self.assertLessEqual((actual-base).abs().max().item(), .3+1e-6)
        torch.testing.assert_close(actual[:, 1], base[:, 1], rtol=0, atol=0)
        gates = torch.nn.functional.linear(features, head.gate_weight, head.gate_bias).sigmoid()
        self.assertNotEqual(gates[0, 0].item(), gates[1, 0].item())

    def test_edges_learn_first_then_gate_and_both_projections_keep_gradients(self):
        head = self.head()
        features = torch.tensor([[1., 2., -1.], [-1., 1., 3.]], requires_grad=True)
        targets = torch.tensor([[1., 0., 0.], [0., 1., 1.]])
        optimizer = torch.optim.AdamW(head.parameters(), lr=.02, weight_decay=0.)
        initial = {name: value.clone() for name, value in head.named_buffers()}
        for step in range(2):
            optimizer.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(head(features), targets).backward()
            for name in ('text_projection.weight', 'label_projection.weight', 'edge_weights'):
                self.assertGreater(dict(head.named_parameters())[name].grad.norm().item(), 0, name)
            self.assertEqual(head.gate_weight.grad.norm().item() == 0, step == 0)
            optimizer.step()
        self.assertGreater(head.gate_weight.abs().sum().item(), 0)
        self.assertGreater(features.grad.norm().item(), 0)
        for name, value in head.named_buffers():
            torch.testing.assert_close(value, initial[name], rtol=0, atol=0)
            self.assertIsNone(value.grad)
        # Non-edges cannot receive an edge-weight gradient.
        self.assertTrue((head.edge_weights.grad[self.graph == 0] == 0).all())

    def test_gate_validation_and_no_embedding_residual_requirement(self):
        for gate in (0., 1., float('nan'), True):
            with self.subTest(gate=gate), self.assertRaises(ValueError):
                GatedCorrelationSemanticHead(3, self.embeddings, self.graph, .1,
                                              graph=self.graph, gate_init=gate)
        # A negative correlation could cancel E in the old residual. Gated logits
        # never form E', so this is still a valid semantic base and graph.
        negative = torch.tensor([[0., -1.], [-1., 0.]])
        head = GatedCorrelationSemanticHead(2, torch.ones(2, 2), negative, 1., graph=negative)
        self.assertTrue(torch.isfinite(head(torch.ones(1, 2))).all())


class GatedTrainingTests(fixtures.E3TrainingTests):
    """Run all existing train/evaluate/portable/tamper tests against the new head."""
    def setUp(self):
        super().setUp()
        self.config.update(correlation_head='gated_logits', correlation_graph='positive_topk',
                           correlation_top_k=1, correlation_gate_init=.1)

    def test_effective_graph_tampering_and_changed_graph_options_are_rejected(self):
        self.train()
        checkpoint = self.run / 'best_model.pt'
        original = torch.load(checkpoint, weights_only=True)
        for action in ('modify', 'remove', 'dtype'):
            state = copy.deepcopy(original)
            if action == 'modify':
                state['head.correlation_graph'].add_(.1)
            elif action == 'remove':
                del state['head.correlation_graph']
            else:
                state['head.correlation_graph'] = state['head.correlation_graph'].double()
            torch.save(state, checkpoint)
            with patch(f'{fixtures.DATASET}.build_loaders') as loaders, self.assertRaises(ValueError):
                evaluate_saved(self.run, self.data)
            loaders.assert_not_called()
        torch.save(original, checkpoint)
        config_path = self.run / 'config.json'
        config = json.loads(config_path.read_text())
        for change in ({'correlation_graph': 'shuffled_positive_topk'},
                       {'correlation_gate_init': .2}, {'correlation_head': 'embedding_residual'},
                       {'correlation_top_k': 2}):
            config_path.write_text(json.dumps({**config, **change}))
            self.encoder_factory.reset_mock()
            with self.assertRaisesRegex(ValueError, 'graph/head'):
                evaluate_saved(self.run, self.data)
            self.encoder_factory.assert_not_called()

    def test_cli_can_override_v2_graph_and_head(self):
        config_path = self.root / 'v2.json'
        config_path.write_text(json.dumps(self.config))
        output = self.cli('train_e3_paper_s1.py', [
            '--config', config_path, '--data-dir', self.data, '--output-dir', self.run,
            '--device', 'cpu', '--local-files-only', '--correlation-head', 'gated_logits',
            '--correlation-graph', 'positive', '--alpha', '1'])
        self.assertIn('Run saved:', output)
        saved = json.loads((self.run / 'config.json').read_text())
        self.assertIsNone(saved['correlation_top_k'])
        self.assertEqual(saved['correlation_graph'], 'positive')
        self.assertEqual(saved['correlation_alpha'], 1.)


class V2NotebookTests(unittest.TestCase):
    def test_graph_and_head_notebooks_preserve_protocol_and_disable_test(self):
        for stage in ('graph', 'head'):
            notebook = json.loads((ROOT / f'notebooks/03c_training_correlation_{stage}.ipynb').read_text())
            self.assertTrue(notebook['metadata']['kaggle']['isGpuEnabled'])
            code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
            for source in code:
                compile(source, f'{stage} notebook', 'exec')
            configuration = next(source for source in code if 'run_env = dict(os.environ,' in source)
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / 'export_manifest.json').write_text('{}')
                if stage == 'head':
                    self.assertIn('BASELINE_SOURCE = None', configuration)
                    configuration = configuration.replace('BASELINE_SOURCE = None',
                                                          f'BASELINE_SOURCE = Path({tmp!r})')
                namespace = {}
                exec(configuration, namespace)
            self.assertEqual(namespace['STAGE'], stage)
            self.assertEqual(namespace['SEEDS'], (42,))
            self.assertEqual(namespace['TOP_K'], 3)
            self.assertEqual(namespace['run_env']['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
            if stage == 'graph':
                self.assertTrue(any('check_e2_e3_determinism_paper_s1.py' in source for source in code))
            with redirect_stdout(io.StringIO()):
                exec(next(source for source in code if 'EVALUATE_TEST = False' in source), namespace)
            self.assertFalse(namespace['EVALUATE_TEST'])
        config = json.loads((ROOT / 'configs/e3_v2_paper_s1.json').read_text())
        e2 = json.loads((ROOT / 'configs/e2_paper_s1.json').read_text())
        for key, value in e2.items():
            if key not in ('experiment', 'model_type'):
                self.assertEqual(config[key], value, key)
        self.assertEqual(config['correlation_head'], 'gated_logits')
        self.assertEqual(config['correlation_graph'], 'positive_topk')


if __name__ == '__main__':
    unittest.main()
