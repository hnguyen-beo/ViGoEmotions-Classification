"""Check the independent reproduction's rules, pooler, schedule and evaluation."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import XLMRobertaConfig, XLMRobertaModel, get_scheduler

from vigoemotions_classifications.paper_s1.dataset import PaperScenario1Dataset
from vigoemotions_classifications.paper_s1.model import PaperScenario1Model
from vigoemotions_classifications.paper_s1.preprocessing import (
    DEFAULT_ASSETS, ROOT, Scenario1Normalizer, load_label_mapping, verify_assets,
)
from vigoemotions_classifications.paper_s1.trainer import (
    evaluate_saved, fit, make_pos_weight, paper_metrics, run_epoch, set_seed,
)


class RulesTests(unittest.TestCase):
    def test_preserves_unicode_emoji_and_applies_original_dictionary(self):
        normalize = Scenario1Normalizer()
        self.assertEqual(normalize('KHÔG đc 😄😄😄'), 'không được 😄')
        self.assertEqual(normalize('cườiiiiii<br>VUI!!!'), 'cười . vui !')
        self.assertEqual(normalize('❤️❤️ 🫶🏼'), '❤️❤️ 🫶🏼')
        self.assertEqual(normalize('abc\nxyz'), 'abc . xyz')
        mapping = load_label_mapping()
        self.assertEqual(len(mapping), 28)
        self.assertEqual(mapping['amusement'], 0)
        self.assertEqual(mapping['neutral'], 27)

    def test_changed_dictionary_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            for name in ('patterns.json', 'teencode4.txt', 'label_dict.json', 'sources.json'):
                (assets / name).write_bytes((DEFAULT_ASSETS / name).read_bytes())
            with (assets / 'teencode4.txt').open('a') as file:
                file.write('\nchanged\trule\n')
            with self.assertRaisesRegex(ValueError, 'Dictionary changed'):
                verify_assets(assets)

    def test_dataset_encodes_presegmented_text_with_slow_tokenizer_contract(self):
        calls = []

        class Tokenizer:
            def encode_plus(self, text, **kwargs):
                calls.append((text, kwargs))
                return {'input_ids': torch.tensor([[0, 5, 2]]),
                        'attention_mask': torch.tensor([[1, 1, 1]])}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.jsonl'
            path.write_text(json.dumps({'id': 'a', 'text': 'vui vẻ', 'model_text': 'vui_vẻ',
                                        'labels': [1, 0]}) + '\n', encoding='utf-8')
            dataset = PaperScenario1Dataset(path, Tokenizer(), num_labels=2)
            row = dataset[0]
        self.assertEqual(calls[0][0], 'vui_vẻ')
        self.assertEqual(calls[0][1]['max_length'], 200)
        self.assertFalse(calls[0][1]['return_token_type_ids'])
        self.assertEqual(row['labels'].dtype, torch.float64)
        self.assertEqual(tuple(row['input_ids'].shape), (3,))


class TinyDataset(Dataset):
    def __init__(self):
        self.labels = torch.tensor([[1, 0], [0, 1], [1, 1], [1, 0]], dtype=torch.float64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {'input_ids': torch.tensor([0, index + 4, 2, 1]),
                'attention_mask': torch.tensor([1, 1, 1, 0]),
                'labels': self.labels[index], 'id': str(index)}


def tiny_model(config):
    encoder_config = XLMRobertaConfig(vocab_size=20, hidden_size=8, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=16,
                                     max_position_embeddings=32, pad_token_id=1,
                                     hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
    return PaperScenario1Model(config, encoder=XLMRobertaModel(encoder_config))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'configs/e1_paper_s1.json').read_text())
        self.config.update(num_labels=2, head_dropout=0., epochs=2, device='cpu', num_workers=0)
        self.loader = DataLoader(TinyDataset(), batch_size=2)
        set_seed(42)
        torch.set_num_threads(1)

    def test_pooler_output_is_used_instead_of_raw_first_token(self):
        class Encoder(nn.Module):
            config = SimpleNamespace(hidden_size=2)

            def forward(self, **kwargs):
                return SimpleNamespace(pooler_output=torch.tensor([[3., 7.]]),
                                       last_hidden_state=torch.tensor([[[99., 99.]]]))

        model = PaperScenario1Model(self.config, encoder=Encoder())
        with torch.no_grad():
            model.fc.weight.copy_(torch.eye(2))
            model.fc.bias.zero_()
        output = model(torch.tensor([[1]]), torch.tensor([[1]]))
        torch.testing.assert_close(output, torch.tensor([[3., 7.]]))

    def test_weights_and_scheduler_follow_paper_and_backprop_updates_pooler(self):
        weights = make_pos_weight(self.loader.dataset.labels)
        torch.testing.assert_close(weights, torch.tensor([1 / 3, 1.], dtype=torch.float64))
        model = tiny_model(self.config)
        before = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config['lr'])
        scheduler = get_scheduler('linear', optimizer, num_warmup_steps=2, num_training_steps=4)
        criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
        lrs = [optimizer.param_groups[0]['lr']]
        run_epoch(model, self.loader, criterion, 'cpu', optimizer=optimizer, scheduler=scheduler)
        lrs.append(optimizer.param_groups[0]['lr'])
        run_epoch(model, self.loader, criterion, 'cpu', optimizer=optimizer, scheduler=scheduler)
        lrs.append(optimizer.param_groups[0]['lr'])
        np.testing.assert_allclose(lrs, [0., self.config['lr'], 0.])
        self.assertFalse(torch.equal(before['bert.pooler.dense.weight'], model.state_dict()['bert.pooler.dense.weight']))
        with self.assertRaises(ValueError):
            make_pos_weight([[1, 0], [1, 0]])

    def test_checkpoint_roundtrip_and_test_never_train_or_tune(self):
        model = tiny_model(self.config)
        mapping = {'a': 0, 'b': 1}
        manifest = {'files_sha256': {'test.jsonl': 'test-hash'}}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp) / 'run'
            result = fit(model, self.loader, self.loader, self.config, run, mapping, data_manifest=manifest)
            self.assertEqual(len(json.loads((run / 'history.json').read_text())), 2)
            self.assertEqual(result['threshold'], .5)
            self.assertEqual(json.loads((run / 'pos_weight.json').read_text())['computed_on'], 'train')
            self.assertEqual(len((run / 'validation_predictions.jsonl').read_text().splitlines()), 4)
            with self.assertRaises(FileExistsError):
                fit(model, self.loader, self.loader, self.config, run, mapping)
            data = Path(tmp) / 'data'
            data.mkdir()
            (data / 'label_mapping.json').write_text(json.dumps(mapping))
            with patch('vigoemotions_classifications.paper_s1.trainer.verify_data', return_value=manifest), \
                 patch('vigoemotions_classifications.paper_s1.dataset.build_loaders', return_value={'test': self.loader}) as loaders, \
                 patch('vigoemotions_classifications.paper_s1.model.PaperScenario1Model', side_effect=lambda c, **kw: tiny_model(c)):
                tested = evaluate_saved(run, data)
                self.assertEqual(loaders.call_args.kwargs['splits'], ('test',))
                self.assertEqual(tested['threshold'], .5)
                self.assertAlmostEqual(tested['macro_f1'], result['macro_f1'])
                self.assertTrue((run / 'test_evaluation/test_metrics.json').is_file())
                with self.assertRaises(FileExistsError):
                    evaluate_saved(run, data)
                with patch('vigoemotions_classifications.paper_s1.trainer.verify_data', return_value={'changed': True}):
                    with self.assertRaisesRegex(ValueError, 'data differs'):
                        evaluate_saved(run, data, output_dir=Path(tmp) / 'other')

    def test_weighted_metric_has_expected_value(self):
        y = np.array([[1, 0], [1, 0], [0, 1]])
        p = np.array([[.9, .1], [.9, .1], [.9, .1]])
        metrics = paper_metrics(y, p)
        self.assertAlmostEqual(metrics['macro_f1'], .4)
        self.assertAlmostEqual(metrics['weighted_f1'], .8 * 2 / 3)


if __name__ == '__main__':
    unittest.main()
