"""Check E2 gradients and checkpoint state on one train batch, without a full run."""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

import torch
from torch import nn

from vigoemotions_classifications.paper_s1.dataset import build_loaders
from vigoemotions_classifications.paper_s1.label_embeddings import (
    DEFAULT_CONFIG, DEFAULT_DESCRIPTIONS, DEFAULT_OUTPUT, tensor_sha256,
)
from vigoemotions_classifications.paper_s1.label_semantic import LabelSemanticModel
from vigoemotions_classifications.paper_s1.preprocessing import sha256_file
from vigoemotions_classifications.paper_s1.trainer import make_pos_weight, set_seed
from vigoemotions_classifications.preprocessing import load_mapping


def gradient_summary(parameters):
    parameters = list(parameters)
    gradients = [p.grad for _, p in parameters]
    if not gradients or any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise ValueError('A trainable parameter has missing or non-finite gradients')
    norms = [g.detach().norm().item() for g in gradients]
    if not any(value > 0 for value in norms):
        raise ValueError('The parameter group received only zero gradients')
    return {'parameter_tensors': len(parameters), 'all_gradients_present_and_finite': True,
            'nonzero_gradient_tensors': sum(n > 0 for n in norms),
            'gradient_l2_norm_before_clipping': math.hypot(*norms)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed_paper_s1')
    parser.add_argument('--embeddings-path', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--descriptions-path', type=Path, default=DEFAULT_DESCRIPTIONS)
    parser.add_argument('--output-path', type=Path,
                        default=ROOT / 'docs/e2_paper_s1/semantic_head_verification.json')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-threads', type=int, default=4)
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if args.output_path.exists():
        raise FileExistsError(f'Choose a new verification output path: {args.output_path}')
    if args.batch_size < 1 or args.num_threads < 1:
        parser.error('batch-size and num-threads must be positive')
    torch.set_num_threads(args.num_threads)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    config.update(experiment='E2_paper_s1_smoke', batch_size=args.batch_size, num_workers=0)
    mapping = load_mapping(args.data_dir / 'label_mapping.json')
    manifest = json.loads((args.data_dir / 'manifest.json').read_text(encoding='utf-8'))
    train_sha = sha256_file(args.data_dir / 'train.jsonl')
    if train_sha != manifest['files_sha256']['train.jsonl']:
        raise ValueError('Training data differs from the manifest')
    set_seed(config['seed'])
    loaders = build_loaders(args.data_dir, config, splits=('train',),
                            local_files_only=args.local_files_only)
    model = LabelSemanticModel(config, mapping=mapping, embeddings_path=args.embeddings_path,
                               descriptions_path=args.descriptions_path,
                               local_files_only=args.local_files_only).to(args.device)
    model.train()
    e_before = model.head.label_embeddings.detach().cpu().clone()
    artifact_sha = sha256_file(args.embeddings_path)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'],
                                  weight_decay=config['weight_decay'])
    assert not any(p is model.head.label_embeddings for group in optimizer.param_groups
                   for p in group['params'])
    batch = next(iter(loaders['train']))
    inputs = {key: batch[key].to(args.device) for key in ('input_ids', 'attention_mask')}
    targets = batch['labels'].to(args.device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=make_pos_weight(loaders['train'].dataset.labels).to(args.device))
    parameters = dict(model.named_parameters())
    probe_names = ['bert.encoder.layer.0.attention.self.query.weight', 'bert.pooler.dense.weight',
                   'head.text_projection.weight', 'head.label_projection.weight',
                   'head.log_scale', 'head.bias']
    before = {name: parameters[name].detach().clone() for name in probe_names}
    logits = model(**inputs)
    assert logits.shape == targets.shape == (args.batch_size, config['num_labels'])
    loss = criterion(logits, targets)
    if not torch.isfinite(loss):
        raise ValueError('Non-finite smoke-test loss')
    loss.backward()
    groups = {
        'backbone': model.bert.named_parameters(),
        'text_projection': model.head.text_projection.named_parameters(),
        'label_projection': model.head.label_projection.named_parameters(),
        'log_scale': [('log_scale', model.head.log_scale)], 'bias': [('bias', model.head.bias)],
    }
    gradients = {name: gradient_summary(params) for name, params in groups.items()}
    nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'])
    optimizer.step()  # Positive LR to test updates; this is not the epoch-1 warmup schedule.
    updates = {name: float((parameters[name].detach() - original).abs().max().item())
               for name, original in before.items()}
    assert all(delta > 0 for delta in updates.values()), updates
    assert model.head.label_embeddings.grad is None
    assert torch.equal(model.head.label_embeddings.detach().cpu(), e_before)
    scale = model.head.log_scale.detach().exp().item()
    assert math.isfinite(scale) and scale > 0
    loss_value = loss.item()
    model.eval()
    with torch.no_grad():
        expected = model(**inputs).cpu()
    del optimizer, logits, loss
    model.zero_grad(set_to_none=True)
    with tempfile.TemporaryDirectory(prefix='e2_semantic_checkpoint_') as directory:
        checkpoint = Path(directory) / 'model.pt'
        torch.save(model.state_dict(), checkpoint)
        with torch.no_grad():
            model.head.label_embeddings.add_(1)
            model.head.bias.add_(1)
        state = torch.load(checkpoint, map_location=args.device, weights_only=True)
        assert 'head.label_embeddings' in state
        model.load_state_dict(state)
        del state
        with torch.no_grad():
            actual = model(**inputs).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(model.head.label_embeddings.detach().cpu(), e_before)
    assert sha256_file(args.embeddings_path) == artifact_sha
    report = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'One train-only forward/backward/AdamW step and temporary checkpoint roundtrip; not a full E2 experiment.',
        'config': config, 'model_config': model.model_config, 'device': args.device,
        'train_sample_ids': batch['id'], 'train_sha256': train_sha,
        'train_hash_matches_manifest': True, 'logits_shape': list(expected.shape),
        'loss': loss_value, 'loss_name': 'BCEWithLogitsLoss with train-only pos_weight',
        'gradients': gradients, 'probe_max_abs_parameter_changes': updates,
        'e_is_buffer': 'head.label_embeddings' in dict(model.named_buffers()),
        'e_in_optimizer': False, 'e_requires_grad': model.head.label_embeddings.requires_grad,
        'e_grad_is_none': True, 'e_bitwise_unchanged_after_optimizer_step': True,
        'embedding_artifact_sha256_before_and_after': artifact_sha,
        'e_sha256_before_and_after': tensor_sha256(e_before), 'positive_scale_after_step': scale,
        'checkpoint_contains_e': True, 'checkpoint_restores_e_and_logits_exactly': True,
        'encoder_loading_info': model.encoder_loading_info,
        'code_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in
                        (Path(__file__), ROOT / 'src/vigoemotions_classifications/paper_s1/label_semantic.py',
                         ROOT / 'src/vigoemotions_classifications/paper_s1/label_embeddings.py',
                         ROOT / 'src/vigoemotions_classifications/paper_s1/dataset.py',
                         ROOT / 'src/vigoemotions_classifications/paper_s1/trainer.py')},
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open('x', encoding='utf-8') as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write('\n')
    print(json.dumps({'report': str(args.output_path), 'logits_shape': report['logits_shape'],
                      'loss': loss_value, 'e_unchanged': True,
                      'gradient_groups_passed': list(gradients),
                      'checkpoint_roundtrip_exact': True}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
