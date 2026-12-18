"""Frozen E2 correction probe: prepare caches, then fit only gated corrections."""
import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss, accuracy_score


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metrics(labels, logits):
    y = labels.detach().cpu().numpy().astype(int)
    p = (logits.detach().cpu().sigmoid().numpy() >= .5).astype(int)
    return dict(macro_f1=float(f1_score(y, p, average='macro', zero_division=0)),
                micro_f1=float(f1_score(y, p, average='micro', zero_division=0)),
                weighted_f1=float(f1_score(y, p, average='weighted', zero_division=0)),
                macro_precision=float(precision_score(y, p, average='macro', zero_division=0)),
                macro_recall=float(recall_score(y, p, average='macro', zero_division=0)),
                hamming_loss=float(hamming_loss(y, p)), subset_accuracy=float(accuracy_score(y, p)))


class FrozenCorrection(nn.Module):
    def __init__(self, graph, hidden_size, gate_init=.1):
        super().__init__()
        graph = graph.detach().cpu().float().clone()
        if graph.ndim != 2 or graph.shape[0] != graph.shape[1] or not torch.isfinite(graph).all():
            raise ValueError('Invalid graph')
        if torch.count_nonzero(graph.diag()):
            raise ValueError('Graph diagonal must be zero')
        sums = graph.abs().sum(1)
        if not torch.allclose(sums[sums > 0], torch.ones_like(sums[sums > 0]), atol=1e-6):
            raise ValueError('Nonzero graph rows must have L1 sum one')
        self.register_buffer('graph', graph)
        labels = len(graph)
        self.edge_weights = nn.Parameter(torch.zeros(labels, labels))
        self.gate_weight = nn.Parameter(torch.zeros(labels, hidden_size))
        self.gate_bias = nn.Parameter(torch.full((labels,), math.log(gate_init / (1 - gate_init))))

    def parts(self, features, base_logits):
        gate = F.linear(features, self.gate_weight, self.gate_bias).sigmoid()
        message = base_logits.sigmoid() @ (self.graph * self.edge_weights.tanh()).T
        return gate, message

    def forward(self, features, base_logits):
        gate, message = self.parts(features, base_logits)
        return base_logits + gate * message  # alpha fixed to 1


def cache_loader(model, loader, device):
    """Cache the exact E2 input to its head and its output; dropout stays off."""
    model.requires_grad_(False)
    model.eval()
    features, logits, labels, ids = [], [], [], []
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            encoded = model.bert(input_ids=batch['input_ids'].to(device),
                                 attention_mask=batch['attention_mask'].to(device), return_dict=True)
            h = model.drop(encoded.pooler_output)
            z = model.head(h)
            if not torch.isfinite(h).all() or not torch.isfinite(z).all():
                raise ValueError('Non-finite cached values')
            features.append(h.cpu().float())
            logits.append(z.cpu().float())
            labels.append(batch['labels'].cpu().double())
            batch_ids = batch['id']
            ids.extend(batch_ids.tolist() if isinstance(batch_ids, torch.Tensor) else list(batch_ids))
            if index % 100 == 0:
                print(f'Cache batch {index + 1}/{len(loader)}', flush=True)
    return dict(features=torch.cat(features), base_logits=torch.cat(logits), labels=torch.cat(labels), ids=ids)


def diagnostics(branch, cache):
    branch.eval()
    with torch.no_grad():
        h, z0, y = cache['features'], cache['base_logits'], cache['labels']
        z = branch(h, z0)
        gate, _ = branch.parts(h, z0)
        delta = z - z0
        pred, original = z.sigmoid() >= .5, z0.sigmoid() >= .5
        truth = y.bool()
        changed = pred != original
        d = branch.graph * branch.edge_weights.tanh()
        return dict(mean_abs_delta=float(delta.abs().mean()), p95_abs_delta=float(torch.quantile(delta.abs(), .95)),
                    max_abs_delta=float(delta.abs().max()), gate_mean=float(gate.mean()),
                    active_edge_abs_weight_mean=float(branch.edge_weights[branch.graph != 0].abs().mean())
                    if torch.count_nonzero(branch.graph) else 0.,
                    changed_decisions=int(changed.sum()), changed_samples=int(changed.any(1).sum()),
                    fixed_decisions=int((changed & (pred == truth)).sum()),
                    broken_decisions=int((changed & (original == truth)).sum()),
                    max_effective_row_l1=float(d.abs().sum(1).max()))


def fit_branch(train_cache, val_cache, graph, *, lr, seed, epochs=12, batch_size=32, weight_decay=.01):
    """All inputs are detached CPU caches; only the 3 correction parameters train."""
    branch = FrozenCorrection(graph, train_cache['features'].shape[1])
    for cache in (train_cache, val_cache):
        if any(cache[key].requires_grad for key in ('features', 'base_logits', 'labels')):
            raise ValueError('Caches must be detached')
        if not torch.equal(branch(cache['features'], cache['base_logits']), cache['base_logits']):
            raise AssertionError('Initial correction must preserve baseline bitwise')
    dataset = TensorDataset(train_cache['features'], train_cache['base_logits'], train_cache['labels'])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    n = len(train_cache['labels'])
    counts = train_cache['labels'].sum(0)
    if (counts == 0).any():
        raise ValueError('A train label has no positives')
    criterion = nn.BCEWithLogitsLoss(pos_weight=(n - counts) / counts)
    optimizer = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=weight_decay)
    total, warmup = len(loader) * epochs, len(loader)
    def schedule(step):
        return step / max(1, warmup) if step < warmup else max(0., (total - step) / max(1, total - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    best_score, best_state, best_epoch, history = -1., None, None, []
    graph_original = branch.graph.clone()
    for epoch in range(1, epochs + 1):
        branch.train()
        losses = []
        for h, z0, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(branch(h, z0), y)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(branch.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        branch.eval()
        with torch.no_grad():
            z = branch(val_cache['features'], val_cache['base_logits'])
            val_metrics = metrics(val_cache['labels'], z)
            val_loss = float(criterion(z, val_cache['labels']))
        diag = diagnostics(branch, val_cache)
        row = dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_loss=val_loss,
                   **val_metrics, **diag)
        history.append(row)
        print(f'epoch={epoch:02d} lr={lr:g} seed={seed} macro_f1={row["macro_f1"]:.8f} '
              f'changed={diag["changed_decisions"]} abs_delta={diag["mean_abs_delta"]:.6f}', flush=True)
        if row['macro_f1'] > best_score:
            best_score, best_epoch = row['macro_f1'], epoch
            best_state = copy.deepcopy(branch.state_dict())
    assert torch.equal(branch.graph, graph_original)
    branch.load_state_dict(best_state)
    return branch, best_epoch, history


def prepare(args, out):
    from vigoemotions_classifications.paper_s1.sweep import restore_run
    from vigoemotions_classifications.paper_s1.model import build_model
    from vigoemotions_classifications.paper_s1.dataset import build_loaders
    from vigoemotions_classifications.paper_s1.correlation_graph import build_correlation_graph
    if (out / 'cache_manifest.json').exists():
        verify_cache(args, out)
        print('Verified existing caches; reuse.', flush=True)
        return
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Output is nonempty without a complete cache manifest; choose a new output.')
    args.workspace.mkdir(parents=True, exist_ok=True)
    restored = restore_run(args.baseline_source, args.workspace / 'baseline_restored', repo_root=args.repo_root)
    config = read_json(restored / 'config.json')
    if config.get('correlation_alpha') != 0 or config.get('correlation_head') != 'embedding_residual':
        raise ValueError('Use the alpha=0 E2-equivalent baseline, not a trained gated checkpoint')
    if config['threshold'] != .5:
        raise ValueError('Expected fixed threshold 0.5')
    manifest = read_json(restored / 'data_manifest.json')
    for filename in ('train.jsonl', 'validation.jsonl', 'label_mapping.json'):
        if sha(args.data_dir / filename) != manifest['files_sha256'][filename]:
            raise ValueError(f'Data hash differs: {filename}')
    out.mkdir(parents=True, exist_ok=True)
    shared = out / 'shared'
    shared.mkdir()
    mapping = read_json(restored / 'label_mapping.json')
    model = build_model(config, mapping=mapping, base_dir=restored).to(args.device)
    state = torch.load(restored / 'best_model.pt', map_location='cpu', weights_only=True)
    artifact = torch.load(restored / 'label_correlation.pt', map_location='cpu', weights_only=True)
    embeddings = torch.load(restored / 'label_embeddings.pt', map_location='cpu', weights_only=True)
    if not torch.equal(state['head.label_embeddings'], embeddings['embeddings']):
        raise ValueError('Frozen embedding mismatch')
    if not torch.equal(state['head.label_correlation'], artifact['normalized']):
        raise ValueError('Frozen Pearson mismatch')
    if artifact['metadata']['train_sha256'] != manifest['files_sha256']['train.jsonl']:
        raise ValueError('Pearson train source differs')
    if float(state['head.correlation_alpha']) != 0:
        raise ValueError('Baseline checkpoint alpha is not zero')
    model.load_state_dict(state, strict=True)
    del state
    loaders = build_loaders(args.data_dir, {**config, 'num_workers': args.num_workers}, splits=('train', 'validation'))
    caches = {}
    for split in ('train', 'validation'):
        # Even train is cached without shuffling; branch runs own paired shuffles.
        loader = DataLoader(loaders[split].dataset, batch_size=config['batch_size'],
                            shuffle=False, num_workers=args.num_workers)
        cache = cache_loader(model, loader, args.device)
        expected = manifest.get('splits', {}).get(split, {}).get('rows', len(loader.dataset))
        assert len(cache['ids']) == expected
        torch.save(cache, shared / f'{split}_cache.pt')
        caches[split] = cache
    assert not any(p.requires_grad for p in model.parameters())
    frozen_count = sum(p.numel() for p in model.parameters())
    del model
    counts = caches['train']['labels'].sum(0)
    expected_weights = (len(caches['train']['labels']) - counts) / counts
    saved_weights = torch.tensor(read_json(restored / 'pos_weight.json')['values'], dtype=torch.float64)
    assert torch.equal(expected_weights, saved_weights)
    stored = [json.loads(line) for line in (restored / 'validation_predictions.jsonl').read_text().splitlines()]
    val = caches['validation']
    assert val['ids'] == [r['id'] for r in stored]
    assert torch.equal(val['labels'], torch.tensor([r['labels'] for r in stored], dtype=torch.float64))
    original_probs = np.array([r['probabilities'] for r in stored])
    current_probs = val['base_logits'].sigmoid().numpy()
    error = float(np.max(np.abs(original_probs - current_probs)))
    if error > 1e-4:
        raise ValueError(f'Baseline reproduction differs: max probability error {error}')
    verification = dict(original_validation_macro_f1=read_json(restored / 'validation_metrics.json')['macro_f1'],
                        cached_baseline_metrics=metrics(val['labels'], val['base_logits']),
                        max_probability_error=error,
                        changed_decisions_from_original=int(((original_probs >= .5) != (current_probs >= .5)).sum()),
                        baseline_checkpoint_sha256=sha(restored / 'best_model.pt'),
                        frozen_parameter_count=frozen_count,
                        cache_dropout='disabled: full baseline.eval()', train_rows=len(caches['train']['ids']),
                        validation_rows=len(val['ids']), hidden_size=val['features'].shape[1], num_labels=val['labels'].shape[1])
    write_json(out / 'baseline_verification.json', verification)
    graph_info = {}
    for graph_name in ('positive', 'shuffled_positive'):
        graph, info = build_correlation_graph(artifact, {**config, 'correlation_head': 'gated_logits',
            'correlation_graph': graph_name, 'correlation_top_k': None, 'correlation_graph_seed': 42,
            'correlation_gate_init': .1})
        torch.save(graph, shared / f'{graph_name}.pt')
        graph_info[graph_name] = info
    write_json(shared / 'graphs.json', graph_info)
    shutil.copyfile(restored / 'label_mapping.json', shared / 'label_mapping.json')
    shutil.copyfile(restored / 'label_correlation.pt', shared / 'label_correlation.pt')
    shutil.copyfile(args.baseline_source / 'export_manifest.json', shared / 'baseline_export_manifest.json')
    files = {p.relative_to(out).as_posix(): sha(p) for p in shared.iterdir() if p.is_file()}
    cache_manifest = dict(format_version=1, experiment='frozen_correction_probe_v1',
        baseline_checkpoint_sha256=verification['baseline_checkpoint_sha256'], base_model_seed=config['seed'],
        baseline_export_manifest_sha256=sha(args.baseline_source / 'export_manifest.json'),
        runner_sha256=sha(__file__), data_files={name: sha(args.data_dir / name)
            for name in ('train.jsonl', 'validation.jsonl', 'label_mapping.json')},
        repository_commit=read_json(args.baseline_source / 'export_manifest.json')['repository_commit'],
        environment=dict(python=platform.python_version(), torch=str(torch.__version__), device=args.device),
        files=files)
    write_json(out / 'cache_manifest.json', cache_manifest)
    print('Cache ready:', json.dumps(verification), flush=True)


def verify_cache(args, out):
    m = read_json(out / 'cache_manifest.json')
    if sha(__file__) != m['runner_sha256']:
        raise ValueError('Runner changed; use a new output')
    if sha(args.baseline_source / 'export_manifest.json') != m['baseline_export_manifest_sha256']:
        raise ValueError('Baseline source changed')
    for name, digest in m['data_files'].items():
        if sha(args.data_dir / name) != digest:
            raise ValueError(f'Data changed: {name}')
    for name, digest in m['files'].items():
        if sha(out / name) != digest:
            raise ValueError(f'Cache changed: {name}')
    return m


def train(args, out):
    manifest = verify_cache(args, out)
    plan = dict(lrs=args.lrs, seeds=args.seeds, epochs=args.epochs, batch_size=32,
                weight_decay=.01, warmup_epochs=1, scheduler='linear', max_grad_norm=1.,
                alpha=1., gate_init=.1, graph_seed=42, graphs=['positive', 'shuffled_positive'],
                branch_device='cpu', branch_environment={'python':platform.python_version(), 'torch':str(torch.__version__)},
                threshold=.5, cache_manifest_sha256=sha(out / 'cache_manifest.json'))
    plan_path = out / 'training_plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Training plan changed; use a new output')
    write_json(plan_path, plan)
    train_cache = torch.load(out / 'shared/train_cache.pt', weights_only=True)
    val_cache = torch.load(out / 'shared/validation_cache.pt', weights_only=True)
    baseline = metrics(val_cache['labels'], val_cache['base_logits'])
    runs = []
    mapping = read_json(out / 'shared/label_mapping.json')
    for graph_name in plan['graphs']:
        graph = torch.load(out / f'shared/{graph_name}.pt', weights_only=True)
        for lr in args.lrs:
            for seed in args.seeds:
                name = f'{graph_name}_lr_{lr:g}_seed_{seed}'
                target = out / 'runs' / name
                if target.exists():
                    raise FileExistsError(f'Run already exists: {target}; use a new output for a fresh sweep')
                branch, best_epoch, history = fit_branch(train_cache, val_cache, graph,
                    lr=lr, seed=seed, epochs=args.epochs)
                target.mkdir(parents=True)
                with torch.no_grad():
                    z = branch(val_cache['features'], val_cache['base_logits'])
                computed = metrics(val_cache['labels'], z)
                diag = diagnostics(branch, val_cache)
                torch.save(dict(state_dict=branch.state_dict(), best_epoch=best_epoch,
                    baseline_checkpoint_sha256=manifest['baseline_checkpoint_sha256'],
                    cache_manifest_sha256=plan['cache_manifest_sha256']), target / 'best_correction.pt')
                write_json(target / 'config.json', {**plan, 'graph': graph_name, 'lr': lr, 'seed': seed,
                    'trainable_parameters': sum(p.numel() for p in branch.parameters())})
                write_json(target / 'history.json', history)
                write_json(target / 'validation_metrics.json', {**computed, 'best_epoch': best_epoch})
                write_json(target / 'diagnostics.json', diag)
                from vigoemotions_classifications.evaluation import compute_per_label_metrics
                write_json(target / 'per_label_validation_metrics.json', compute_per_label_metrics(
                    val_cache['labels'].numpy(), z.sigmoid().numpy(), mapping))
                probabilities = z.sigmoid().numpy()
                predictions = (probabilities >= .5).astype(int)
                with (target / 'validation_predictions.jsonl').open('w', encoding='utf-8') as stream:
                    for i, sample_id in enumerate(val_cache['ids']):
                        stream.write(json.dumps(dict(id=sample_id, labels=val_cache['labels'][i].int().tolist(),
                            probabilities=probabilities[i].tolist(), predictions=predictions[i].tolist()), ensure_ascii=False) + '\n')
                row = dict(graph=graph_name, lr=lr, seed=seed, best_epoch=best_epoch, **computed,
                           delta_macro_f1=computed['macro_f1'] - baseline['macro_f1'], **diag)
                runs.append(row)
                write_json(out / 'results.json', runs)
    summary = []
    for graph_name in plan['graphs']:
        for lr in args.lrs:
            group = [r for r in runs if r['graph'] == graph_name and r['lr'] == lr]
            scores = [r['macro_f1'] for r in group]
            summary.append(dict(graph=graph_name, lr=lr, num_seeds=len(scores),
                macro_f1_mean=float(np.mean(scores)), macro_f1_std=float(np.std(scores, ddof=1)) if len(scores)>1 else None,
                delta_macro_f1_mean=float(np.mean(scores)) - baseline['macro_f1']))
    write_json(out / 'summary.json', summary)
    true = sorted((r for r in summary if r['graph']=='positive'), key=lambda r:(-r['macro_f1_mean'],r['lr']))[0]
    selected = 'positive' if true['macro_f1_mean'] > baseline['macro_f1'] else 'baseline'
    matched_shuffled = next(r for r in summary if r['graph']=='shuffled_positive' and r['lr']==true['lr'])
    best_shuffled = max(r['macro_f1_mean'] for r in summary if r['graph']=='shuffled_positive')
    write_json(out / 'selection.json', dict(selected=selected,
        selected_lr=true['lr'] if selected=='positive' else None, baseline_metrics=baseline,
        criterion='mean validation macro_f1 across branch shuffle seeds; baseline wins exact ties',
        shuffled_selection_eligible=False, base_model_seed=manifest['base_model_seed'], branch_seeds=args.seeds,
        positive_minus_matched_lr_shuffled=true['macro_f1_mean'] - matched_shuffled['macro_f1_mean'],
        positive_minus_best_shuffled=true['macro_f1_mean'] - best_shuffled,
        limitation='One fixed base checkpoint. Branch seeds vary minibatch order, not encoder initialization.'))
    with (out / 'results.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(runs[0]));writer.writeheader();writer.writerows(runs)
    print('Completed. Selected:', selected, '; baseline Macro-F1:', baseline['macro_f1'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare','train'))
    for name in ('repo-root','baseline-source','data-dir','workspace','output-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--num-workers',type=int,default=2)
    p.add_argument('--lrs',type=float,nargs='+',default=[1e-4,1e-3,3e-3])
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    p.add_argument('--epochs',type=int,default=12)
    args=p.parse_args()
    if args.epochs<2 or len(set(args.lrs))!=len(args.lrs) or any(not math.isfinite(x) or x<=0 for x in args.lrs):
        p.error('Use >=2 epochs and unique positive learning rates')
    if not args.seeds or len(set(args.seeds))!=len(args.seeds) or any(s<0 for s in args.seeds):
        p.error('Use unique nonnegative seeds')
    sys.path.insert(0,str(args.repo_root/'src'))
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if args.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable; enable Kaggle GPU or use --device cpu')
    args.output_dir=args.output_dir.resolve()
    (prepare if args.action=='prepare' else train)(args,args.output_dir)


if __name__=='__main__':
    main()
