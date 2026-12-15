"""Small Kaggle E3 runner; model, provenance checks and training stay in shared scripts."""
import csv
import hashlib
import json
import math
import statistics
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .preprocessing import ROOT

REPOSITORY_URL = 'https://github.com/hnguyen-beo/ViGoEmotions-Classification.git'


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run_logged(arguments, log_path, *, repo_root=ROOT):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as log:
        log.write(json.dumps(list(map(str, arguments)), ensure_ascii=False) + "\n")
        log.flush()
        with subprocess.Popen(list(map(str, arguments)), cwd=repo_root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, arguments)


def repository_content_index(repo_root=ROOT):
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo_root).decode().split("\0")
    index = {}
    for name in sorted(filter(None, names)):
        if (repo_root / name).is_file():
            index.setdefault(sha256_file(repo_root / name), name)
    return index


def checked_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Đường dẫn không hợp lệ: {relative}")
    return path


def export_run(source, destination, *, repo_root=ROOT, repo_content=None):
    repo_content = repository_content_index(repo_root) if repo_content is None else repo_content
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".export_", dir=destination.parent))
    manifest = {"format_version": 1, "repository_url": REPOSITORY_URL, "repository_commit": source_commit,
                "files": {}, "repository_files": {}}
    try:
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            relative, digest = path.relative_to(source).as_posix(), sha256_file(path)
            if digest in repo_content:
                manifest["repository_files"][relative] = {"path": repo_content[digest], "sha256": digest}
            else:
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                manifest["files"][relative] = {"sha256": digest, "bytes": path.stat().st_size}
        write_json(temporary / "export_manifest.json", manifest)
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest


def restore_run(exported, destination, *, repo_root=ROOT):
    exported, destination = Path(exported), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    manifest = read_json(exported / "export_manifest.json")
    # Kiểm tra tất cả hash trước khi tạo run khôi phục.
    sources = {}
    for relative, info in manifest["files"].items():
        sources[relative] = (checked_path(exported, relative), info["sha256"])
    for relative, info in manifest["repository_files"].items():
        sources[relative] = (checked_path(repo_root, info["path"]), info["sha256"])
    for relative, (path, digest) in sources.items():
        checked_path(destination, relative)
        if sha256_file(path) != digest:
            raise ValueError(f"Hash không khớp khi khôi phục {relative}; dùng checkout {manifest['repository_commit']}.")
    if "code_sha256.json" in sources:
        for relative, digest in read_json(sources["code_sha256.json"][0]).items():
            if sha256_file(checked_path(repo_root, relative)) != digest:
                raise ValueError(f"Source khác phiên bản training: {relative}")
    destination.mkdir(parents=True)
    for relative, (path, _) in sources.items():
        target = checked_path(destination, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return destination


def select_alpha(results, *, alphas, source_commit):
    if len(results) != len(alphas) or not results:
        raise ValueError('Complete the declared alpha runs before selecting a configuration')
    if any(not math.isfinite(row['validation_macro_f1']) for row in results):
        raise ValueError('Validation Macro-F1 must be finite')
    selected = min(results, key=lambda row: (-row['validation_macro_f1'], row['alpha']))
    return {**selected, 'selected_on': 'validation', 'criterion': 'macro_f1',
            'tie_break': 'smallest_alpha', 'full_grid_completed': sorted(alphas) == [0., .1, .3, .5],
            'searched_alphas': list(alphas), 'repository_commit': source_commit}


class E3Sweep:
    """Prepare shared inputs, call one training process per alpha, and export results."""

    def __init__(self, *, config_path, data_dir, embeddings_path, workspace, output_dir,
                 alphas=(0., .1, .3, .5), seed=42, num_workers=2, device='cuda',
                 correlation_path=None, repo_root=ROOT, python=sys.executable):
        if (not alphas or len(set(alphas)) != len(alphas)
                or any(type(a) not in (int, float) or not math.isfinite(a) or not 0 <= a <= 1
                       for a in alphas)):
            raise ValueError('Alphas must be unique finite numbers in [0, 1]')
        self.repo_root = Path(repo_root).resolve()
        self.config_path = Path(config_path).resolve()
        self.data_dir = Path(data_dir).resolve()
        self.embeddings_path = Path(embeddings_path).resolve()
        self.workspace = Path(workspace).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.correlation_path = (Path(correlation_path).resolve() if correlation_path else
                                 self.workspace / 'shared/pearson_train_v1.pt')
        self.alphas, self.seed, self.num_workers = tuple(sorted(alphas)), seed, num_workers
        self.device, self.python = device, str(python)
        self.source_commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=self.repo_root, text=True).strip()

    def prepare(self):
        import torch
        from .preprocessing import verify_data

        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Enable the Kaggle GPU accelerator')
        manifest = verify_data(self.data_dir)
        reference = read_json(self.repo_root / 'docs/e2_paper_s1/embedding_verification.json')
        if sha256_file(self.embeddings_path) != reference['artifact_file_sha256']:
            raise ValueError('Use the verified descriptions_v1.pt from E2')
        config = read_json(self.config_path)
        if not self.correlation_path.exists():
            run_logged([
                self.python, '-B', self.repo_root / 'scripts/build_label_correlation_paper_s1.py',
                '--train-path', self.data_dir / 'train.jsonl',
                '--mapping-path', self.data_dir / 'label_mapping.json',
                '--manifest-path', self.data_dir / 'manifest.json',
                '--sources-path', self.repo_root / config['correlation_sources_path'],
                '--output-path', self.correlation_path,
            ], self.output_dir / 'logs/build_correlation.log', repo_root=self.repo_root)
        gpu = torch.cuda.get_device_name(0) if self.device == 'cuda' else 'cpu'
        report = {'gpu': gpu, 'torch': str(torch.__version__), 'manifest': manifest,
                  'embeddings_sha256': sha256_file(self.embeddings_path),
                  'correlation_sha256': sha256_file(self.correlation_path)}
        write_json(self.output_dir / 'input_verification.json', report)
        write_json(self.output_dir / 'sweep_manifest.json', {
            'experiment': 'E3_paper_s1', 'repository_url': REPOSITORY_URL,
            'repository_commit': self.source_commit, 'seed': self.seed, 'alphas': self.alphas,
            'threshold': .5, 'config_sha256': sha256_file(self.config_path),
            'embeddings_sha256': report['embeddings_sha256'],
            'correlation_sha256': report['correlation_sha256'],
            'selection': 'highest_validation_macro_f1_then_smallest_alpha',
        })
        print(f'Inputs ready. GPU: {gpu}', flush=True)

    def train(self):
        if not self.correlation_path.exists():
            self.prepare()
        repo_content = repository_content_index(self.repo_root)
        results = []
        for alpha in self.alphas:
            name = f'alpha_{alpha:g}_seed_{self.seed}'
            staged, exported = self.workspace / 'runs' / name, self.output_dir / 'runs' / name
            if exported.exists():
                parent = self.workspace / 'rechecked'
                parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=parent) as temporary:
                    restored = restore_run(exported, Path(temporary) / 'run', repo_root=self.repo_root)
                    row = self._result(restored, alpha)
            else:
                if staged.exists():
                    raise FileExistsError(f'Use a new sweep for this unfinished run: {staged}')
                run_logged([
                    self.python, '-B', self.repo_root / 'scripts/train_e3_paper_s1.py',
                    '--config', self.config_path, '--data-dir', self.data_dir,
                    '--embeddings-path', self.embeddings_path, '--correlation-path', self.correlation_path,
                    '--seed', str(self.seed), '--num-workers', str(self.num_workers),
                    '--device', self.device, '--alpha', str(alpha), '--output-dir', staged,
                ], self.output_dir / f'logs/train_{name}.log', repo_root=self.repo_root)
                row = self._result(staged, alpha)
                export_run(staged, exported, repo_root=self.repo_root, repo_content=repo_content)
            results.append({**row, 'run_dir': exported.relative_to(self.output_dir).as_posix()})
            write_json(self.output_dir / 'alpha_results.json', results)
            print(f'Saved {name}: validation Macro-F1={row["validation_macro_f1"]}', flush=True)
        selection = select_alpha(results, alphas=self.alphas, source_commit=self.source_commit)
        write_json(self.output_dir / 'selection.json', selection)
        with (self.output_dir / 'alpha_results.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f'Selected alpha: {selection["alpha"]}; output: {self.output_dir}', flush=True)
        return results

    def _result(self, run, alpha):
        config, metrics = read_json(run / 'config.json'), read_json(run / 'validation_metrics.json')
        if (config['seed'] != self.seed or config['correlation_alpha'] != alpha
                or config['threshold'] != .5 or metrics['threshold'] != .5):
            raise ValueError('Saved run differs from the requested seed/alpha/threshold')
        return {'alpha': alpha, 'seed': self.seed, 'best_epoch': metrics['best_epoch'],
                'validation_macro_f1': metrics['macro_f1'], 'validation_micro_f1': metrics['micro_f1'],
                'validation_loss': metrics['loss'], 'threshold': .5,
                **{f'validation_{key}': metrics[key] for key in
                   ('weighted_f1', 'macro_precision', 'macro_recall', 'subset_accuracy', 'hamming_loss')},
                'checkpoint_sha256': sha256_file(run / 'best_model.pt')}

    def evaluate(self):
        selection = read_json(self.output_dir / 'selection.json')
        exported = checked_path(self.output_dir, selection['run_dir'])
        restored = restore_run(exported, self.workspace / 'evaluation' / exported.name,
                               repo_root=self.repo_root)
        run_logged([
            self.python, '-B', self.repo_root / 'scripts/evaluate_e3_paper_s1.py',
            '--run-dir', restored, '--data-dir', self.data_dir,
            '--output-dir', exported / 'test_evaluation', '--device', self.device,
        ], self.output_dir / 'logs/evaluate_selected.log', repo_root=self.repo_root)
        return read_json(exported / 'test_evaluation/test_metrics.json')


class E3AblationSweep(E3Sweep):
    """Separate graph and head ablations, with paired seeds and mean selection.

    The legacy alpha sweep stays available. Each variant starts from a fresh
    model; shuffled graphs are diagnostics and are excluded from selection.
    """

    def __init__(self, *, stage='graph', seeds=(42,), head_graph='positive_topk',
                 top_k=3, residual_alpha=.1, gated_alpha=1., baseline_source=None, **kwargs):
        from .correlation_graph import correlation_options

        if stage not in ('graph', 'head'):
            raise ValueError('Ablation stage must be graph or head')
        if (not seeds or len(set(seeds)) != len(seeds)
                or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)):
            raise ValueError('Seeds must be unique integers in [0, 2**32)')
        if head_graph not in ('signed', 'positive', 'positive_topk'):
            raise ValueError('Choose an unshuffled graph for the head comparison')
        if type(top_k) is not int or top_k < 1:
            raise ValueError('top_k must be a positive integer')
        if any(type(a) not in (int, float) or not math.isfinite(a) or not 0 < a <= 1
               for a in (residual_alpha, gated_alpha)):
            raise ValueError('Residual and gated alpha must be finite and in (0, 1]')
        super().__init__(seed=seeds[0], alphas=(0.,), **kwargs)
        self.stage, self.seeds = stage, tuple(seeds)
        self.head_graph, self.top_k = head_graph, top_k
        self.residual_alpha, self.gated_alpha = residual_alpha, gated_alpha
        self.baseline_source = Path(baseline_source).resolve() if baseline_source is not None else None
        self.base_config = read_json(self.config_path)
        correlation_options(self.base_config)

    def variants(self):
        baseline = ('baseline', 'embedding_residual', 'signed', 0., True)
        if self.stage == 'graph':
            return [baseline,
                    ('signed_residual', 'embedding_residual', 'signed', self.residual_alpha, True),
                    ('positive_residual', 'embedding_residual', 'positive', self.residual_alpha, True),
                    ('topk_residual', 'embedding_residual', 'positive_topk', self.residual_alpha, True)]
        return [baseline,
                ('graph_residual', 'embedding_residual', self.head_graph, self.residual_alpha, True),
                ('gated', 'gated_logits', self.head_graph, self.gated_alpha, True),
                ('gated_shuffled', 'gated_logits', f'shuffled_{self.head_graph}', self.gated_alpha, False)]

    def _variant_config(self, variant, seed):
        from .correlation_graph import correlation_options

        name, head, graph, alpha, _ = variant
        config = {**self.base_config, 'seed': seed, 'correlation_head': head,
                  'correlation_graph': graph, 'correlation_alpha': alpha,
                  'num_workers': self.num_workers, 'device': self.device,
                  'correlation_top_k': self.top_k if 'topk' in graph else None}
        config.update(correlation_options(config))
        return config

    def _plan(self):
        return {'stage': self.stage, 'seeds': list(self.seeds), 'head_graph': self.head_graph,
                'top_k': self.top_k, 'residual_alpha': self.residual_alpha,
                'gated_alpha': self.gated_alpha,
                'config_sha256': sha256_file(self.config_path),
                'embeddings_sha256': sha256_file(self.embeddings_path),
                'correlation_sha256': sha256_file(self.correlation_path),
                'data_manifest_sha256': sha256_file(self.data_dir / 'manifest.json'),
                'variants': [v[0] for v in self.variants()], 'threshold': .5}

    def _verify_plan(self, *, create=False):
        path = self.output_dir / 'ablation_manifest.json'
        plan = self._plan()
        if path.exists():
            if read_json(path) != plan:
                raise ValueError('Ablation inputs or plan changed; choose a new output directory')
        elif create:
            write_json(path, plan)
        else:
            raise ValueError('Missing ablation manifest; run prepare first')

    def prepare(self):
        # Reject incompatible resumes before replacing any existing manifest.
        if (self.output_dir / 'ablation_manifest.json').exists():
            self._verify_plan()
        super().prepare()
        self._verify_plan(create=True)
        write_json(self.output_dir / 'sweep_manifest.json', {
            **self._plan(), 'sweep_kind': 'ablation', 'repository_commit': self.source_commit,
            'selection': 'mean_validation_macro_f1_across_seeds',
            'shuffled_controls_eligible': False})

    def train(self):
        if not (self.output_dir / 'ablation_manifest.json').exists():
            self.prepare()
        self._verify_plan()
        repo_content = repository_content_index(self.repo_root)
        # Resolve explicit sources for every missing baseline before any training.
        # A missing/mismatched source must not silently trigger another GPU run.
        baseline_sources = {seed: self._find_baseline(seed) for seed in self.seeds
                            if not (self.output_dir / f'runs/baseline_seed_{seed}').exists()}
        results = []
        for variant in self.variants():
            for seed in self.seeds:
                self.seed = seed
                config = self._variant_config(variant, seed)
                name = f'{variant[0]}_seed_{seed}'
                staged, exported = self.workspace / 'runs' / name, self.output_dir / 'runs' / name
                variant_config = self.workspace / 'configs' / f'{name}.json'
                if exported.exists():
                    parent = self.workspace / 'rechecked'
                    parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=parent) as temporary:
                        restored = restore_run(exported, Path(temporary) / 'run', repo_root=self.repo_root)
                        row = self._variant_result(restored, config)
                        reuse = (read_json(restored / 'baseline_reuse.json')
                                 if (restored / 'baseline_reuse.json').exists() else None)
                elif variant[0] == 'baseline' and baseline_sources.get(seed) is not None:
                    row, reuse = self._reuse_baseline(baseline_sources[seed], exported, config, repo_content)
                    print(f'Reused baseline seed {seed}: {reuse["source_run"]}', flush=True)
                else:
                    if staged.exists():
                        raise FileExistsError(f'Use a new output directory for unfinished run: {staged}')
                    write_json(variant_config, config)
                    run_logged([
                        self.python, '-B', self.repo_root / 'scripts/train_e3_paper_s1.py',
                        '--config', variant_config, '--data-dir', self.data_dir,
                        '--embeddings-path', self.embeddings_path, '--correlation-path', self.correlation_path,
                        '--seed', str(seed), '--num-workers', str(self.num_workers),
                        '--device', self.device, '--output-dir', staged,
                    ], self.output_dir / f'logs/train_{name}.log', repo_root=self.repo_root)
                    row = self._variant_result(staged, config)
                    export_run(staged, exported, repo_root=self.repo_root, repo_content=repo_content)
                    reuse = None
                results.append({**row, 'variant': variant[0], 'selection_eligible': variant[4],
                                'baseline_reused': reuse is not None,
                                'baseline_source': reuse['source_run'] if reuse is not None else None,
                                'run_dir': exported.relative_to(self.output_dir).as_posix()})
                write_json(self.output_dir / 'ablation_results.json', results)
                print(f'Saved {name}: validation Macro-F1={row["validation_macro_f1"]}', flush=True)
        summary, selection = summarize_ablations(results, self.variants(), self.seeds)
        write_json(self.output_dir / 'ablation_summary.json', summary)
        write_json(self.output_dir / 'selection.json', {**selection, 'repository_commit': self.source_commit})
        with (self.output_dir / 'ablation_results.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f'Selected variant by mean validation Macro-F1: {selection["variant"]}', flush=True)
        return results

    def _find_baseline(self, seed):
        """Accept a previous sweep or one exported baseline, including read-only mounts.

        Without an explicit source, look only in sibling sweep outputs. Selection
        is deterministic by path, never by validation score. Explicit missing
        seeds fail early; they are not replaced by another seed or a new run.
        """
        if self.baseline_source is not None:
            root = self.baseline_source
            candidate = root if (root / 'export_manifest.json').is_file() else root / f'runs/baseline_seed_{seed}'
            if not (candidate / 'export_manifest.json').is_file():
                raise ValueError(f'No exported baseline for seed {seed} in {root}; '
                                 'provide the previous graph-stage output with all requested seeds')
            return candidate
        candidates = sorted(self.output_dir.parent.glob(f'*/runs/baseline_seed_{seed}/export_manifest.json'))
        return next((path.parent for path in candidates if path.parent.parent.parent != self.output_dir), None)

    def _check_baseline_compatibility(self, run, config):
        import importlib.metadata
        import platform
        import torch
        from .correlation import load_label_correlation
        from .preprocessing import verify_data

        row = self._variant_result(run, config)
        if read_json(run / 'data_manifest.json') != verify_data(self.data_dir):
            raise ValueError('Baseline data manifest differs from this sweep')
        saved = read_json(run / 'config.json')
        if sha256_file(run / saved['embeddings_path']) != sha256_file(self.embeddings_path):
            raise ValueError('Baseline label embeddings differ from this sweep')
        for key in ('descriptions_path', 'sources_path'):
            if sha256_file(run / saved[key]) != sha256_file(self.repo_root / self.base_config[key]):
                raise ValueError(f'Baseline {key} differs from this sweep')
        current = load_label_correlation(
            self.correlation_path, mapping=read_json(self.data_dir / 'label_mapping.json'))['metadata']
        previous = read_json(run / 'correlation_provenance.json')['metadata']
        # Artifact creation timestamps and file hashes may differ across sessions.
        for key in ('correlation_version', 'train_sha256', 'mapping_sha256', 'manifest_sha256',
                    'sources_sha256', 'pearson_sha256', 'normalized_sha256'):
            if previous[key] != current[key]:
                raise ValueError(f'Baseline correlation source differs: {key}')
        environment = read_json(run / 'environment.json')
        expected = {'python': platform.python_version(), 'torch': str(torch.__version__),
                    'cuda_runtime': torch.version.cuda}
        if any(environment.get(key) != value for key, value in expected.items()):
            raise ValueError('Baseline Python/PyTorch/CUDA environment differs from this sweep')
        packages = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
        if sorted((run / 'environment.txt').read_text().splitlines()) != packages:
            raise ValueError('Baseline package versions differ from this sweep')
        runtime = read_json(run / 'runtime.json')
        if runtime['device'] != self.device:
            raise ValueError('Baseline training device differs from this sweep')
        if self.device.startswith('cuda') and runtime['gpu'] != torch.cuda.get_device_name(self.device):
            raise ValueError('Baseline GPU type differs from this sweep')
        return row

    def _reuse_baseline(self, source, exported, config, repo_content):
        parent = self.workspace / 'reused_baselines'
        parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=parent) as temporary:
                restored = restore_run(source, Path(temporary) / 'run', repo_root=self.repo_root)
                row = self._check_baseline_compatibility(restored, config)
                reuse = {'source_run': str(source),
                         'source_export_manifest_sha256': sha256_file(source / 'export_manifest.json'),
                         'checkpoint_sha256': row['checkpoint_sha256'], 'seed': config['seed']}
                # The imported run must stay portable when the original mount disappears.
                # Any earlier test evaluation belongs to the source run, not this sweep.
                shutil.rmtree(restored / 'test_evaluation', ignore_errors=True)
                write_json(restored / 'baseline_reuse.json', reuse)
                export_run(restored, exported, repo_root=self.repo_root, repo_content=repo_content)
                return row, reuse
        except (ValueError, FileNotFoundError) as error:
            raise ValueError(f'Cannot reuse baseline seed {config["seed"]} from {source}: {error}. '
                             'No baseline was retrained; use a compatible export/source/environment.') from error

    def _variant_result(self, run, expected):
        from .correlation_graph import correlation_options

        saved = read_json(run / 'config.json')
        if correlation_options(saved) != correlation_options(expected):
            raise ValueError('Saved graph/head differs from the requested ablation')
        for key, value in expected.items():
            if key in ('embeddings_path', 'descriptions_path', 'sources_path',
                       'correlation_path', 'correlation_sources_path'):
                continue  # Portable run paths; input hashes are checked by the plan/export.
            if key == 'projection_dim' and value is None:
                value = read_json(run / 'embedding_provenance.json')['metadata']['hidden_size']
            if saved.get(key) != value:
                raise ValueError(f'Saved ablation config differs: {key}')
        return {**self._result(run, expected['correlation_alpha']),
                'correlation_head': saved['correlation_head'],
                'correlation_graph': saved['correlation_graph']}

    def evaluate(self):
        self._verify_plan()
        results = read_json(self.output_dir / 'ablation_results.json')
        _, expected = summarize_ablations(results, self.variants(), self.seeds)
        selection = read_json(self.output_dir / 'selection.json')
        if any(selection.get(key) != value for key, value in expected.items()):
            raise ValueError('Selection differs from the completed validation comparison')
        metrics = []
        for row in selection['runs']:
            exported = checked_path(self.output_dir, row['run_dir'])
            restored = restore_run(exported, self.workspace / 'evaluation' / exported.name,
                                   repo_root=self.repo_root)
            config = self._variant_config(next(v for v in self.variants()
                                              if v[0] == selection['variant']), row['seed'])
            self.seed = row['seed']
            checked = self._variant_result(restored, config)
            if checked['checkpoint_sha256'] != row['checkpoint_sha256']:
                raise ValueError('Selected checkpoint changed')
            run_logged([
                self.python, '-B', self.repo_root / 'scripts/evaluate_e3_paper_s1.py',
                '--run-dir', restored, '--data-dir', self.data_dir,
                '--output-dir', exported / 'test_evaluation', '--device', self.device,
            ], self.output_dir / f'logs/evaluate_{exported.name}.log', repo_root=self.repo_root)
            metrics.append({'seed': row['seed'], **read_json(exported / 'test_evaluation/test_metrics.json')})
        write_json(self.output_dir / 'test_results.json', metrics)
        return metrics


def summarize_ablations(results, variants, seeds):
    """Select a configuration across all paired seeds, never the best seed."""
    expected = {(v[0], seed) for v in variants for seed in seeds}
    actual = [(r['variant'], r['seed']) for r in results]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Complete every declared variant and seed before selection')
    summary = []
    for name, _, _, _, eligible in variants:
        rows = [r for r in results if r['variant'] == name]
        scores = [r['validation_macro_f1'] for r in rows]
        if not all(math.isfinite(s) for s in scores):
            raise ValueError('Validation Macro-F1 must be finite')
        summary.append({'variant': name, 'selection_eligible': eligible, 'num_seeds': len(seeds),
                        'macro_f1_mean': statistics.mean(scores),
                        'macro_f1_std': statistics.stdev(scores) if len(scores) > 1 else None,
                        **{f'{key}_mean': statistics.mean(r[f'validation_{key}'] for r in rows)
                           for key in ('micro_f1', 'weighted_f1', 'macro_precision', 'macro_recall',
                                       'subset_accuracy', 'hamming_loss')}})
    # Stable min preserves the declared order, preferring baseline on exact ties.
    selected = min((r for r in summary if r['selection_eligible']), key=lambda r: -r['macro_f1_mean'])
    return summary, {'variant': selected['variant'], 'selected_on': 'validation',
                     'criterion': 'mean_macro_f1_across_seeds', 'tie_break': 'declared_variant_order',
                     'seeds': list(seeds), 'full_comparison_completed': True,
                     'runs': [r for r in results if r['variant'] == selected['variant']]}

