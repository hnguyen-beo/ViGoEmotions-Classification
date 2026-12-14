"""Small Kaggle E3 runner; model, provenance checks and training stay in shared scripts."""
import csv
import hashlib
import json
import math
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

