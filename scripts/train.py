"""Train the E1 ViSoBERT baseline on the preprocessed data."""

import argparse
import json
import sys
from pathlib import Path

# Allow running this script directly from a source checkout.
if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo_root), str(repo_root / "src")]

from config import ARTIFACTS_DIR, BACKBONE, CONFIG, DATA_DIR, DATASET, DROPOUT, MAX_LENGTH
from vigoemotions_classifications.dataset import build_loaders
from vigoemotions_classifications.models.baseline import BaselineModel
from vigoemotions_classifications.preprocessing import load_mapping
from vigoemotions_classifications.trainer import fit, set_seed, smoke_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, help="New or empty run directory.")
    parser.add_argument("--backbone", default=BACKBONE, help="Model ID or local directory.")
    parser.add_argument("--revision", help="Backbone revision for both model and tokenizer.")
    parser.add_argument("--dataset-revision", help="Dataset revision to record in the run config.")
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--device", default=CONFIG["device"])
    parser.add_argument("--smoke-test", action="store_true", help="Train up to two batches.")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.max_length) < 1:
        parser.error("--batch-size, --epochs and --max-length must be positive")
    return args


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    splits = ("train",) if args.smoke_test else ("train", "validation")
    for filename in ("label_mapping.json", *(f"{split}.jsonl" for split in splits)):
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run notebooks/02_preprocessing.ipynb first.")
    mapping = load_mapping(data_dir / "label_mapping.json")

    output_dir = args.output_dir or ARTIFACTS_DIR / "experiments" / "E1" / f"seed_{args.seed}"
    if not args.smoke_test and output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise FileExistsError(f"Choose a new or empty --output-dir: {output_dir}")

    config = {
        **CONFIG,
        "experiment": "E1",
        "data_dir": str(data_dir),
        "dataset": DATASET,
        "dataset_revision": args.dataset_revision,
        "backbone": args.backbone,
        "revision": args.revision,
        "num_labels": len(mapping),
        "dropout": DROPOUT,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "max_length": args.max_length,
        "device": args.device,
    }
    set_seed(args.seed)
    loaders = build_loaders(
        data_dir, args.backbone, len(mapping), args.max_length, args.batch_size,
        seed=args.seed, splits=splits, revision=args.revision,
    )
    model = BaselineModel(args.backbone, len(mapping), dropout=DROPOUT, revision=args.revision)

    if args.smoke_test:
        loss = smoke_test(model, loaders["train"], args.device, lr=config["lr"])
        print(f"Smoke test passed on {args.device}, training loss = {loss:.4f}")
        return

    result = fit(
        model, loaders["train"], loaders["validation"], config, output_dir, mapping=mapping,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
