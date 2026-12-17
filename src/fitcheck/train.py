"""Train an outfit compatibility model on frozen item embeddings.

    python -m fitcheck.train --model transformer --encoder fashionclip --modality both --seed 0

Positives are the real training outfits. Negatives are made fresh every epoch by swapping items
for random training items of the same category, the way the official compatibility negatives
are built, so the model cannot tell them apart just by which categories an outfit contains.
Part of the negatives swap only some of the items, which teaches the model to notice a single
item that does not fit (the case the odd-item detector has to handle).

Early stopping watches AUC on the official validation compatibility set. The best weights,
the full configuration and the per-epoch history are written to outputs/runs/<run name>/.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from fitcheck.data import Outfit, build_ref_index, load_compatibility, load_items, load_outfits
from fitcheck.features import MODALITIES, FeatureStore, score_outfits
from fitcheck.model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class NegativeSampler:
    """Corrupt outfits by replacing items with random same-category items from a fixed pool."""

    def __init__(self, outfits: list[Outfit], items, rng: random.Random):
        self.category = {i: items[i].category for o in outfits for i in o.item_ids}
        self.pool = defaultdict(list)
        for item_id, category in sorted(self.category.items()):
            self.pool[category].append(item_id)
        self.rng = rng

    def swap(self, item_id: str) -> str:
        return self.rng.choice(self.pool[self.category[item_id]])

    def corrupt(self, outfit: tuple[str, ...], partial_rate: float) -> tuple[str, ...]:
        n_swap = len(outfit)
        if self.rng.random() < partial_rate:
            n_swap = self.rng.randint(1, len(outfit) - 1)
        positions = set(self.rng.sample(range(len(outfit)), n_swap))
        return tuple(self.swap(i) if p in positions else i for p, i in enumerate(outfit))


def run_name(args) -> str:
    suffix = "_no-input-norm" if args.no_input_norm else ""
    return f"{args.model}_{args.encoder}_{args.modality}{suffix}_s{args.seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an outfit compatibility model.")
    parser.add_argument("--model", choices=("mlp", "transformer"), default="transformer")
    parser.add_argument("--encoder", choices=("clip", "fashionclip"), default="clip")
    parser.add_argument("--modality", choices=MODALITIES, default="both")
    parser.add_argument("--version", default="disjoint")
    parser.add_argument("--seed", type=int, default=0)
    # model size
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    # optimisation
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--partial-negatives", type=float, default=0.5)
    parser.add_argument(
        "--no-input-norm",
        action="store_true",
        help="ablation: skip the LayerNorm that standardises item vectors before projection",
    )
    # paths
    parser.add_argument("--root", type=Path, default=Path("data/polyvore_outfits"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/runs"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out_dir / run_name(args)
    out.mkdir(parents=True, exist_ok=True)

    items = load_items(args.root)
    store = FeatureStore(
        args.embeddings / f"{args.encoder}_{args.version}.npz", items, args.modality, device
    )
    train = load_outfits(args.root, args.version, "train")
    valid = load_outfits(args.root, args.version, "valid")
    valid_task = load_compatibility(args.root, args.version, "valid", build_ref_index(valid))
    valid_outfits = [e.item_ids for e in valid_task]
    valid_labels = [e.label for e in valid_task]
    sampler = NegativeSampler(train, items, random.Random(args.seed))

    model_kwargs = {"d_model": args.d_model, "dropout": args.dropout}
    if args.no_input_norm:
        model_kwargs["input_norm"] = False
    if args.model == "transformer":
        model_kwargs |= {"n_heads": args.n_heads, "n_layers": args.n_layers}
    model = build_model(args.model, store.dim, **model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    config = vars(args) | {"in_dim": store.dim, "model_kwargs": model_kwargs}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    print(f"{run_name(args)}: {sum(p.numel() for p in model.parameters()):,} parameters")
    history, best_auc, bad_epochs = [], -1.0, 0
    for epoch in range(1, args.max_epochs + 1):
        start = time.time()
        examples = [(o.item_ids, 1.0) for o in train]
        examples += [(sampler.corrupt(o.item_ids, args.partial_negatives), 0.0) for o in train]
        random.shuffle(examples)

        model.train()
        total_loss = 0.0
        for b in range(0, len(examples), args.batch_size):
            outfits, labels = zip(*examples[b : b + args.batch_size], strict=True)
            features, categories, mask = store.batch(outfits)
            logits = model(features, categories, mask)
            loss = loss_fn(logits, torch.tensor(labels, device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(outfits)

        val_auc = roc_auc_score(valid_labels, score_outfits(model, store, valid_outfits))
        history.append(
            {"epoch": epoch, "train_loss": total_loss / len(examples), "val_auc": val_auc}
        )
        improved = val_auc > best_auc
        if improved:
            best_auc, bad_epochs = val_auc, 0
            torch.save({"config": config, "state_dict": model.state_dict()}, out / "best.pt")
        else:
            bad_epochs += 1
        print(
            f"epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  val AUC {val_auc:.4f}"
            f"{'  *' if improved else ''}  ({time.time() - start:.1f}s)"
        )
        (out / "history.json").write_text(json.dumps(history, indent=2))
        if bad_epochs >= args.patience:
            print(f"early stopping: no improvement for {args.patience} epochs")
            break

    print(f"best val AUC {best_auc:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
