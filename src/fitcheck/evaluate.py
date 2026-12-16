"""Evaluate trained runs and the training-free cosine baseline on the test split.

    python -m fitcheck.evaluate                  # every run under outputs/runs + cosine baselines

Two standard Polyvore Outfits tasks:

    compatibility  AUC of telling real outfits from random ones (compatibility_test.txt)
    FITB           accuracy of picking the missing item out of four (fill_in_blank_test.json)

Per-run metrics go to outputs/runs/<run>/test_metrics.json (plus the raw test scores, for the
ROC figure). outputs/results/summary.{csv,md} averages the seeds of each configuration.
Configurations should be compared on val_auc; test numbers are reported, not used to choose.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from fitcheck.data import (
    CompatibilityExample,
    FITBQuestion,
    build_ref_index,
    load_compatibility,
    load_fitb,
    load_items,
    load_outfits,
)
from fitcheck.features import MODALITIES, FeatureStore, score_outfits
from fitcheck.model import build_model

ENCODERS = ("clip", "fashionclip")


def compatibility_auc(model, store, task: list[CompatibilityExample]) -> tuple[float, np.ndarray]:
    scores = score_outfits(model, store, [e.item_ids for e in task])
    return float(roc_auc_score([e.label for e in task], scores)), scores


def fitb_accuracy(model, store, questions: list[FITBQuestion]) -> float:
    """Score the outfit completed with each candidate; the highest-scoring one is the answer."""
    completed = [q.context + (c,) for q in questions for c in q.candidates]
    scores = score_outfits(model, store, completed).reshape(len(questions), -1)
    answers = np.array([q.answer for q in questions])
    return float((scores.argmax(axis=1) == answers).mean())


def load_run(run_dir: Path, device: torch.device):
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = build_model(config["model"], config["in_dim"], **config["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), config


def summarize(rows: list[dict], out_dir: Path) -> None:
    """Average each (model, encoder, modality) over seeds and write CSV + Markdown tables."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["encoder"], row["modality"])].append(row)

    metrics = ("val_auc", "val_auc_clean", "test_auc", "test_fitb")
    table = []
    for (model, encoder, modality), runs in sorted(groups.items()):
        entry = {"model": model, "encoder": encoder, "modality": modality, "seeds": len(runs)}
        for m in metrics:
            values = [r[m] for r in runs if r.get(m) is not None]
            if len(values) > 1:
                entry[m] = f"{np.mean(values):.4f} ± {np.std(values):.4f}"
            else:
                entry[m] = f"{values[0]:.4f}" if values else "-"
        table.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    header = list(table[0])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(r[h]) for h in header) + " |" for r in table]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate runs on the test split.")
    parser.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--root", type=Path, default=Path("data/polyvore_outfits"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/results"))
    parser.add_argument("--version", default="disjoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = load_items(args.root)
    ref_index = build_ref_index(load_outfits(args.root, args.version, "test"))
    compat = load_compatibility(args.root, args.version, "test", ref_index)
    fitb = load_fitb(args.root, args.version, "test", ref_index)

    # The validation split shares items with train (about a quarter of them in "disjoint"), so
    # validation AUC is also measured on the examples that contain no training item at all.
    # Model selection is then checked against this clean subset.
    train_items = {i for o in load_outfits(args.root, args.version, "train") for i in o.item_ids}
    valid_ref = build_ref_index(load_outfits(args.root, args.version, "valid"))
    valid_clean = [
        e
        for e in load_compatibility(args.root, args.version, "valid", valid_ref)
        if not train_items.intersection(e.item_ids)
    ]
    positives = sum(e.label for e in valid_clean)
    print(
        f"clean validation subset: {len(valid_clean)} examples "
        f"({positives} positive, {len(valid_clean) - positives} negative)"
    )

    stores = {}

    def store_for(encoder: str, modality: str) -> FeatureStore:
        if (encoder, modality) not in stores:
            path = args.embeddings / f"{encoder}_{args.version}.npz"
            stores[encoder, modality] = FeatureStore(path, items, modality, device)
        return stores[encoder, modality]

    rows = []
    for encoder in ENCODERS:
        for modality in MODALITIES:
            store = store_for(encoder, modality)
            auc, _ = compatibility_auc("cosine", store, compat)
            fitb_acc = fitb_accuracy("cosine", store, fitb)
            rows.append(
                {
                    "model": "cosine",
                    "encoder": encoder,
                    "modality": modality,
                    "seed": None,
                    "val_auc": None,
                    "val_auc_clean": None,
                    "test_auc": auc,
                    "test_fitb": fitb_acc,
                }
            )

    for run_dir in sorted(p.parent for p in args.runs.glob("*/best.pt")):
        model, config = load_run(run_dir, device)
        store = store_for(config["encoder"], config["modality"])
        auc, scores = compatibility_auc(model, store, compat)
        history = json.loads((run_dir / "history.json").read_text())
        row = {
            "model": config["model"],
            "encoder": config["encoder"],
            "modality": config["modality"],
            "seed": config["seed"],
            "val_auc": max(h["val_auc"] for h in history),
            "val_auc_clean": compatibility_auc(model, store, valid_clean)[0],
            "test_auc": auc,
            "test_fitb": fitb_accuracy(model, store, fitb),
        }
        (run_dir / "test_metrics.json").write_text(json.dumps(row, indent=2))
        np.savez(run_dir / "test_scores.npz", scores=scores, labels=[e.label for e in compat])
        print(f"{run_dir.name}: test AUC {row['test_auc']:.4f}  FITB {row['test_fitb']:.4f}")
        rows.append(row)

    summarize(rows, args.out_dir)


if __name__ == "__main__":
    main()
