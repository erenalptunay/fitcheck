"""Odd-item detection and replacement on corrupted test outfits.

    python -m fitcheck.explain                   # every "both"-modality run + cosine baselines

Benchmark. Every test outfit with at least 3 items gets one item swapped for a random test item
of the same category (fixed seed). The swapped position is the ground truth.

Detection: which item does not belong?
    leave-one-out  score the outfit without each item; the item whose removal raises the score
                   most is the odd one. Works for any scorer, including the training-free cosine.
    attention      read the outfit token's last-layer attention (Transformer only). Whether an
                   odd item should get the least or the most attention is not obvious, so both
                   rules are reported rather than picking the better one after the fact.
    random         expected accuracy of guessing, mean of 1/len(outfit).

Replacement: rank every test item of the swapped item's category (thousands of candidates) by
the score of the outfit completed with it. Recall@k = share of outfits whose original item is
in the top k. "oracle" gives the true position; "end-to-end" uses the leave-one-out position
and counts a miss whenever detection was wrong. Replacement is scored on a fixed random subset.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from fitcheck.data import Item, Outfit, load_items, load_outfits
from fitcheck.evaluate import load_run
from fitcheck.features import FeatureStore, score_outfits
from fitcheck.model import OutfitTransformer, cosine_score


@dataclass(frozen=True)
class CorruptedOutfit:
    item_ids: tuple[str, ...]
    position: int  # index of the swapped-in item
    original: str  # the item that was there before


def corrupt_outfits(
    outfits: list[Outfit], items: dict[str, Item], seed: int, min_size: int = 3
) -> list[CorruptedOutfit]:
    """Swap one random item per outfit for a random same-category item from the same split."""
    rng = random.Random(seed)
    pool = defaultdict(list)
    for item_id in sorted({i for o in outfits for i in o.item_ids}):
        pool[items[item_id].category].append(item_id)

    corrupted = []
    for outfit in outfits:
        if len(outfit.item_ids) < min_size:
            continue
        position = rng.randrange(len(outfit.item_ids))
        original = outfit.item_ids[position]
        replacement = original
        while replacement in outfit.item_ids:
            replacement = rng.choice(pool[items[original].category])
        ids = list(outfit.item_ids)
        ids[position] = replacement
        corrupted.append(CorruptedOutfit(tuple(ids), position, original))
    return corrupted


def leave_one_out(model, store: FeatureStore, outfits: list[tuple[str, ...]]) -> list[np.ndarray]:
    """For each outfit, the score gain from removing each item (higher = more likely odd)."""
    reduced = [o[:i] + o[i + 1 :] for o in outfits for i in range(len(o))]
    reduced_scores = score_outfits(model, store, reduced)
    full_scores = score_outfits(model, store, outfits)
    gains, start = [], 0
    for outfit, full in zip(outfits, full_scores, strict=True):
        gains.append(reduced_scores[start : start + len(outfit)] - full)
        start += len(outfit)
    return gains


@torch.no_grad()
def outfit_attention(
    model: OutfitTransformer, store: FeatureStore, outfits, batch_size: int = 1024
) -> list[np.ndarray]:
    """Last-layer attention from the outfit token to each item."""
    model.eval()
    weights = []
    for start in range(0, len(outfits), batch_size):
        chunk = outfits[start : start + batch_size]
        _, attention = model(*store.batch(chunk), return_attention=True)
        attention = attention.float().cpu().numpy()
        weights += [attention[b, : len(o)] for b, o in enumerate(chunk)]
    return weights


@torch.no_grad()
def candidate_scores(model, store, context, candidate_rows, batch_size=4096) -> torch.Tensor:
    """Score `context + [candidate]` for every candidate row, building tensors on the device."""
    if model != "cosine":
        model.eval()
    ctx_features, ctx_categories, ctx_mask = store.batch([context])
    scores = []
    for start in range(0, len(candidate_rows), batch_size):
        rows = candidate_rows[start : start + batch_size]
        k = len(rows)
        features = torch.cat([ctx_features.expand(k, -1, -1), store.vectors[rows][:, None]], 1)
        categories = torch.cat(
            [ctx_categories.expand(k, -1), store.categories[rows][:, None]], dim=1
        )
        mask = torch.ones(k, features.shape[1], dtype=torch.bool, device=features.device)
        if model == "cosine":
            scores.append(cosine_score(features, mask))
        else:
            scores.append(model(features, categories, mask).float())
    return torch.cat(scores)


def replacement_ranks(model, store, items, sample, pool_rows, positions) -> np.ndarray:
    """Rank of the original item among all same-category candidates, as a fraction of the
    pool (0 = ranked first, 1 = ranked last; random ranking averages 0.5)."""
    ranks = []
    for outfit, position in zip(sample, positions, strict=True):
        context = outfit.item_ids[:position] + outfit.item_ids[position + 1 :]
        rows = pool_rows[items[outfit.item_ids[position]].category]
        scores = candidate_scores(model, store, context, rows)
        original = scores[(rows == store.row[outfit.original]).nonzero()[0, 0]]
        ranks.append((int((scores > original).sum()), len(rows)))
    return np.array(ranks)


def random_recall(sample, items, pool_rows, k: int) -> float:
    """Expected Recall@k of a random ranking: k / pool size, averaged over the sample."""
    return float(np.mean([min(k / len(pool_rows[items[c.original].category]), 1) for c in sample]))


def explain_run(model, store, items, corrupted, sample_idx, pool_rows, ks=(1, 10)) -> dict:
    truth = np.array([c.position for c in corrupted])
    gains = leave_one_out(model, store, [c.item_ids for c in corrupted])
    loo_pred = np.array([g.argmax() for g in gains])
    metrics = {"detect_loo": float((loo_pred == truth).mean())}

    if isinstance(model, OutfitTransformer):
        attention = outfit_attention(model, store, [c.item_ids for c in corrupted])
        metrics["detect_attn_min"] = float(
            np.mean([a.argmin() == t for a, t in zip(attention, truth, strict=True)])
        )
        metrics["detect_attn_max"] = float(
            np.mean([a.argmax() == t for a, t in zip(attention, truth, strict=True)])
        )

    sample = [corrupted[i] for i in sample_idx]
    ranks = replacement_ranks(model, store, items, sample, pool_rows, [c.position for c in sample])
    oracle, pool_size = ranks[:, 0], ranks[:, 1]
    detected_right = loo_pred[sample_idx] == truth[sample_idx]
    for k in ks:
        metrics[f"recall@{k}_oracle"] = float((oracle < k).mean())
        metrics[f"recall@{k}_end2end"] = float(((oracle < k) & detected_right).mean())
    metrics["rank_pct_oracle"] = float((oracle / (pool_size - 1)).mean())
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Odd-item detection and replacement.")
    parser.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--modality", default="both", help="evaluate runs with this modality")
    parser.add_argument("--root", type=Path, default=Path("data/polyvore_outfits"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/results"))
    parser.add_argument("--version", default="disjoint")
    parser.add_argument("--replacement-sample", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = load_items(args.root)
    test = load_outfits(args.root, args.version, "test")
    corrupted = corrupt_outfits(test, items, args.seed)
    sample_idx = np.random.default_rng(args.seed).choice(
        len(corrupted), size=min(args.replacement_sample, len(corrupted)), replace=False
    )
    random_guess = float(np.mean([1 / len(c.item_ids) for c in corrupted]))
    print(f"{len(corrupted)} corrupted test outfits, random detection = {random_guess:.4f}")

    stores, pools = {}, {}

    def store_for(encoder: str):
        if encoder not in stores:
            path = args.embeddings / f"{encoder}_{args.version}.npz"
            store = FeatureStore(path, items, args.modality, device)
            pool = defaultdict(list)
            for item_id in sorted({i for o in test for i in o.item_ids}):
                pool[items[item_id].category].append(store.row[item_id])
            stores[encoder] = store
            pools[encoder] = {c: torch.tensor(r, device=device) for c, r in pool.items()}
        return stores[encoder], pools[encoder]

    rows = []
    for encoder in ("clip", "fashionclip"):
        store, pool_rows = store_for(encoder)
        metrics = explain_run("cosine", store, items, corrupted, sample_idx, pool_rows)
        rows.append({"model": "cosine", "encoder": encoder, "seed": None, **metrics})
        print(f"cosine_{encoder}: {metrics}")

    for run_dir in sorted(p.parent for p in args.runs.glob(f"*_{args.modality}_s*/best.pt")):
        model, config = load_run(run_dir, device)
        store, pool_rows = store_for(config["encoder"])
        metrics = explain_run(model, store, items, corrupted, sample_idx, pool_rows)
        row = {"model": config["model"], "encoder": config["encoder"], "seed": config["seed"]}
        rows.append(row | metrics)
        (run_dir / "explain_metrics.json").write_text(json.dumps(rows[-1], indent=2))
        print(f"{run_dir.name}: {metrics}")

    # What guessing would score; end-to-end needs both a right guess and a right ranking.
    sample = [corrupted[i] for i in sample_idx]
    _, pool_rows = store_for("clip")
    chance = {"rank_pct_oracle": 0.5}
    for k in (1, 10):
        chance[f"recall@{k}_oracle"] = random_recall(sample, items, pool_rows, k)
        chance[f"recall@{k}_end2end"] = chance[f"recall@{k}_oracle"] * random_guess
    rows.insert(0, {"model": "random", "encoder": "-", "seed": None, **chance})
    for m in ("detect_loo", "detect_attn_min", "detect_attn_max"):
        rows[0][m] = random_guess

    # Recall@k only means something next to the number of candidates it was chosen from.
    pool_sizes = np.array([len(pool_rows[items[c.original].category]) for c in sample])
    notes = [
        f"Corrupted test outfits: {len(corrupted)}; replacement scored on {len(sample)} of them.",
        f"Replacement candidates per outfit: mean {pool_sizes.mean():,.0f}, "
        f"median {np.median(pool_sizes):,.0f}, min {pool_sizes.min():,}, "
        f"max {pool_sizes.max():,}.",
        "Candidates per category: "
        + ", ".join(
            f"{c} {len(r):,}" for c, r in sorted(pool_rows.items(), key=lambda p: -len(p[1]))
        )
        + ".",
    ]
    write_summary(rows, args.out_dir, notes)


def write_summary(rows: list[dict], out_dir: Path, notes: list[str]) -> None:
    """Average seeds per (model, encoder) and write a Markdown table under the notes."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["encoder"])].append(row)
    metrics = sorted({k for r in rows for k in r} - {"model", "encoder", "seed"})

    header = ["model", "encoder", "seeds", *metrics]
    lines = [*notes, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for (model, encoder), runs in sorted(groups.items(), key=lambda g: g[0] != ("random", "-")):
        cells = [model, encoder, str(len(runs))]
        for m in metrics:
            values = [r[m] for r in runs if m in r]
            if not values:
                cells.append("-")
            elif len(values) == 1:
                cells.append(f"{values[0]:.4f}")
            else:
                cells.append(f"{np.mean(values):.4f} ± {np.std(values):.4f}")
        lines.append("| " + " | ".join(cells) + " |")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "explain_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
