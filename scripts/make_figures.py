"""Make the report figures from finished runs (run after run_experiments.py).

    python scripts/make_figures.py

Writes PDF (for the paper) and PNG versions to outputs/figures/:

    pipeline         method overview: training path, then leave-one-out explanation and
                     replacement at inference time
    training_curves  train loss and validation AUC per epoch, main model, all seeds
    roc              test ROC curves of the cosine baseline, the MLP and the Transformer
    examples         corrupted test outfits: leave-one-out verdict and top replacements.
                     Two correct detections and one failure, taken in a fixed random order,
                     so the figure shows the failure mode too instead of only successes.

The example figure shows Polyvore product images: fine for an academic report, but keep it
out of public pages (the dataset is licensed for academic, non-profit research only).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

from fitcheck.data import build_ref_index, load_compatibility, load_items, load_outfits
from fitcheck.embed import to_rgb
from fitcheck.evaluate import load_run
from fitcheck.explain import candidate_scores, corrupt_outfits
from fitcheck.features import FeatureStore, score_outfits

ROOT = Path("data/polyvore_outfits")
RUNS = Path("outputs/runs")
OUT = Path("outputs/figures")
VERSION = "disjoint"
MAIN = "transformer_fashionclip_both"  # chosen on validation AUC
SEEDS = (0, 1, 2)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "figure.dpi": 150})
COLUMN = 3.5  # IEEE single-column width in inches


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf/.png")


PIPELINE_TEXT = {
    "train": "Training",
    "infer": "Explanation and replacement (inference, with the trained model)",
    # (label, x position) per legend entry; colours follow LEGEND_COLORS.
    "legend": [
        ("data", 27),
        ("frozen", 38),
        ("trained", 51),
        ("uses trained model", 64),
        ("output", 87),
    ],
    "row1": [
        "Polyvore\nOutfits\nimage · text\ncategory",
        "Preprocessing\nfill missing text\nwhite background\n224×224",
        "Frozen CLIP /\nFashionCLIP\nViT-B/32\n2×512, L2 norm",
        "Item encoder\nLayerNorm\n+ Linear\n+ category emb.",
        "Transformer\n2 layers\n8 heads\n+ outfit token",
        "Compatibility\nscore\nσ(logit)\n∈ (0, 1)",
    ],
    "train_note": "Negatives: same-category swaps (all or some items), re-drawn every epoch"
    "  ·  BCE loss, AdamW  ·  early stopping on validation AUC  ·  3 seeds",
    "row2": [
        "Outfit\n(n items)",
        "Leave-one-out\nscore the outfit\nwithout each item",
        "Odd item\nlargest score gain",
        "Candidate ranking\nall same-category\ncatalogue items",
        "Top-k\nreplacements",
    ],
    "eval_note": "Evaluation: AUC, FITB (compatibility)  ·  detection accuracy, leave-one-out"
    " vs attention  ·  Recall@k and mean rank (replacement)",
}
DATA, FROZEN, TRAINED, USES, OUTPUT = "#dbe9f6", "#e4e4e4", "#fde2c8", "#e9e1f5", "#d9f0d3"
LEGEND_COLORS = (DATA, FROZEN, TRAINED, USES, OUTPUT)


def pipeline() -> None:
    """Method overview drawn as boxes and arrows (no data needed)."""
    t = PIPELINE_TEXT
    fig, ax = plt.subplots(figsize=(COLUMN * 2, 3.6))
    ax.set(xlim=(-1.5, 101.5), ylim=(0, 48))
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2",
                           fc=color, ec="0.35", lw=0.8)
        )  # fmt: skip
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=5.6)

    def arrows(xs, y, w):
        for left, right in zip(xs, xs[1:], strict=False):
            ax.annotate(
                "", xy=(right - 0.4, y), xytext=(left + w + 0.4, y),
                arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "0.25"},
            )  # fmt: skip

    # Row 1: training path.
    w1, h1, y1 = 14.2, 15, 27
    xs1 = [i * (w1 + 2.96) for i in range(6)]
    colors1 = [DATA, DATA, FROZEN, TRAINED, TRAINED, OUTPUT]
    ax.text(0, 45, t["train"], fontsize=8, weight="bold")
    for x, text, color in zip(xs1, t["row1"], colors1, strict=True):
        box(x, y1, w1, h1, text, color)
    arrows(xs1, y1 + h1 / 2, w1)
    ax.text(50, 23.2, t["train_note"], ha="center", fontsize=5.3, style="italic")

    # Legend for the colours, top right.
    for (label, x), color in zip(t["legend"], LEGEND_COLORS, strict=True):
        ax.add_patch(
            FancyBboxPatch((x, 45), 2.2, 1.8, boxstyle="square,pad=0", fc=color, ec="0.35")
        )
        ax.text(x + 3, 45.9, label, va="center", fontsize=6)

    # Row 2: explanation and replacement. Nothing here is trained: these steps only call the
    # trained compatibility model, hence their own colour.
    w2, h2, y2 = 17, 10.5, 6
    xs2 = [i * (w2 + 3.75) for i in range(5)]
    colors2 = [DATA, USES, OUTPUT, USES, OUTPUT]
    ax.text(0, 19, t["infer"], fontsize=8, weight="bold")
    for x, text, color in zip(xs2, t["row2"], colors2, strict=True):
        box(x, y2, w2, h2, text, color)
    arrows(xs2, y2 + h2 / 2, w2)
    ax.text(50, 1.5, t["eval_note"], ha="center", fontsize=5.3, style="italic")

    save(fig, "pipeline")


def training_curves() -> None:
    fig, (loss_ax, auc_ax) = plt.subplots(1, 2, figsize=(COLUMN * 2, 2.2), layout="constrained")
    for seed in SEEDS:
        history = json.loads((RUNS / f"{MAIN}_s{seed}" / "history.json").read_text())
        epochs = [h["epoch"] for h in history]
        loss_ax.plot(epochs, [h["train_loss"] for h in history], label=f"seed {seed}")
        (line,) = auc_ax.plot(epochs, [h["val_auc"] for h in history], label=f"seed {seed}")
        best = max(history, key=lambda h: h["val_auc"])
        auc_ax.scatter(
            best["epoch"], best["val_auc"], s=40, color=line.get_color(),
            edgecolors="black", linewidths=0.9, zorder=3,
        )  # fmt: skip
    loss_ax.set(xlabel="epoch", ylabel="training loss (BCE)", title="Training loss")
    auc_ax.set(xlabel="epoch", ylabel="validation AUC", title="Validation AUC (dot = kept)")
    for ax in (loss_ax, auc_ax):
        ax.grid(alpha=0.3)
        ax.legend()
    save(fig, "training_curves")


def roc(items, device) -> None:
    test = load_outfits(ROOT, VERSION, "test")
    task = load_compatibility(ROOT, VERSION, "test", build_ref_index(test))
    labels = [e.label for e in task]
    store = FeatureStore(Path(f"embeddings/fashionclip_{VERSION}.npz"), items, "image", device)
    curves = {"Cosine (no training)": score_outfits("cosine", store, [e.item_ids for e in task])}
    for name, run in (("Mean-pool MLP", "mlp_fashionclip_both_s0"), ("Transformer", f"{MAIN}_s0")):
        curves[name] = np.load(RUNS / run / "test_scores.npz")["scores"]

    fig, ax = plt.subplots(figsize=(COLUMN, COLUMN * 0.85))
    for name, scores in curves.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(labels, scores):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random (AUC 0.500)")
    ax.set(xlabel="false positive rate", ylabel="true positive rate", title="Test ROC, FashionCLIP")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    save(fig, "roc")


def load_images(item_ids: set[str]) -> dict[str, Image.Image]:
    table = pq.read_table(
        ROOT / "data" / VERSION / "test.parquet", filters=[("item_id", "in", list(item_ids))]
    )
    return {
        i: to_rgb(Image.open(io.BytesIO(img["bytes"])))
        for i, img in zip(
            table.column("item_id").to_pylist(), table.column("image").to_pylist(), strict=True
        )
    }


def examples(items, device, n_correct: int = 2, n_wrong: int = 1, top_k: int = 3) -> None:
    model, _ = load_run(RUNS / f"{MAIN}_s0", device)
    store = FeatureStore(Path(f"embeddings/fashionclip_{VERSION}.npz"), items, "both", device)
    test = load_outfits(ROOT, VERSION, "test")
    corrupted = corrupt_outfits(test, items, seed=0)
    pool = {}
    for item_id in sorted({i for o in test for i in o.item_ids}):
        pool.setdefault(items[item_id].category, []).append(item_id)

    def prob(outfits):
        return 1 / (1 + np.exp(-score_outfits(model, store, outfits)))

    chosen = {True: [], False: []}
    for idx in np.random.default_rng(0).permutation(len(corrupted)):
        c = corrupted[idx]
        if not 4 <= len(c.item_ids) <= 5:  # readable row width
            continue
        full = prob([c.item_ids])[0]
        reduced = prob([c.item_ids[:i] + c.item_ids[i + 1 :] for i in range(len(c.item_ids))])
        detected = int(reduced.argmax())
        correct = detected == c.position
        if len(chosen[correct]) < (n_correct if correct else n_wrong):
            chosen[correct].append((c, full, reduced - full, detected))
        if len(chosen[True]) == n_correct and len(chosen[False]) == n_wrong:
            break
    rows = chosen[True] + chosen[False]

    suggestions = []
    for c, _, _, detected in rows:
        context = c.item_ids[:detected] + c.item_ids[detected + 1 :]
        candidates = pool[items[c.item_ids[detected]].category]
        rows_t = torch.tensor([store.row[i] for i in candidates], device=device)
        scores = candidate_scores(model, store, context, rows_t)
        suggestions.append([candidates[i] for i in scores.topk(top_k).indices.tolist()])

    needed = {i for c, *_ in rows for i in c.item_ids} | {i for s in suggestions for i in s}
    images = load_images(needed)

    width = 5 + 1 + top_k  # up to 5 items, a gap, then the suggestions
    fig, axes = plt.subplots(len(rows), width, figsize=(COLUMN * 2, 1.35 * len(rows)))
    for r, ((c, full, gains, detected), suggested) in enumerate(
        zip(rows, suggestions, strict=True)
    ):
        for col in range(width):
            axes[r, col].axis("off")
        for i, item_id in enumerate(c.item_ids):
            ax = axes[r, i]
            ax.imshow(images[item_id])
            caption = f"{gains[i]:+.2f}"
            if i == c.position:
                caption += "\n(swapped in)"
            ax.set_title(caption, fontsize=7, color="red" if i == detected else "black")
            if i == detected:
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("red")
                    spine.set_linewidth(2)
        verdict = "correct" if detected == c.position else "wrong item flagged"
        axes[r, 0].text(
            -0.15, 0.5, f"score {full:.2f}\n{verdict}", transform=axes[r, 0].transAxes,
            ha="right", va="center", fontsize=7,
        )  # fmt: skip
        for k, item_id in enumerate(suggested):
            axes[r, 6 + k].imshow(images[item_id])
            axes[r, 6 + k].set_title(f"#{k + 1}", fontsize=7)
        axes[r, 7].text(
            0.5, 1.45, "top-3 replacements", transform=axes[r, 7].transAxes,
            ha="center", fontsize=7, weight="bold",
        )  # fmt: skip
    fig.suptitle(
        "Red: item flagged by leave-one-out. Numbers: score change when the item is removed.",
        fontsize=7,
    )
    save(fig, "examples")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = load_items(ROOT)
    pipeline()
    training_curves()
    roc(items, device)
    examples(items, device)


if __name__ == "__main__":
    main()
