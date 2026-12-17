"""Export trained Transformers as Hugging Face model folders (weights, config, model card).

    python scripts/export_hub.py                   # writes outputs/hub/<repo name>/
    hf upload erenalptunay/<repo name> outputs/hub/<repo name>

For each exported configuration the seed with the best validation AUC is chosen (never the
test set). The script only writes local folders: uploading is a separate, deliberate step.
Each folder is reloaded with from_pretrained and checked to give identical scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fitcheck.embed import ENCODERS
from fitcheck.evaluate import load_run
from fitcheck.model import CATEGORIES, OutfitTransformer

HUB_USER = "erenalptunay"
GITHUB = "https://github.com/erenalptunay/fitcheck"
DATASET = "https://huggingface.co/datasets/mvasil/polyvore-outfits"

# Hub repo name -> (run name prefix, one-line description)
EXPORTS = {
    "fitcheck-outfit-transformer": (
        "transformer_fashionclip_both",
        "image + text features (the main model)",
    ),
    "fitcheck-outfit-transformer-image": (
        "transformer_fashionclip_image",
        "image features only (for photos without a product title)",
    ),
}


def load_seeds(runs: Path, prefix: str) -> list[dict]:
    """test_metrics.json (plus leave-one-out accuracy, if evaluated) of every seed of a config."""
    seeds = []
    for run_dir in sorted(runs.glob(f"{prefix}_s*")):
        metrics = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
        explain = run_dir / "explain_metrics.json"
        if explain.exists():
            metrics["detect_loo"] = json.loads(explain.read_text(encoding="utf-8"))["detect_loo"]
        metrics["run_dir"] = run_dir
        seeds.append(metrics)
    if not seeds:
        raise FileNotFoundError(f"no runs named {prefix}_s* in {runs}")
    return seeds


def mean_std(seeds: list[dict], key: str, percent: bool = False) -> str:
    """Mean ± standard deviation over seeds, as a fraction (0.920) or a percentage (62.1%)."""
    values = np.array([s[key] for s in seeds])
    if percent:
        return f"{values.mean() * 100:.1f} ± {values.std() * 100:.1f}%"
    return f"{values.mean():.3f} ± {values.std():.3f}"


def check_reload(model: OutfitTransformer, folder: Path) -> None:
    """The saved folder must reproduce the original model's scores exactly."""
    reloaded = OutfitTransformer.from_pretrained(folder)
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(8, 6, model.items.project.in_features, generator=generator)
    features = torch.nn.functional.normalize(features, dim=-1)
    categories = torch.randint(1, len(CATEGORIES), (8, 6), generator=generator)
    mask = torch.ones(8, 6, dtype=torch.bool)
    mask[:4, 4:] = False  # some shorter outfits, to exercise padding
    with torch.no_grad():
        if not torch.equal(model(features, categories, mask), reloaded(features, categories, mask)):
            raise RuntimeError(f"{folder}: reloaded model gives different scores")


def model_card(
    repo: str,
    description: str,
    modality: str,
    chosen: dict,
    seeds: list[dict],
    n_params: int,
    encoder: tuple[str, str],
) -> str:
    encoder_repo, encoder_revision = encoder
    uses_text = modality == "both"
    in_dim = 1024 if uses_text else 512
    categories = ", ".join(f"`{c}`" for c in CATEGORIES[1:])
    fitb = mean_std(seeds, "test_fitb", percent=True)
    loo_row = ""
    if "detect_loo" in chosen:
        loo_row = (
            f"| Odd-item detection, leave-one-out (random: 21.6%) | "
            f"{chosen['detect_loo'] * 100:.1f}% | {mean_std(seeds, 'detect_loo', percent=True)} |\n"
        )
    text_lines = (
        "    tokens = tokenizer([t for _, t, _ in items], padding=True, truncation=True,\n"
        '                       max_length=77, return_tensors="pt")\n'
        "    text = F.normalize(clip.get_text_features(**tokens).pooler_output, dim=-1)\n"
        "    features = torch.cat([image, text], dim=-1)[None]  # image first, then text\n"
        if uses_text
        else "    features = image[None]\n"
    )
    item_example = (
        '    ("top.jpg", "white cotton shirt", "tops"),\n'
        '    ("trousers.jpg", "navy tailored trousers", "bottoms"),\n'
        '    ("shoes.jpg", "brown leather loafers", "shoes"),\n'
    )
    return f"""---
license: cc-by-nc-4.0
library_name: fitcheck
tags:
- fashion
- outfit-compatibility
- explainable-ai
- pytorch
datasets:
- mvasil/polyvore-outfits
metrics:
- roc_auc
- accuracy
---

# {repo}

Outfit compatibility model from [fitcheck]({GITHUB}), {description}.
Given the items of an outfit it returns a 0-1 compatibility score. Removing each item in
turn and re-scoring (leave-one-out) points to the item that does not fit, with no separate
detector trained for it.

## Model

- **Input:** one vector per item from a frozen
  [FashionCLIP]({f"https://huggingface.co/{encoder_repo}"}) (ViT-B/32, revision
  `{encoder_revision[:7]}`): {"512-d image + 512-d text" if uses_text else "512-d image"},
  each L2-normalised ({in_dim} values per item), plus the item's category.
- **Architecture:** a 2-layer Transformer encoder (8 heads, width 256) over the items plus a
  learned outfit token whose output is the score. No positional encoding: an outfit is a set.
- **Size:** {n_params / 1e6:.2f} M parameters. FashionCLIP itself is not included.
- **Categories:** {categories}.

## Results

Polyvore Outfits, disjoint split (no item shared between train and test). This checkpoint is
seed {chosen["seed"]}, chosen by validation AUC; the last column averages 3 seeds.

| Metric | This checkpoint | 3 seeds |
|---|---|---|
| Compatibility AUC | {chosen["test_auc"]:.3f} | {mean_std(seeds, "test_auc")} |
| Fill-in-the-blank accuracy (4 options) | {chosen["test_fitb"] * 100:.1f}% | {fitb} |
{loo_row}
## Usage

```bash
pip install git+{GITHUB}
```

```python
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPTokenizerFast

from fitcheck.embed import PREPROCESS, to_rgb
from fitcheck.model import CATEGORY_INDEX, OutfitTransformer

# the exact FashionCLIP version the model was trained with
ENCODER, REVISION = "{encoder_repo}", "{encoder_revision}"
clip = CLIPModel.from_pretrained(ENCODER, revision=REVISION).eval()
tokenizer = CLIPTokenizerFast.from_pretrained(ENCODER, revision=REVISION)
model = OutfitTransformer.from_pretrained("{HUB_USER}/{repo}")

items = [  # (image, product title, category)
{item_example}]

with torch.inference_mode():
    pixels = torch.stack([PREPROCESS(to_rgb(Image.open(p))) for p, _, _ in items])
    image = F.normalize(clip.get_image_features(pixel_values=pixels).pooler_output, dim=-1)
{text_lines}    categories = torch.tensor([[CATEGORY_INDEX[c] for _, _, c in items]])
    mask = torch.ones_like(categories, dtype=torch.bool)

    score = torch.sigmoid(model(features, categories, mask)).item()
    # leave-one-out: the item whose removal raises the score the most fits the least
    gains = []
    for i in range(len(items)):
        keep = [j for j in range(len(items)) if j != i]
        reduced = model(features[:, keep], categories[:, keep], mask[:, keep])
        gains.append(torch.sigmoid(reduced).item() - score)

print(f"compatibility {{score:.2f}}, least compatible item: {{items[gains.index(max(gains))][0]}}")
```
{
        ""
        if uses_text
        else '''
Text is not used, so the model can score plain photos that have no product title.
'''
    }
## Training

- **Data:** [Polyvore Outfits]({DATASET}) (Vasileva et al., ECCV 2018), disjoint split:
  16,995 training outfits.
- **Objective:** binary cross-entropy, real outfits against negatives that keep the outfit's
  categories but swap in random items (half of them swap only part of the outfit).
- **Optimisation:** AdamW (lr 3e-4, weight decay 0.01), batch 128, up to 50 epochs, early
  stopping on validation AUC (patience 5).

Training code, evaluation and the full set of results are in the [GitHub repository]({GITHUB}).

## Limitations

- Polyvore Outfits is mostly product photos on a white background from one online community.
  Photos taken at home, or clothes being worn, look different and can lower the scores.
- "Compatible" means "resembles outfits people put together on Polyvore", not a universal
  judgement of style.
- Only the categories listed above are known; anything else should use `unknown`.

## License

The weights are released under **CC BY-NC 4.0** (non-commercial use only), because they are
trained on Polyvore Outfits, whose terms allow only non-commercial use. The code in the GitHub
repository is MIT licensed. FashionCLIP has its own license.
"""


def export(repo: str, runs: Path, out_root: Path) -> None:
    prefix, description = EXPORTS[repo]
    seeds = load_seeds(runs, prefix)
    chosen = max(seeds, key=lambda s: s["val_auc"])
    model, config = load_run(chosen["run_dir"], torch.device("cpu"))

    encoder_repo, encoder_revision = ENCODERS[config["encoder"]]
    hub_config = dict(model._hub_mixin_config)
    # Extra keys under one name: from_pretrained ignores them, a demo or another tool reads them.
    hub_config["fitcheck"] = {
        "categories": list(CATEGORIES),
        "encoder": {"repo": encoder_repo, "revision": encoder_revision},
        "features": ["image", "text"] if config["modality"] == "both" else ["image"],
        "features_l2_normalised": True,
        "trained_on": "Polyvore Outfits (disjoint)",
        "seed": config["seed"],
    }

    folder = out_root / repo
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.md").unlink(missing_ok=True)  # save_pretrained keeps an existing card
    model.save_pretrained(folder, config=hub_config)
    n_params = sum(p.numel() for p in model.parameters())
    card = model_card(
        repo,
        description,
        config["modality"],
        chosen,
        seeds,
        n_params,
        (encoder_repo, encoder_revision),
    )
    (folder / "README.md").write_text(card, encoding="utf-8")
    check_reload(model, folder)

    print(
        f"{repo}: seed {config['seed']} (val AUC {chosen['val_auc']:.4f}, "
        f"test AUC {chosen['test_auc']:.4f}) -> {folder}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/hub"))
    args = parser.parse_args()
    for repo in EXPORTS:
        export(repo, args.runs, args.out)


if __name__ == "__main__":
    main()
