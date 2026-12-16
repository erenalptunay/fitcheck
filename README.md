# fitcheck

**Score an outfit, spot the item that doesn't fit, and suggest a replacement.**

fitcheck is an explainable outfit compatibility model. Given a set of fashion items (a top, trousers, shoes, a bag...), it

1. **scores** how well the items go together (0 to 1),
2. **finds the odd item**, the one whose removal improves the outfit the most (leave-one-out), and
3. **suggests replacements** for it by ranking every catalogue item of the same category.

Most outfit compatibility models output a single score. Fewer point to the item that breaks the outfit, and rarely in the same pipeline that also suggests its replacement. fitcheck does all three, without training a separate detector. All three steps are evaluated on the [Polyvore Outfits](https://huggingface.co/datasets/mvasil/polyvore-outfits) benchmark, with the item-detection and replacement steps measured on outfits where one item was deliberately swapped out.

![fitcheck pipeline](docs/pipeline.png)

Items are encoded once by a **frozen** CLIP or FashionCLIP model (image and text, ViT-B/32). Only a small Transformer on top is trained (1.3M parameters), so the full set of experiments runs in about an hour on a single 8 GB GPU.

## Results

All numbers are on the **test** split of Polyvore Outfits **disjoint** (no test item appears in training), averaged over 3 seeds (mean ± std). Configurations were chosen on validation AUC, never on test.

### 1. Compatibility

| Model | Item encoder | AUC | FITB accuracy |
|---|---|---|---|
| Cosine similarity, no training | FashionCLIP (image) | 0.753 | 52.4% |
| Mean-pooling MLP | FashionCLIP | 0.906 ± 0.000 | **64.3 ± 0.2%** |
| Transformer | CLIP | 0.901 ± 0.004 | 59.5 ± 0.4% |
| **Transformer** | **FashionCLIP** | **0.920 ± 0.002** | 62.1 ± 0.5% |

*AUC:* telling real outfits from random ones (0.5 = chance). *FITB:* picking the missing item out of four candidates (25% = chance). The trained models use image and text features together; with image only the main model reaches 0.911 AUC, with text only 0.818.

<img src="docs/roc.png" alt="Test ROC curves: cosine baseline, mean-pooling MLP and Transformer on FashionCLIP features" width="420">

### 2. Which item doesn't fit?

One item of each test outfit (3+ items, 14,391 outfits) is swapped for a random item of the same category. Can the model find it?

| Method | Detection accuracy |
|---|---|
| Random guess | 21.6% |
| Leave-one-out, cosine similarity (no training) | 43.5% |
| Leave-one-out, mean-pooling MLP | 60.8 ± 0.4% |
| **Leave-one-out, Transformer** | **64.3 ± 0.3%** |
| Transformer attention, most-attended item | 41.8 ± 1.6% |
| Transformer attention, least-attended item | 11.8 ± 0.7% |

All rows use FashionCLIP. Leave-one-out finds the swapped item three times more often than chance, and the Transformer's advantage over mean pooling is clearest here, on single-item changes. Reading the attention weights of the very same model is far less reliable, so attention is not used as the explanation.

### 3. What should replace it?

The original item is ranked among **all** test items of its category (9,293 candidates on average, from 1,398 scarves to 13,225 shoes), on 1,000 corrupted outfits.

| Method | Mean rank of the original item | Recall@10 |
|---|---|---|
| Random ranking | 50% | 0.15% |
| Cosine similarity (no training) | 26.5% | **3.6%** |
| Mean-pooling MLP | **15.2%** | 3.3% |
| Transformer | 15.6% | 2.8% |

The trained models place the original item in the top ~15% on average, against 50% for a random ranking. Recall@10 is strict, since only the exact original item counts and many other items may fit just as well. Getting the exact item into the top 10 is still hard: the models were trained to judge compatibility, not to rank thousands of candidates (see [Limitations](#limitations)).

### Example

Three corrupted test outfits, taken in a fixed random order (two successes and one failure), are drawn by `scripts/make_figures.py`. The figure shows Polyvore product images and is therefore not reproduced here (see [Data and licences](#data-and-licences)).

### Comparison with published results

Published numbers, for reference only: preprocessing and protocols differ between papers. Bold marks the best value per split.

| Split | Method | AUC | FITB |
|---|---|---|---|
| Disjoint | OutfitTransformer (Sarkar et al., WACV 2023) | 0.88 | 59.5% |
| Disjoint | fitcheck | 0.920 ± 0.002 | 62.1 ± 0.5% |
| Disjoint | TGNN (Becattini et al., IEEE TETC 2024) | **0.94** | 65.7% |
| Disjoint | DFCNet (Lu et al., IEEE Access 2026) | **0.940** | **68.6%** |
| Non-disjoint | OutfitTransformer (Sarkar et al., WACV 2023) | 0.93 | 67.1% |
| Non-disjoint | HMGL-OCM (Xu et al., IEEE TETCI 2024) | 0.937 | 64.1% |
| Non-disjoint | fitcheck | 0.948 ± 0.001 | 66.7 ± 0.3% |
| Non-disjoint | DFCNet (Lu et al., IEEE Access 2026) | **0.964** | **72.1%** |

Both fitcheck rows are the same configuration, trained separately on each split: Transformer on FashionCLIP image and text features, mean ± std over 3 seeds.

## How it works

- **Item features.** Every item's image and text are encoded once by a frozen CLIP or FashionCLIP (both ViT-B/32, pinned model revisions), L2-normalised and saved. Missing titles (71.6% of items) fall back to the product's URL name. Transparent product cut-outs are put on a white background.
- **Model.** Each item vector is standardised (LayerNorm), projected, and given a learned category embedding. A 2-layer Transformer with a learned outfit token (no positional encoding, since an outfit is an unordered set) outputs one compatibility logit.
- **Training.** Positives are real outfits. Negatives swap items for random *same-category* training items, as the official test negatives do, so category composition alone gives nothing away. Half of the negatives swap only some items, which teaches the model to notice a single bad item. They are re-drawn every epoch. BCE loss, AdamW, early stopping on validation AUC.
- **Explanation.** Leave-one-out: score the outfit without each item; the largest gain marks the odd item. Replacement: score the outfit with every same-category candidate in that slot.

![Training loss and validation AUC per epoch for the main model, three seeds](docs/training_curves.png)

Training is stable across seeds. Validation AUC levels off after roughly 15 to 25 epochs, and early stopping keeps the best epoch (dots).

## Reproduce

### 1. Install

Tested with Python 3.10.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate

# PyTorch for your hardware (NVIDIA GPU with CUDA 12.6 shown; drop --index-url for CPU / Apple Silicon)
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
pip install -e .
```

### 2. Get the data

Polyvore Outfits is gated, for academic and non-profit research only. Request access on its [Hugging Face page](https://huggingface.co/datasets/mvasil/polyvore-outfits) with an institutional email, then download it into `data/polyvore_outfits/`:

```bash
hf download mvasil/polyvore-outfits --repo-type dataset --local-dir data/polyvore_outfits
```

### 3. Run

```bash
python -m fitcheck.embed --model clip          # item embeddings, ~6 min per encoder
python -m fitcheck.embed --model fashionclip
python scripts/run_experiments.py              # 24 training runs (8 configs x seeds 0, 1, 2) + test evaluation
python -m fitcheck.explain                     # odd-item detection and replacement
python scripts/make_figures.py                 # report figures
python scripts/eda.py                          # dataset statistics
```

For the non-disjoint comparison, add `--version nondisjoint` to the two `embed` commands and to `run_experiments.py`.

| Output | Where |
|---|---|
| Compatibility table (AUC, FITB, validation AUC incl. train-item-free subset) | `outputs/results/summary.md` |
| Detection and replacement table, candidate pool sizes | `outputs/results/explain_summary.md` |
| Dataset statistics | `outputs/results/dataset_stats_disjoint.md` |
| Figures (PDF and PNG) | `outputs/figures/` |
| Checkpoints, configs and training curves per run | `outputs/runs/<model>_<encoder>_<modality>_s<seed>/` |

## Repository layout

```
src/fitcheck/
  data.py        load outfits, item text and the AUC / FITB tasks
  embed.py       frozen CLIP / FashionCLIP image and text embeddings
  features.py    embedding lookup and batched outfit scoring
  model.py       cosine baseline, mean-pooling MLP, Transformer
  train.py       training with same-category negatives and early stopping
  evaluate.py    test AUC and FITB, seed-averaged summary
  explain.py     corrupted outfits, leave-one-out vs attention, replacement ranking
scripts/
  run_experiments.py   full experiment sweep
  make_figures.py      pipeline, training curves, ROC, examples
  eda.py               dataset statistics
```

## Limitations

- **No hyperparameter search.** All models use reasonable defaults, so the numbers above are a starting point, not a ceiling.
- **Replacement is not trained for ranking.** A ranking loss over candidates is the natural next step and may improve Recall@k.
- **Split overlap.** The "disjoint" split still shares 25.8% of validation items with training (0.12% of test items). Model selection gives the same winner on a validation subset with no training items (`val_auc_clean`).
- **Catalogue images only.** Polyvore items are product shots on clean backgrounds. Performance on everyday photos is untested.
- **Ambiguous ground truth.** A randomly swapped same-category item sometimes fits the outfit just as well, so 100% detection is not attainable.

## Data and licences

- **Code:** MIT, see [LICENSE](LICENSE).
- **Polyvore Outfits** ([Vasileva et al., ECCV 2018](https://arxiv.org/abs/1803.09196)) is for academic and non-profit research only. It is not redistributed here, and no dataset images appear in this repository.
- **Models trained on Polyvore** inherit that restriction: non-commercial use only.
- **Item encoders:** [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) and [FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip) (MIT).
