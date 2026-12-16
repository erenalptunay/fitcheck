"""Item feature lookup and batched outfit scoring.

``FeatureStore`` holds the precomputed embeddings of every item on the device and turns lists
of item ids into the padded (features, categories, mask) tensors the models expect.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from fitcheck.data import Item
from fitcheck.model import CATEGORY_INDEX, cosine_score

MODALITIES = ("image", "text", "both")


class FeatureStore:
    def __init__(self, path: Path, items: dict[str, Item], modality: str, device: torch.device):
        data = np.load(path)
        if modality == "both":
            vectors = np.concatenate([data["image"], data["text"]], axis=1)
        else:
            vectors = data[modality]
        self.row = {item_id: r for r, item_id in enumerate(data["item_ids"].tolist())}
        self.vectors = torch.from_numpy(vectors).to(device)  # float16, (num_items, dim)
        self.categories = torch.tensor(
            [CATEGORY_INDEX.get(items[i].category, CATEGORY_INDEX["unknown"]) for i in self.row],
            device=device,
        )
        self.device = device

    @property
    def dim(self) -> int:
        return self.vectors.shape[1]

    def batch(self, outfits: Sequence[Sequence[str]]):
        """Pad a list of outfits (item id lists) to (features, categories, mask)."""
        width = max(len(o) for o in outfits)
        rows = torch.zeros(len(outfits), width, dtype=torch.long)
        mask = torch.zeros(len(outfits), width, dtype=torch.bool)
        for b, outfit in enumerate(outfits):
            rows[b, : len(outfit)] = torch.tensor([self.row[i] for i in outfit])
            mask[b, : len(outfit)] = True
        rows, mask = rows.to(self.device), mask.to(self.device)
        categories = self.categories[rows] * mask  # padding -> category 0
        return self.vectors[rows], categories, mask


@torch.no_grad()
def score_outfits(model, store: FeatureStore, outfits, batch_size: int = 1024) -> np.ndarray:
    """Compatibility logits for many outfits. ``model="cosine"`` uses the training-free score."""
    if model != "cosine":
        model.eval()
    scores = []
    for start in range(0, len(outfits), batch_size):
        features, categories, mask = store.batch(outfits[start : start + batch_size])
        if model == "cosine":
            scores.append(cosine_score(features, mask))
        else:
            scores.append(model(features, categories, mask))
    return torch.cat(scores).float().cpu().numpy()
