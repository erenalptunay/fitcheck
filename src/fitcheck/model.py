"""Outfit compatibility models on top of frozen item embeddings.

Every model maps a padded batch of outfits to one compatibility logit per outfit
(sigmoid(logit) is the 0-1 score):

    features   (B, N, F)  item vectors (CLIP image and/or text, already L2-normalised)
    categories (B, N)     category ids, 0 = padding
    mask       (B, N)     True for real items, False for padding

Three models, from weakest to strongest assumption about what compatibility needs:

    cosine_score      no training: mean pairwise cosine similarity of the items
    MeanPoolMLP       learned, but items never interact: average the items, then an MLP
    OutfitTransformer learned, items attend to each other (self-attention)

No positional encoding is used anywhere: an outfit is an unordered set of items.
"""

from __future__ import annotations

import torch
from huggingface_hub import PyTorchModelHubMixin
from torch import nn

# Coarse categories in Polyvore Outfits; index 0 is reserved for padding.
CATEGORIES = (
    "<pad>",
    "unknown",
    "accessories",
    "all-body",
    "bags",
    "bottoms",
    "hats",
    "jewellery",
    "outerwear",
    "scarves",
    "shoes",
    "sunglasses",
    "tops",
)
CATEGORY_INDEX = {name: i for i, name in enumerate(CATEGORIES)}


def cosine_score(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean cosine similarity over all pairs of real items in each outfit (training-free)."""
    x = nn.functional.normalize(features.float(), dim=-1) * mask.unsqueeze(-1)
    sims = x @ x.transpose(1, 2)  # (B, N, N); padded rows/cols are zero
    n = mask.sum(dim=1).float()
    pair_sum = sims.sum(dim=(1, 2)) - n  # drop the diagonal (each item with itself = 1)
    return pair_sum / (n * (n - 1)).clamp(min=1)


class ItemEncoder(nn.Module):
    """Project an item vector to the model width and add a learned category embedding.

    The CLIP vectors are unit length, so each coordinate is tiny (~0.04). They are standardised
    first; otherwise the default-initialised category embedding (~1.0 per coordinate) drowns
    the item content and the model only sees categories, which positives and negatives share.
    ``input_norm=False`` skips the standardisation; it exists only for the ablation study.
    """

    def __init__(self, in_dim: int, d_model: int, dropout: float, input_norm: bool = True):
        super().__init__()
        self.input_norm = nn.LayerNorm(in_dim) if input_norm else nn.Identity()
        self.project = nn.Linear(in_dim, d_model)
        self.category = nn.Embedding(len(CATEGORIES), d_model, padding_idx=0)
        nn.init.normal_(self.category.weight, std=0.02)
        with torch.no_grad():
            self.category.weight[0].zero_()  # padding
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, categories: torch.Tensor) -> torch.Tensor:
        x = self.project(self.input_norm(features.float())) + self.category(categories)
        return self.dropout(self.norm(x))


class MeanPoolMLP(nn.Module):
    """Baseline: average the encoded items, then classify. Items never see each other."""

    def __init__(
        self, in_dim: int, d_model: int = 256, dropout: float = 0.1, input_norm: bool = True
    ):
        super().__init__()
        self.items = ItemEncoder(in_dim, d_model, dropout, input_norm)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1)
        )

    def forward(self, features, categories, mask) -> torch.Tensor:
        x = self.items(features, categories) * mask.unsqueeze(-1)
        pooled = x.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        return self.head(pooled).squeeze(-1)


class EncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer that also returns its attention weights.

    Written out (instead of nn.TransformerEncoderLayer) only to expose the attention map,
    which the attention-based odd-item detector reads.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        h, weights = self.attn(h, h, h, key_padding_mask=padding_mask, need_weights=True)
        x = x + self.dropout(h)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, weights  # weights: (B, N, N), averaged over heads


class OutfitTransformer(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="fitcheck",
    repo_url="https://github.com/erenalptunay/fitcheck",
):
    """Self-attention over the items plus a learned outfit token whose output is the score.

    The outfit token plays the role of BERT's [CLS]: it attends to every item and summarises
    the whole outfit, so the score depends on how the items relate to each other.

    PyTorchModelHubMixin adds save_pretrained / from_pretrained / push_to_hub: the weights are
    stored as safetensors and the constructor arguments as config.json.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        d_ff: int = 512,
        dropout: float = 0.1,
        input_norm: bool = True,
    ):
        super().__init__()
        self.items = ItemEncoder(in_dim, d_model, dropout, input_norm)
        self.outfit_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, features, categories, mask, return_attention: bool = False):
        x = self.items(features, categories)
        x = torch.cat([self.outfit_token.expand(len(x), -1, -1), x], dim=1)
        # nn.MultiheadAttention wants True where a position must be ignored.
        token_mask = torch.ones_like(mask[:, :1])
        padding_mask = ~torch.cat([token_mask, mask], dim=1)

        for layer in self.layers:
            x, weights = layer(x, padding_mask)
        logits = self.head(self.norm(x[:, 0])).squeeze(-1)

        if return_attention:
            # How much the outfit token attends to each item in the last layer: (B, N).
            return logits, weights[:, 0, 1:]
        return logits


def build_model(name: str, in_dim: int, **kwargs) -> nn.Module:
    """Create a trainable model by name ("mlp" or "transformer")."""
    models = {"mlp": MeanPoolMLP, "transformer": OutfitTransformer}
    return models[name](in_dim, **kwargs)
