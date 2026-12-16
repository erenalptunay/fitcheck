"""Extract frozen CLIP image and text embeddings for every item of a Polyvore version.

Run once per encoder; everything downstream trains on the saved vectors, never on pixels:

    python -m fitcheck.embed --model clip
    python -m fitcheck.embed --model fashionclip

Both encoders share the ViT-B/32 architecture and preprocessing, so comparing them isolates the
effect of fashion-specific pre-training. Output: ``embeddings/<model>_<version>.npz`` with
``item_ids``, ``image`` and ``text`` (L2-normalised, float16) and ``image_ok`` (False where an
image could not be decoded; its image vector is then all zeros).
"""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision.transforms import v2
from tqdm import tqdm
from transformers import CLIPModel, CLIPTokenizerFast

from fitcheck.data import load_items

# name -> (Hugging Face repo, pinned revision) so results can be reproduced exactly.
ENCODERS = {
    "clip": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
    "fashionclip": ("patrickjohncyh/fashion-clip", "7e3ba62ce16b379a1ab479346b66f192e76f51b7"),
}

# CLIP's preprocessing: shortest side to 224 (bicubic), centre crop, normalise.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PREPROCESS = v2.Compose(
    [
        v2.PILToTensor(),
        v2.Resize(224, interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(224),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(CLIP_MEAN, CLIP_STD),
    ]
)

# Parquet split names differ from the json ones ("validation" vs "valid").
PARQUET_SPLITS = ("train", "validation", "test")


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert to RGB, putting transparent product cut-outs on a white background."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def preprocess(raw: bytes) -> tuple[torch.Tensor, bool]:
    """Decode and preprocess one image; (zeros, False) if it cannot be decoded."""
    try:
        return PREPROCESS(to_rgb(Image.open(io.BytesIO(raw)))), True
    except Exception:  # corrupt or unreadable file: recorded in image_ok
        return torch.zeros(3, 224, 224), False


def read_images(image_dir: Path) -> tuple[list[str], list[bytes]]:
    """Read item ids and raw image bytes from all parquet splits of one version."""
    # The "disjoint" release still shares a few thousand items between splits (mostly
    # train/valid). The same item id is the same image, so each item is embedded once.
    ids, images, seen = [], [], set()
    for split in PARQUET_SPLITS:
        table = pq.read_table(image_dir / f"{split}.parquet")
        for item_id, image in zip(
            table.column("item_id").to_pylist(), table.column("image").to_pylist(), strict=True
        ):
            if item_id not in seen:
                seen.add(item_id)
                ids.append(item_id)
                images.append(image["bytes"])
    return ids, images


def _features(output) -> torch.Tensor:
    # transformers may return a plain tensor or a model output, depending on the version.
    return output if isinstance(output, torch.Tensor) else output.pooler_output


@torch.inference_mode()
def embed_images(model, images, device, batch_size, workers) -> tuple[np.ndarray, np.ndarray]:
    # Threads, not DataLoader worker processes: on Windows each worker process would get its
    # own copy of the image list. Decoding and resizing release the GIL, so threads scale.
    vectors, ok = [], []
    with ThreadPoolExecutor(workers) as pool:
        for start in tqdm(range(0, len(images), batch_size), desc="images"):
            results = list(pool.map(preprocess, images[start : start + batch_size]))
            batch = torch.stack([pixels for pixels, _ in results]).to(device)
            decoded = torch.tensor([is_ok for _, is_ok in results])
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                features = _features(model.get_image_features(pixel_values=batch))
            features = torch.nn.functional.normalize(features.float(), dim=-1).cpu()
            features[~decoded] = 0
            vectors.append(features.half())
            ok.append(decoded)
    return torch.cat(vectors).numpy(), torch.cat(ok).numpy()


@torch.inference_mode()
def embed_texts(model, tokenizer, texts, device, batch_size) -> np.ndarray:
    vectors = []
    for start in tqdm(range(0, len(texts), batch_size), desc="texts"):
        tokens = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,  # CLIP reads at most 77 tokens
            max_length=77,
            return_tensors="pt",
        ).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            features = _features(model.get_text_features(**tokens))
        vectors.append(torch.nn.functional.normalize(features.float(), dim=-1).half().cpu())
    return torch.cat(vectors).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=ENCODERS, default="clip")
    parser.add_argument("--version", choices=("disjoint", "nondisjoint"), default="disjoint")
    parser.add_argument("--root", type=Path, default=Path("data/polyvore_outfits"))
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--cache-dir", type=Path, default=Path("checkpoints/pretrained"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only embed the first N items")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo, revision = ENCODERS[args.model]
    model = CLIPModel.from_pretrained(repo, revision=revision, cache_dir=args.cache_dir)
    model = model.to(device).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(repo, revision=revision, cache_dir=args.cache_dir)

    item_ids, images = read_images(args.root / "data" / args.version)
    if args.limit:
        item_ids, images = item_ids[: args.limit], images[: args.limit]
    items = load_items(args.root)
    texts = [items[i].text for i in item_ids]

    image_vectors, image_ok = embed_images(model, images, device, args.batch_size, args.workers)
    text_vectors = embed_texts(model, tokenizer, texts, device, args.batch_size)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_first{args.limit}" if args.limit else ""
    out = args.out_dir / f"{args.model}_{args.version}{suffix}.npz"
    np.savez(
        out, item_ids=np.array(item_ids), image=image_vectors, text=text_vectors, image_ok=image_ok
    )
    print(f"saved {len(item_ids)} items to {out} ({(~image_ok).sum()} images failed to decode)")


if __name__ == "__main__":
    main()
