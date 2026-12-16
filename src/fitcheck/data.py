"""Loading Polyvore Outfits: outfits, item text and the AUC / FITB evaluation tasks.

The compatibility and fill-in-the-blank files refer to items as "<set_id>_<index>" (the item's
1-based position inside an outfit). They are resolved to plain item ids here, so the rest of
the package only ever sees item ids.

Expected layout under ``root`` (the Polyvore Outfits release):

    polyvore_item_metadata.json
    categories.csv
    <version>/{train,valid,test}.json
    <version>/compatibility_{train,valid,test}.txt
    <version>/fill_in_blank_{train,valid,test}.json
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

VERSIONS = ("disjoint", "nondisjoint")
SPLITS = ("train", "valid", "test")

# Item text is the first non-empty field in this order. Titles and url names are short product
# names; descriptions are long marketing copy, so they come last.
TEXT_FIELDS = ("title", "url_name", "description")


@dataclass(frozen=True)
class Outfit:
    set_id: str
    item_ids: tuple[str, ...]  # in outfit order


@dataclass(frozen=True)
class Item:
    item_id: str
    category: str  # coarse semantic category, e.g. "tops", "shoes"
    category_name: str  # fine-grained category, e.g. "dress", "gown"
    text: str
    text_source: str  # which TEXT_FIELDS entry the text came from, or "category"


@dataclass(frozen=True)
class CompatibilityExample:
    item_ids: tuple[str, ...]
    label: int  # 1 = real outfit, 0 = random items


@dataclass(frozen=True)
class FITBQuestion:
    context: tuple[str, ...]  # the outfit with one item removed
    candidates: tuple[str, ...]  # four options
    answer: int  # index into candidates


def load_outfits(root: Path, version: str, split: str) -> list[Outfit]:
    """Read the outfits of one split."""
    with open(root / version / f"{split}.json", encoding="utf-8") as f:
        records = json.load(f)
    return [
        Outfit(
            set_id=r["set_id"],
            item_ids=tuple(i["item_id"] for i in sorted(r["items"], key=lambda i: i["index"])),
        )
        for r in records
    ]


def build_ref_index(outfits: list[Outfit]) -> dict[str, str]:
    """Map "<set_id>_<index>" references to item ids. Indices are 1-based."""
    return {
        f"{o.set_id}_{pos}": item_id
        for o in outfits
        for pos, item_id in enumerate(o.item_ids, start=1)
    }


def load_category_names(root: Path) -> dict[str, str]:
    """Map category ids to fine-grained category names (categories.csv has no header)."""
    with open(root / "categories.csv", encoding="utf-8", newline="") as f:
        return {row[0]: row[1] for row in csv.reader(f) if row}


def item_text(meta: dict, category_name: str) -> tuple[str, str]:
    """Return (text, source): the first non-empty text field, else the category name."""
    for field in TEXT_FIELDS:
        value = " ".join(str(meta.get(field) or "").split())  # also collapses whitespace
        if value:
            return value, field
    return category_name, "category"


def load_items(root: Path) -> dict[str, Item]:
    """Read metadata for every item in the release, with missing text filled in."""
    category_names = load_category_names(root)
    with open(root / "polyvore_item_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    items = {}
    for item_id, meta in metadata.items():
        category = meta.get("semantic_category") or "unknown"
        category_name = category_names.get(str(meta.get("category_id")), category)
        text, source = item_text(meta, category_name)
        items[item_id] = Item(item_id, category, category_name, text, source)
    return items


def load_compatibility(
    root: Path, version: str, split: str, ref_index: dict[str, str]
) -> list[CompatibilityExample]:
    """Read the outfit compatibility (AUC) task: one labelled outfit per line."""
    examples = []
    with open(root / version / f"compatibility_{split}.txt", encoding="utf-8") as f:
        for line in f:
            label, *refs = line.split()
            if refs:
                examples.append(CompatibilityExample(tuple(ref_index[r] for r in refs), int(label)))
    return examples


def _set_id(ref: str) -> str:
    return ref.rsplit("_", 1)[0]


def load_fitb(
    root: Path, version: str, split: str, ref_index: dict[str, str]
) -> list[FITBQuestion]:
    """Read the fill-in-the-blank task.

    The correct candidate is not always listed first: it is the one that comes from the same
    outfit (set_id) as the question. ``blank_position`` is ignored because the models treat an
    outfit as an unordered set.
    """
    with open(root / version / f"fill_in_blank_{split}.json", encoding="utf-8") as f:
        records = json.load(f)

    questions = []
    for r in records:
        question_set = _set_id(r["question"][0])
        matches = [i for i, ref in enumerate(r["answers"]) if _set_id(ref) == question_set]
        if len(matches) != 1:
            raise ValueError(f"expected one correct FITB answer, got {len(matches)}: {r}")
        questions.append(
            FITBQuestion(
                context=tuple(ref_index[ref] for ref in r["question"]),
                candidates=tuple(ref_index[ref] for ref in r["answers"]),
                answer=matches[0],
            )
        )
    return questions
