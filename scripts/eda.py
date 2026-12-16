"""Dataset statistics for the report: split sizes, outfit sizes, categories, text sources, overlap.

    python scripts/eda.py                       # disjoint
    python scripts/eda.py --version nondisjoint

Prints the tables and writes them to outputs/results/dataset_stats_<version>.md.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

from fitcheck.data import (
    SPLITS,
    build_ref_index,
    load_compatibility,
    load_fitb,
    load_items,
    load_outfits,
)

ROOT = Path("data/polyvore_outfits")


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def share(count: int, total: int) -> str:
    return f"{count:,} ({count / total:.2%})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--version", choices=("disjoint", "nondisjoint"), default="disjoint")
    version = parser.parse_args().version

    items = load_items(ROOT)
    out = [f"# Polyvore Outfits ({version}) statistics", ""]

    # 1) Split sizes and evaluation tasks
    outfits, split_items, rows = {}, {}, []
    for split in SPLITS:
        outfits[split] = load_outfits(ROOT, version, split)
        split_items[split] = {i for o in outfits[split] for i in o.item_ids}
        ref_index = build_ref_index(outfits[split])
        compat = load_compatibility(ROOT, version, split, ref_index)
        fitb = load_fitb(ROOT, version, split, ref_index)
        positives = sum(e.label for e in compat)
        rows.append(
            [split, f"{len(outfits[split]):,}", f"{len(split_items[split]):,}",
             f"{positives:,} / {len(compat) - positives:,}", f"{len(fitb):,}"]
        )  # fmt: skip
    out += ["## Splits", ""]
    out += table(["split", "outfits", "unique items", "AUC pos / neg", "FITB questions"], rows)

    # 2) Outfit sizes
    sizes = {s: Counter(len(o.item_ids) for o in outfits[s]) for s in SPLITS}
    all_sizes = [n for s in SPLITS for n, c in sizes[s].items() for _ in range(c)]
    out += ["", "## Outfit size (items per outfit)", ""]
    out += [
        f"min {min(all_sizes)}, max {max(all_sizes)}, mean {sum(all_sizes) / len(all_sizes):.2f}",
        "",
    ]
    out += table(
        ["items", *SPLITS],
        [[n, *(sizes[s].get(n, 0) for s in SPLITS)] for n in sorted(set(all_sizes))],
    )

    # 3) Categories, over every item used in any split
    used = set().union(*split_items.values())
    categories = Counter(items[i].category for i in used)
    out += ["", f"## Categories ({len(used):,} unique items)", ""]
    out += table(
        ["category", "items"], [[c, share(n, len(used))] for c, n in categories.most_common()]
    )

    # 4) Missing text: which field the item text came from
    sources = Counter(items[i].text_source for i in used)
    out += ["", "## Item text source (missing-text fallback order)", ""]
    out += table(["source", "items"], [[s, share(n, len(used))] for s, n in sources.most_common()])

    # 5) Leakage check: items shared between splits
    out += ["", "## Items shared between splits", ""]
    overlap_rows = []
    for a, b in combinations(SPLITS, 2):
        shared = len(split_items[a] & split_items[b])
        overlap_rows.append([f"{a} & {b}", share(shared, len(split_items[b])) + f" of {b}"])
    out += table(["splits", "shared items"], overlap_rows)

    text = "\n".join(out) + "\n"
    print(text)
    path = Path("outputs/results") / f"dataset_stats_{version}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
