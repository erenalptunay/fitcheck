"""Train every configuration reported in the paper, then evaluate them all.

    python scripts/run_experiments.py                          # disjoint: full grid
    python scripts/run_experiments.py --version nondisjoint    # main comparison only

The nondisjoint split is run only for the main comparison, to compare with published numbers
(most papers report it). Each split writes to its own runs and results folders.

Runs that already have best.pt are skipped. If the sweep is interrupted, delete the folder of
the run that was in progress before restarting (best.pt is written from the first epoch on).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SEEDS = (0, 1, 2)

# (model, encoder, modality)
# main comparison: does self-attention beat mean pooling, does fashion pre-training help?
MAIN = [(m, e, "both") for m in ("mlp", "transformer") for e in ("clip", "fashionclip")]
# modality ablation for the Transformer
ABLATION = [("transformer", e, mod) for e in ("clip", "fashionclip") for mod in ("image", "text")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--version", choices=("disjoint", "nondisjoint"), default="disjoint")
    args = parser.parse_args()

    suffix = "" if args.version == "disjoint" else f"_{args.version}"
    runs_dir = Path(f"outputs/runs{suffix}")
    results_dir = Path(f"outputs/results{suffix}")
    grid = MAIN + ABLATION if args.version == "disjoint" else MAIN

    for model, encoder, modality in grid:
        for seed in SEEDS:
            name = f"{model}_{encoder}_{modality}_s{seed}"
            if (runs_dir / name / "best.pt").exists():
                print(f"skip {name} (already trained)")
                continue
            train_args = ["--model", model, "--encoder", encoder, "--modality", modality]
            train_args += ["--seed", str(seed), "--version", args.version]
            train_args += ["--out-dir", str(runs_dir)]
            subprocess.run([sys.executable, "-m", "fitcheck.train", *train_args], check=True)

    eval_args = ["--runs", str(runs_dir), "--version", args.version, "--out-dir", str(results_dir)]
    subprocess.run([sys.executable, "-m", "fitcheck.evaluate", *eval_args], check=True)


if __name__ == "__main__":
    main()
