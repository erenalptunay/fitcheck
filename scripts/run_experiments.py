"""Train every configuration reported in the paper, then evaluate them all.

    python scripts/run_experiments.py

Runs that already have best.pt are skipped. If the sweep is interrupted, delete the folder of
the run that was in progress before restarting (best.pt is written from the first epoch on).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SEEDS = (0, 1, 2)
RUNS_DIR = Path("outputs/runs")

# (model, encoder, modality)
GRID = [
    # main comparison: does self-attention beat mean pooling, does fashion pre-training help?
    *[(m, e, "both") for m in ("mlp", "transformer") for e in ("clip", "fashionclip")],
    # modality ablation for the Transformer
    *[("transformer", e, mod) for e in ("clip", "fashionclip") for mod in ("image", "text")],
]


def main() -> None:
    for model, encoder, modality in GRID:
        for seed in SEEDS:
            name = f"{model}_{encoder}_{modality}_s{seed}"
            if (RUNS_DIR / name / "best.pt").exists():
                print(f"skip {name} (already trained)")
                continue
            args = ["--model", model, "--encoder", encoder, "--modality", modality]
            args += ["--seed", str(seed), "--out-dir", str(RUNS_DIR)]
            subprocess.run([sys.executable, "-m", "fitcheck.train", *args], check=True)
    subprocess.run([sys.executable, "-m", "fitcheck.evaluate", "--runs", str(RUNS_DIR)], check=True)


if __name__ == "__main__":
    main()
