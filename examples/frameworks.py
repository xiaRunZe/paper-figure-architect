"""Rebuild the main examples or render them outside the repository."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from framework_dpo import dpo
from framework_lora import lora
from framework_transformer import transformer

FIGURES = {"lora": lora, "transformer": transformer, "dpo": dpo}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["all", *FIGURES], default="all")
    parser.add_argument(
        "--out-dir", type=Path, help="Write PDF and PNG here without updating the README assets."
    )
    args = parser.parse_args()
    for key, draw in FIGURES.items():
        if args.method in ("all", key):
            draw(args.out_dir)


if __name__ == "__main__":
    main()
