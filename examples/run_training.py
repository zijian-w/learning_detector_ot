from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from _paths import DATA_DIR, OUTPUT_DIR

from training import train_cnn


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="cnn training")
    parser.add_argument("--xfile", type=Path, default=OUTPUT_DIR / "ideal_diff.npy")
    parser.add_argument("--yfile", type=Path, default=DATA_DIR / "sig.npy")
    parser.add_argument("--save-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    res = train_cnn(
        x=np.load(args.xfile),
        y=np.load(args.yfile),
        save_dir=args.save_dir,
        lr=args.lr,
        device=args.device,
        max_epochs=args.max_epochs,
    )


if __name__ == "__main__":
    main()
