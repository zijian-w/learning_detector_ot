from __future__ import annotations

from _paths import DATA_DIR, OUTPUT_DIR

import argparse
import numpy as np
from detector import (
    dump_measurements,
    learn_detector,
    dump_recovered_measurements,
    inference_detector,
)
from metric import compute_err


def _parse_args() -> argparse.NameSpace:
    parser = argparse.ArgumentParser(description="measurements example")
    parser.add_argument("--noise-level", type=float, default=0.01)
    parser.add_argument("--lam", type=float, default=1e-12)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_measurements(OUTPUT_DIR, DATA_DIR / "u1.npy", noise_level=args.noise_level)
    x = np.load(OUTPUT_DIR / "detector.npy")
    y = np.load(OUTPUT_DIR / "ideal.npy")
    learned_detector = learn_detector(x[:20], y[:20], args.lam)
    dump_recovered_measurements(
        learned_detector,
        OUTPUT_DIR / "detector.npy",
        OUTPUT_DIR / "ideal0.npy",
        OUTPUT_DIR,
    )
    yhat = inference_detector(x, learned_detector)
    err = np.linalg.norm((yhat - y).reshape(-1, 29**4), axis=1, ord=2) / np.linalg.norm(
        (y).reshape(-1, 29**4), axis=1, ord=2
    )
    print(f"recovery rel-l2 = {err.mean()}")


if __name__ == "__main__":
    main()
