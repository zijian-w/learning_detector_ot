from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from _paths import DATA_DIR, OUTPUT_DIR

from born import born_inversion
from metric import compute_err


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="born inversion example")
    parser.add_argument("--sig-idx", type=int, default=0, help="sample idx")
    parser.add_argument("--lam", type=float, default=1e-5, help="regularization")
    parser.add_argument("--diff-file", type=Path, default=OUTPUT_DIR / "ideal_diff.npy")
    parser.add_argument("--u0-file", type=Path, default=DATA_DIR / "u0.npy")
    parser.add_argument("--g-file", type=Path, default=DATA_DIR / "g.npy")
    parser.add_argument("--sig-file", type=Path, default=DATA_DIR / "sig.npy")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "sighat_bi.npy")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    diff = np.load(args.diff_file)
    u0 = np.load(args.u0_file)
    g = np.load(args.g_file)

    sighat = born_inversion(args.sig_idx, diff, u0, g, lam=args.lam)

    np.save(args.out, sighat)

    sig = np.load(args.sig_file)
    metrics = compute_err(sighat, sig[args.sig_idx])
    metrics_str = " | ".join(f"{k}={v:.6f}" for k, v in metrics.items())
    print(f"{metrics_str}")


if __name__ == "__main__":
    main()
