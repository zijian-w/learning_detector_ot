from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from _paths import DATA_DIR, OUTPUT_DIR
from metric import compute_err, timeit


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="cnn inference example")
    parser.add_argument("--sig-idx", type=int, default=0)
    parser.add_argument(
        "--input-file",
        type=Path,
        default=OUTPUT_DIR / "ideal_diff.npy",
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        default=OUTPUT_DIR / "model_best.ckpt",
    )
    parser.add_argument(
        "--sig-file",
        type=Path,
        default=DATA_DIR / "sig.npy",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR / "sighat_nn.npy",
    )
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


@timeit
def main() -> None:
    args = _parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    x = np.load(args.input_file)[args.sig_idx].astype(np.float32, copy=False)
    sig = np.load(args.sig_file)[args.sig_idx].astype(np.float32, copy=False)

    device = torch.device(args.device)
    try:
        model = torch.load(args.model_file, map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(args.model_file, map_location=device)
    model.to(device)
    model.eval()

    with torch.no_grad():
        x_t = torch.as_tensor(x, dtype=torch.float32).unsqueeze(0).to(device)
        sighat = model(x_t).detach().cpu().numpy()[0]

    np.save(args.out, sighat)

    metrics = compute_err(sighat, sig)
    metrics_str = " | ".join(f"{k}={v:.6f}" for k, v in metrics.items())
    print(f"{metrics_str}")


if __name__ == "__main__":
    main()
