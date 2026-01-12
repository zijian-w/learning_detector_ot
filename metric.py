from __future__ import annotations

import functools
import time
from typing import Callable, ParamSpec, TypeVar

import numpy as np
from skimage.metrics import structural_similarity

P = ParamSpec("P")
R = TypeVar("R")


def compute_err(yhat: np.ndarray, y: np.ndarray) -> dict[str, float]:
    diff = yhat - y
    rel_l2 = float(
        (
            np.linalg.norm(diff.reshape(-1, 29 * 29 * 19), axis=1, ord=2)
            / np.linalg.norm(y.reshape(-1, 29 * 29 * 19), axis=1, ord=2)
        ).mean()
    )
    rel_l1 = float(
        (
            np.linalg.norm(diff.reshape(-1, 29 * 29 * 19), axis=1, ord=1)
            / np.linalg.norm(y.reshape(-1, 29 * 29 * 19), axis=1, ord=1)
        ).mean()
    )
    ssim_list: list[float] = []
    for i, j in zip(yhat, y):
        ssim_list.append(float(structural_similarity(i, j, data_range=0.1)))
    ssim = float(np.array(ssim_list).mean())
    return {
        "l2-err": rel_l2,
        "l1-err": rel_l1,
        "ssim": ssim,
    }


def timeit(func: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            print(f"{func.__name__} took {dt:.6f} seconds")

    return wrapper
