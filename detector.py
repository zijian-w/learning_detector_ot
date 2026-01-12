import numpy as np
from pathlib import Path

from metric import timeit

SCALE_FACTOR = 1e6


@timeit
def construct_detector_matrix(
    detector_depth: float = 2.0, aperture: float = 0.02
) -> np.ndarray:
    mat = np.zeros((29, 29, 29, 29))
    h = 0.2**2
    divisor = 12.855241071334799
    for xidx in range(29):
        for yidx in range(29):
            for xpidx in range(29):
                for ypidx in range(29):
                    x = 0.2 * xidx
                    y = 0.2 * yidx
                    xp = 0.2 * xpidx
                    yp = 0.2 * ypidx
                    dx, dy, dz = x - xp, y - yp, detector_depth
                    rnorm = (dx**2 + dy**2 + dz**2) ** 0.5
                    kernel = np.exp(-((dz / rnorm - 1) ** 2) / (2 * aperture**2)) / (
                        np.sqrt(2 * np.pi) * aperture
                    )
                    mat[xidx][yidx][xpidx][ypidx] = kernel * h
    return mat.reshape(29 * 29, 29 * 29) / divisor


@timeit
def dump_measurements(
    save_dir: str | Path,
    u1_file: str | Path,
    detector_matrix: np.ndarray | None = None,
    noise_level: float = 0.01,
) -> None:
    save_dir_path = Path(save_dir)
    u1_file_path = Path(u1_file)
    if detector_matrix is None:
        detector_matrix = construct_detector_matrix()
    ideal = -np.load(u1_file_path)
    ideal0 = ideal[0]
    ideal = ideal[1:]
    ideal_diff = ideal0 - ideal
    np.save(save_dir_path / "ideal.npy", ideal)
    np.save(save_dir_path / "ideal0.npy", ideal0)
    np.save(save_dir_path / "ideal_diff.npy", ideal_diff)
    ideal *= SCALE_FACTOR
    detector = (ideal.reshape(-1, 29 * 29) @ detector_matrix).reshape(
        -1, 29, 29, 29, 29
    )
    white_noise = np.random.normal(size=ideal.shape)
    noise = np.sqrt(ideal0).reshape(1, 29, 29, 29, 29) * white_noise * noise_level
    detector = (detector + noise).clip(0, np.inf)
    np.save(save_dir_path / "detector.npy", detector)
    return


@timeit
def learn_detector(x: np.ndarray, y: np.ndarray, lam: float = 1e-10) -> np.ndarray:
    learned_detector = np.linalg.lstsq(
        x.reshape(-1, 29 * 29), y.reshape(-1, 29 * 29), rcond=lam
    )[0]
    return learned_detector


@timeit
def inference_detector(x: np.ndarray, learned_detector: np.ndarray) -> np.ndarray:
    return (x.reshape(-1, 29 * 29) @ learned_detector).reshape(-1, 29, 29, 29, 29)


@timeit
def dump_recovered_measurements(
    learned_detector: np.array,
    detector_file: str | Path,
    ideal0_file: str | Path,
    save_dir: str | Path,
) -> np.ndarray:
    save_dir = Path(save_dir)
    ideal0 = np.load(ideal0_file)
    detector = np.load(detector_file)
    ideal_recovery = inference_detector(detector, learned_detector)
    diff_recovery = ideal0 - ideal_recovery / SCALE_FACTOR
    np.save(save_dir / "rec_diff.npy", diff_recovery)
    return
