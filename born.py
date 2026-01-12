import numpy as np
from scipy.sparse.linalg import cg
from metric import timeit


@timeit
def born_inversion(
    sig_idx: int,
    diff: np.ndarray,
    u0: np.ndarray,
    g: np.ndarray,
    lam: float = 1e-5,
) -> np.ndarray:
    diff = np.transpose(diff, axes=[0, 1, 2, 4, 3])
    diff = diff[sig_idx]
    u0 = np.transpose(u0, axes=[0, 1, 3, 2, 4])
    x_len, y_len, z_len = u0.shape[2:]
    n_sources = n_detectors = x_len * y_len
    n_vol = x_len * y_len * z_len
    h = 0.2
    A = u0.reshape(n_sources, -1)
    B = g.reshape(-1, n_detectors) * (h**3)
    KsK = (A.T @ A) * (B @ B.T)
    b = diff.reshape(n_sources, n_detectors)
    c = np.diag((A.T @ b) @ B.T)
    lsys = KsK
    rhs = c
    res = cg(A=lsys + np.eye(n_vol) * (lam**2), b=rhs, x0=np.zeros(n_vol), rtol=1e-12)
    sighat = -res[0].reshape(29, 29, 19)
    return sighat
