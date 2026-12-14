from __future__ import annotations

import numpy as np
import pytest
from tdsm.dicts import MonomialsCoreDict, SVDTTBuilder, TensorProductDict


def sample_data(n_samples):
    """一括評価と独立に一点ずつ直積を計算する。"""
    psi = MonomialsCoreDict(degree=2)
    angles = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
    states = np.column_stack(
        [0.8 * np.cos(angles), 0.6 * np.sin(angles + 0.3), 0.3 * np.cos(2.0 * angles)]
    )
    lifted = np.stack([
        np.kron(np.kron(psi.lift_point(a), psi.lift_point(b)), psi.lift_point(c))
        for a, b, c in states
    ], axis=1)
    return states, lifted


def builder(**kwargs):
    return SVDTTBuilder(TensorProductDict(MonomialsCoreDict(degree=2), ndim=3), **kwargs)


def dense_tt_svd_ranks(lifted_tensor: np.ndarray, rel_tol: float) -> list[int]:
    """dense なデータテンソル (n_1, ..., n_d, m) に教科書どおりの TT-SVD を掛けたランクを返す。"""
    shape = lifted_tensor.shape
    n_cuts = len(shape) - 1
    delta = rel_tol / np.sqrt(n_cuts) * np.linalg.norm(lifted_tensor)
    ranks = [1]
    remainder = lifted_tensor.reshape(1, -1)
    for mode_dim in shape[:-1]:
        matrix = remainder.reshape(ranks[-1] * mode_dim, -1)
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        tails = np.sqrt(np.cumsum(s[::-1] ** 2))[::-1]
        rank = max(1, int(np.count_nonzero(tails > delta)))
        ranks.append(rank)
        remainder = s[:rank, np.newaxis] * vt[:rank]
    return ranks


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("criterion, tol", [("none", 0.0)] + [
    (criterion, tol)
    for criterion in ("frobenius", "frobenius_absolute")
    for tol in (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 0.1)
])
def test_factorization(criterion, tol, weighted):
    x, lifted = sample_data(20)
    weights = 0.9 ** np.arange(19, -1, -1) if weighted else None
    if weighted:
        lifted *= weights
    threshold = None if criterion == "none" else tol
    if criterion == "frobenius_absolute":
        threshold *= np.linalg.norm(lifted)
    tt, s, vt = builder(criterion=criterion, threshold=threshold).factorize(x, weights=weights)
    basis = tt.to_dense_chain().reshape(-1, tt.ranks[-1])
    approx = (basis * s) @ vt
    assert np.linalg.norm(approx - lifted) <= tol * np.linalg.norm(lifted) + 1e-10
    assert np.allclose(vt @ vt.T, np.eye(s.size))
    for core in tt.cores:
        unfolded = np.asarray(core).reshape(-1, core.shape[2])
        assert np.allclose(unfolded.T @ unfolded, np.eye(core.shape[2]))
    if tol:
        assert list(tt.ranks) == dense_tt_svd_ranks(lifted.reshape(3, 3, 3, -1), tol)
    else:
        assert np.allclose(s, np.linalg.svd(lifted, compute_uv=False)[:s.size])


@pytest.mark.parametrize("criterion, threshold", [
    ("none", None), ("relative", 0.01), ("absolute", 0.01), ("energy", 0.99),
    ("numerical_rank", None), ("frobenius", 0.0), ("cumulative", 0.999),
])
def test_rank_limit(criterion, threshold):
    x, _ = sample_data(15)
    tt, s, vt = builder(criterion=criterion, threshold=threshold, max_rank=3).factorize(x)
    assert max(tt.ranks) <= 3
    assert s.size == tt.ranks[-1]
    assert vt.shape == (s.size, len(x))


def test_cumulative_compatibility():
    x, _ = sample_data(15)
    full, _, _ = builder().factorize(x)
    old, old_s, _ = builder(threshold_for_svd=0.9).factorize(x)
    new, s, _ = builder(criterion="cumulative", threshold=0.9).factorize(x)
    assert new.ranks == old.ranks
    assert np.allclose(s, old_s)
    assert s.size < full.ranks[-1]


def test_invalid_inputs():
    x, _ = sample_data(4)
    with pytest.raises(ValueError):
        builder().factorize(x[:0])
    with pytest.raises(ValueError, match="threshold"):
        builder(threshold_for_svd=-1.0)
    with pytest.raises(ValueError, match="weights must have length 4"):
        builder().factorize(x, weights=np.ones(3))
    with pytest.raises(ValueError, match="max_rank"):
        builder(max_rank=0)
    with pytest.raises(ValueError, match="threshold_for_svd"):
        builder(threshold_for_svd=0.8, criterion="relative")
