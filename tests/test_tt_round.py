from __future__ import annotations

import numpy as np
import pytest
from tdsm.tensor import TTChainTensor, TTOperator


def random_chain(ranks: list[int], mode_dim: int = 3, seed: int = 0) -> TTChainTensor:
    """減衰する重みを掛けた乱数コアで open-boundary の TT chain を作る。"""
    rng = np.random.default_rng(seed)
    cores = []
    for left, right in zip(ranks[:-1], ranks[1:], strict=True):
        core = rng.standard_normal((left, mode_dim, right))
        # 右側の添字ほど小さくして、打ち切りで差が出る特異値分布にする
        core *= (0.5 ** np.arange(right))[np.newaxis, np.newaxis, :]
        cores.append(core)
    return TTChainTensor(cores)


def dense(chain: TTChainTensor) -> np.ndarray:
    return chain.to_dense_chain().reshape(-1, chain.ranks[-1])


@pytest.mark.parametrize("rel_tol", [0.0, 1.0e-3, 1.0e-1, 0.5])
@pytest.mark.parametrize("direction", ["left", "right"])
@pytest.mark.parametrize("criterion", ["frobenius", "frobenius_absolute"])
def test_round_error_bound(rel_tol, direction, criterion):
    chain = random_chain([1, 3, 8, 12, 6])
    original = dense(chain)

    threshold = rel_tol if criterion == "frobenius" else rel_tol * np.linalg.norm(original)
    rounded = chain.round(criterion=criterion, threshold=threshold, direction=direction)
    np.testing.assert_array_equal(dense(chain), original)
    if direction == "left":
        for core in rounded.cores[:-1]:
            q = core.left_unfold()
            np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-12)
    else:
        for core in rounded.cores[1:]:
            q = core.right_unfold()
            np.testing.assert_allclose(q @ q.T, np.eye(q.shape[0]), atol=1e-12)

    error = np.linalg.norm(dense(rounded) - original)
    assert error <= rel_tol * np.linalg.norm(original) + 1.0e-10
    # 右端の open-boundary ランクは打ち切らない
    assert rounded.ranks[-1] == chain.ranks[-1]


def test_round_tt_frobenius_reduces_ranks_monotonically() -> None:
    chain = random_chain([1, 3, 8, 12, 6])

    ranks = [chain.round(criterion="frobenius", threshold=tol).ranks for tol in (0.0, 1.0e-2, 1.0e-1, 0.5)]

    for looser, tighter in zip(ranks[1:], ranks[:-1], strict=True):
        assert all(a <= b for a, b in zip(looser, tighter, strict=True))
    assert sum(ranks[-1]) < sum(ranks[0])


def test_round_tt_frobenius_respects_max_rank() -> None:
    chain = random_chain([1, 3, 8, 12, 6])

    rounded = chain.round(criterion="frobenius", threshold=0.0, max_rank=4)

    assert max(rounded.ranks[1:-1]) <= 4


@pytest.mark.parametrize("tol, rank", [(-1., None), (1.1, None), (np.nan, None), (0.5, 0)])
def test_round_tt_frobenius_validates_params_even_without_cuts(tol, rank):
    with pytest.raises(ValueError):
        random_chain([1, 2]).round(criterion="frobenius", threshold=tol, max_rank=rank)


def test_round_single_core():
    chain = random_chain([1, 4])
    result = chain.round(max_rank=1)
    assert result is not chain
    np.testing.assert_array_equal(dense(result), dense(chain))
    with pytest.raises(ValueError, match="direction"):
        chain.round(direction="invalid")


@pytest.mark.parametrize("direction", ["left", "right"])
def test_round_operator(direction):
    rng = np.random.default_rng(42)
    op = TTOperator([rng.normal(size=(a, 2, 2, b)) for a, b in [(1, 5), (5, 6), (6, 1)]])
    result = op.round(direction=direction)
    assert isinstance(result, TTOperator)
    np.testing.assert_allclose(result.matricize_r2l(), op.matricize_r2l(), atol=1e-12)


@pytest.mark.parametrize("method", ["left_ortho", "right_ortho"])
def test_local_criteria(method):
    chain = TTChainTensor([np.eye(3).reshape(1, 3, 3), np.diag([4., 1., 0.]).reshape(3, 3, 1)])
    if method == "left_ortho":
        chain = chain.right_ortho(method="qr")
    sweep = getattr(chain, method)
    assert sweep().ranks[1] == 2
    assert sweep(criterion="none").ranks[1] == 3
    assert sweep(criterion="numerical_rank").ranks[1] == 2
    assert sweep(criterion="absolute", threshold=1.5).ranks[1] == 1
