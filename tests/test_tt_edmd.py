import numpy as np
from ddsm.dicts.monomials import KronMonomialsDict

from tdsm.dicts import MonomialsCoreDict
from tdsm.estimators import TTEDMD


def test_tt_edmd_matches_dense_edmd() -> None:
    X = 0.5 * np.random.default_rng(0).normal(size=(60, 3))
    Y = 0.9 * X + 0.1 * X[:, [1, 2, 0]] ** 2
    kwargs = {"core_dicts": MonomialsCoreDict(degree=2)}
    psi = KronMonomialsDict(degree=2)

    model = TTEDMD(psix_kwargs=kwargs, psiy_kwargs=kwargs, threshold_for_pinv=1.0e-10).fit(X, Y)

    expected = psi.lift(Y).T @ np.linalg.pinv(psi.lift(X).T)
    assert np.allclose(model.K_.matricize_r2l(), expected, atol=1.0e-8)
    assert np.allclose(model.predict(X), Y, atol=1.0e-8)


def test_tt_edmd_limits_rank_with_frobenius_criterion() -> None:
    X = np.random.default_rng(0).normal(size=(20, 2))
    model = TTEDMD(criterion="frobenius", threshold=1e-6, max_rank=2).fit(X, X)
    assert np.linalg.matrix_rank(model.K_.matricize_r2l(), tol=1e-10) == 2
