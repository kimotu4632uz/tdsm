import numpy as np
import pytest
from ddsm.dicts.monomials import KronMonomialsDict
from ddsm.solvers import TimeGrid, solve_dual
from ddsm.solvers.dual import create_generator as create_dense_generator
from ddsm.solvers.model import BaseModel, EquationBuilder

from tdsm.solvers import TTDual, create_generator


def noisy_van_der_pol() -> BaseModel:
    builder = EquationBuilder()
    x = builder.create_state_symbols(2)
    mu = builder.create_param_symbol("mu", 1.0)
    sigma = builder.create_param_symbol("sigma", 0.3)
    return builder.build_sde(
        name="noisy van der Pol",
        drifts=np.array([x[1], mu * (1 - x[0] ** 2) * x[1] - x[0]]),
        diffs=np.array([[sigma, 0], [0, sigma]], dtype=object),
    )


def single_term_model(coeff: float) -> BaseModel:
    """生成子の項が 1 つだけになるモデル。"""
    builder = EquationBuilder()
    x = builder.create_state_symbols(2)
    a = builder.create_param_symbol("a", coeff)
    return builder.build_ode(name="single term", drifts=np.array([a * x[0] * x[1], 0 * x[0]]))


def fitted_dict(degree: int, dim: int = 2) -> KronMonomialsDict:
    return KronMonomialsDict(degree).fit(np.zeros((1, dim)))


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(noisy_van_der_pol(), id="noisy_van_der_pol"),
        pytest.param(single_term_model(1.0), id="single_term"),
        pytest.param(single_term_model(-2.0), id="single_term_coeff"),
        pytest.param(single_term_model(0.0), id="zero"),
    ],
)
def test_create_generator_matches_dense_generator(model: BaseModel) -> None:
    degree = 4

    generator = create_generator(model, degree)

    assert np.allclose(generator.matricize_r2l(), create_dense_generator(model, fitted_dict(degree)))


@pytest.mark.parametrize("method", ["als", "mals"])
def test_tt_dual_solve_matches_dense_dual(method: str) -> None:
    model = noisy_van_der_pol()
    degree = 5
    problem = {
        "model": model,
        "x0": np.array([0.5, -0.3]),
        "time_grid": TimeGrid(dt_obs=0.1, dt=0.01, t_f=0.5),
        "comp_index": [1, 0],
    }

    result = TTDual(degree=degree, tt_rank=10, threshold=1.0e-12, method=method).solve(**problem)
    expected = solve_dual(psi=fitted_dict(degree), **problem)

    # 差は LGMRES の許容誤差 (rtol = 1e-4) による。
    assert result.values.shape == expected.values.shape
    assert np.allclose(result.values, expected.values, atol=1.0e-3)
