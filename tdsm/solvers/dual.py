"""TT 形式で双対方程式を解く solver を提供する。"""

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import sympy as sp
from ddsm.solvers.model import BaseModel
from ddsm.solvers.time_grid import TimeGrid

from ..dicts import MonomialsCoreDict, TensorProductDict
from ..tenalg import add_operator, inner_product
from ..tensor import TTOperator, TTTensor, filled_tensor
from .ode import CrankNicolson, LinearSolverOptions


@dataclass(slots=True, eq=False)
class TTStatsTrajectory:
    """時刻ごとの統計量と内部状態列を表す。

    Attributes
    ----------
    time_grid : TimeGrid
        時間グリッド。
    values : np.ndarray
        観測時刻ごとの統計量。
    states : Sequence[TTTensor]
        観測時刻ごとの内部状態列。

    Raises
    ------
    ValueError
        統計量または状態列の形状が不正な場合。
    """

    time_grid: TimeGrid
    values: np.ndarray
    states: Sequence[TTTensor]

    def __post_init__(self) -> None:
        """統計量と内部状態列の形状を検証する。

        Raises
        ------
        ValueError
            統計量または状態列の長さが観測時刻列と一致しない場合。
        """
        self.values = np.asarray(self.values).copy()
        self.states = tuple(value.copy() for value in self.states)

        if self.values.ndim != 1:
            raise ValueError("stats must be a 1D array")
        # ddsm の StatsTrajectory と同じく、初期時刻 t = 0 の値は含めない。
        if self.values.shape[0] != len(self.time_grid.obs_times) - 1:
            raise ValueError("values length must match len(time_grid.obs_times) - 1")
        if len(self.states) != len(self.time_grid.obs_times) - 1:
            raise ValueError("states length must match len(time_grid.obs_times) - 1")

    @property
    def obs_times(self) -> np.ndarray:
        """観測時刻列。"""
        return self.time_grid.obs_times


def create_generator(model: BaseModel, degree: int) -> TTOperator:
    """SDE モデルの Koopman 生成子を TT operator として構築する。

    Parameters
    ----------
    model : BaseModel
        随伴作用素を構築する SDE モデル。
    degree : int
        各 mode の最大次数。

    Returns
    -------
    TTOperator
        辞書として Monomials4TT を使って得られる Koopman 生成子を表す TT operator。
    """
    sym_derivs = sp.symarray(r'\partial', (model.dim,))
    L = model.build_adjoint_operator(sym_derivs)

    variables: list[sp.Symbol] = []
    variables.extend(model.sym_xs.flat)
    variables.extend(sym_derivs.flat)

    n_trunc = degree + 1
    dim = model.dim
    TT_op: TTOperator = None  # type: ignore

    # 式に具体的なパラメータを代入し、オペレータを求める。
    # 項が 1 つだけの式は Add にならないため、args ではなく make_args で項に分ける。
    expand = sp.expand(L.subs(model.param_pairs))
    for e, arg in enumerate(sp.Add.make_args(expand)):   # 各項（イベント）ごとに処理
        powers, coeff = sp.Poly(arg, *variables).terms()[0]  # 次数と係数を得る
        degree_list = np.array(powers, dtype=int)
        state_change = degree_list[:dim] - degree_list[dim:]  # 状態変化のベクトルを得る
        state_rate = degree_list[dim:]  # 微分演算子の部分の次数を得る（これが係数に反映される）
        cores = []
        for d in range(dim):
            if state_rate[d] == 0:
                comp = np.eye(n_trunc, k=-state_change[d])
            elif state_rate[d] == 1:
                comp = np.eye(
                    n_trunc, k=-state_change[d])@np.diag(np.arange(n_trunc))
            else:
                comp = np.eye(
                    n_trunc, k=-state_change[d])@np.diag(np.arange(n_trunc)*(np.arange(n_trunc)-1))
            core = np.zeros([1, n_trunc, n_trunc, 1])

            # TTは2次元以上でないと定義できない
            # なので必ずdim >= 2
            if d == 0:
                core[0, :, :, 0] = float(coeff)*comp
            else:
                core[0, :, :, 0] = comp
            cores.append(core)

        if e == 0:  # 最初だけ作成
            TT_op = TTOperator(cores)
        else:
            TT_op = add_operator(TT_op, TTOperator(cores))

    return TT_op


class TTDual:
    """TT 形式の Crank-Nicolson 法で双対方程式を解くソルバー。"""

    degree: int
    tt_rank: int
    threshold: float | None
    method: Literal['als', 'mals']
    _core_psi: MonomialsCoreDict

    def __init__(
        self,
        *,
        degree: int,
        tt_rank: int,
        threshold: float | None,
        method: Literal['als', 'mals'] = 'als',
    ) -> None:
        """TT dual ソルバーを初期化する。

        Parameters
        ----------
        degree : int
            各 mode の最大次数。
        tt_rank : int
            Crank-Nicolson で使う最大 TT rank。
        threshold : float or None
            TT rank 打ち切り閾値。``None`` の場合は打ち切らない。
        method : {"als", "mals"}, default "als"
            線形方程式ソルバーの種類。
        """
        self.degree = degree
        self.tt_rank = tt_rank
        self.threshold = threshold
        self.method = method
        self._core_psi = MonomialsCoreDict(degree=degree)

    def _calc_stat(self, tt: TTTensor, x0: np.ndarray) -> float:
        """初期点で評価した TT tensor の期待値を計算する。

        Parameters
        ----------
        tt : TTTensor
            評価対象の TT tensor。
        x0 : np.ndarray
            初期点。

        Returns
        -------
        float
            初期点で評価した期待値。
        """

        psi = TensorProductDict(
            self._core_psi,
            ndim=x0.size,
        )
        lifted = psi.lift_point(x0)
        return float(inner_product(lifted, tt))


    def solve_ode(self, *, model: BaseModel, time_grid: TimeGrid, comp_index: list[int]) -> Sequence[TTTensor]:
        """双対方程式を解き、観測時刻ごとの統計量と状態を返す。

        Parameters
        ----------
        model : BaseModel
            対象とする BaseModel。
        time_grid : TimeGrid
            時間離散化と保存時刻の設定。
        comp_index : list[int]
            初期 TT tensor で 1 を置く各 mode の単項式次数。

        Returns
        -------
        Sequence[TTTensor]
            統計量列と TT tensor 状態列を含む軌道。

        Raises
        ------
        ValueError
            ``comp_index`` の長さが model の次元と一致しない場合、
            または次数が辞書に含まれない場合。
        """
        if len(comp_index) != model.dim:
            raise ValueError("comp_index must have the same length as model dimension.")

        TT_op = create_generator(model, self.degree)

        p_ini = filled_tensor(0, TT_op.col_dims)
        for p, degree in enumerate(comp_index):
            p_ini.cores[p][0, self._core_psi.s2i(degree), 0] = 1

        solver = CrankNicolson(
            solver_type=self.method,
            options=LinearSolverOptions(
                alg_decomp='svd',
                atol=1e-9,
                threshold=self.threshold,
                max_rank=self.tt_rank,
            ))
        states = solver.solve(TT_op, p_ini, time_grid)
        return states


    def solve(self, *, model: BaseModel, x0: np.ndarray, time_grid: TimeGrid, comp_index: list[int]) -> TTStatsTrajectory:
        """双対方程式を解き、観測時刻ごとの統計量と状態を返す。

        Parameters
        ----------
        model : BaseModel
            対象とする BaseModel。
        x0 : np.ndarray
            統計量を評価する初期点。
        time_grid : TimeGrid
            時間離散化と保存時刻の設定。
        comp_index : list[int]
            初期 TT tensor で 1 を置く各 mode の単項式次数。

        Returns
        -------
        TTStatsTrajectory
            統計量列と TT tensor 状態列を含む軌道。
        """
        p_list = self.solve_ode(model=model, time_grid=time_grid, comp_index=comp_index)
        stats = [self._calc_stat(p, x0) for p in p_list]

        return TTStatsTrajectory(time_grid=time_grid, values=np.asarray(stats), states=p_list)
