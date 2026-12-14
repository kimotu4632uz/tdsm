from collections.abc import Sequence
from typing import override

import numpy as np
import numpy.typing as npt
from ddsm.utils import svd
from ddsm.utils.svd import SVDTruncationCriterion
from sklearn.utils.validation import check_array

from ..base._dicts import TensorProductDict, TTBuilder
from ..tensor import TTChainTensor, TTTensor


class SVDTTBuilder(TTBuilder):
    """SVD によってバッチデータを TT へ圧縮する builder。"""

    def __init__(
        self,
        psi: TensorProductDict,
        threshold_for_svd: float | None = None,
        *,
        criterion: SVDTruncationCriterion = "none",
        threshold: float | None = None,
        max_rank: int | None = None,
    ) -> None:
        """各 mode に trunc_svd の打ち切り基準を適用する。

        frobenius / frobenius_absolute の threshold はテンソル全体の
        相対 / 絶対誤差。max_rank が優先されると誤差が閾値を超え得る。
        旧引数 threshold_for_svd は cumulative の閾値として扱う。
        """
        super().__init__(psi)
        if threshold_for_svd is not None:
            if criterion != "none" or threshold is not None:
                raise ValueError("threshold_for_svd cannot be combined with criterion or threshold")
            criterion, threshold = "cumulative", threshold_for_svd
        # 単体インストール時の旧 ddsm では trunc_svd 内で検証する。
        if hasattr(svd, "validate_trunc_svd_params"):
            svd.validate_trunc_svd_params(criterion=criterion, threshold=threshold, max_rank=max_rank)
        self.threshold_for_svd = threshold_for_svd
        self.criterion = criterion
        self.threshold = threshold
        self.max_rank = max_rank

    @override
    def _build_from_core_features(self, core_features: Sequence[np.ndarray]) -> TTTensor:
        """辞書評価済み特徴から sample mode を含む `TTTensor` を構築する。

        Parameters
        ----------
        core_features : Sequence[np.ndarray]
            各 mode ごとの特徴行列列。

        Returns
        -------
        TTTensor
            空間 mode と sample mode を持つ `TTTensor`。
        """
        basis_tt, singular_values, right_vectors = self._factorize_from_core_features(core_features)
        residual = singular_values[:, None] * right_vectors
        sample_core = residual.reshape(residual.shape[0], residual.shape[1], 1)
        return TTTensor([*basis_tt.cores, sample_core])

    def factorize(
        self,
        x: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        dtype: npt.DTypeLike | None = None,
    ) -> tuple[TTChainTensor, np.ndarray, np.ndarray]:
        """状態行列を一括で辞書評価し、(TT 基底, 特異値, V^T) を返す。

        weights は各サンプル列に直接掛ける係数。dtype で特徴行列と
        重みの計算精度を指定できる。
        """
        x = check_array(x)
        if weights is not None:
            weights = check_array(weights, ensure_2d=False, dtype=dtype)
            if weights.shape != (len(x),):
                raise ValueError(f"weights must have length {len(x)}, got shape {weights.shape}")
        return self._factorize_from_core_features(
            self.psi._lift_cores_batch(x), weights=weights, dtype=dtype
        )

    def _factorize_from_core_features(
        self,
        core_features: Sequence[np.ndarray],
        *,
        weights: np.ndarray | None = None,
        dtype: npt.DTypeLike | None = None,
    ) -> tuple[TTChainTensor, np.ndarray, np.ndarray]:
        """辞書評価済み特徴を TT 基底と右側行列へ分解する。

        Parameters
        ----------
        core_features : Sequence[np.ndarray]
            各 mode ごとに形状 ``(n_samples, feature_dim)`` を持つ配列列。

        Returns
        -------
        tuple[TTChainTensor, np.ndarray, np.ndarray]
            ``(TT 基底, 特異値, 右特異ベクトル行列)``。

        Raises
        ------
        ValueError
            入力が空、shape が不整合、またはサンプル数が一致しない場合。
        """
        if len(core_features) == 0:
            raise ValueError("core_features must contain at least one mode")

        num_data = core_features[0].shape[0]
        for mode_index, features in enumerate(core_features):
            if features.ndim != 2:
                raise ValueError(f"core_features[{mode_index}] must be 2-dimensional")
            if features.shape[0] == 0 or features.shape[1] == 0:
                raise ValueError(f"core_features[{mode_index}] must be non-empty")
            if features.shape[0] != num_data:
                raise ValueError("All core_features must share the same number of samples")

        # SVD スイープは「サンプル=列」を前提とするため (feature_dim, n_samples) に転置する。
        mode_features = [np.asarray(features, dtype=dtype).T for features in core_features]
        residual = (
            np.ones((1, num_data), dtype=mode_features[0].dtype)
            if weights is None else weights[None, :]
        )
        criterion, threshold = self.criterion, self.threshold
        suffix_norms = None
        if criterion in ("frobenius", "frobenius_absolute") and threshold is not None:
            # 各列に未処理の因子のノルム積を掛けると、密な unfolding と
            # 同じ左特異ベクトル・特異値が得られる。
            norms = np.stack([np.linalg.norm(f, axis=0) for f in mode_features])
            suffix_norms = np.ones_like(norms)
            for k in range(len(mode_features) - 2, -1, -1):
                suffix_norms[k] = suffix_norms[k + 1] * norms[k + 1]
            if criterion == "frobenius":
                threshold *= float(np.linalg.norm(residual[0] * suffix_norms[0] * norms[0]))
            threshold /= np.sqrt(len(mode_features))
            criterion = "frobenius_absolute"

        cores = []
        for k, features in enumerate(mode_features):
            prefix = (residual[:, None, :] * features[None, :, :]).reshape(-1, num_data)
            last = k == len(mode_features) - 1
            matrix = prefix if suffix_norms is None or last else prefix * suffix_norms[k]
            u, s, vt = svd.trunc_svd(
                matrix, criterion=criterion, threshold=threshold, max_rank=self.max_rank
            )
            cores.append(u.reshape(residual.shape[0], features.shape[0], s.size))
            if not last:
                # 未処理の因子は次段以降で掛けるため、ノルム積を含めずに射影する。
                residual = u.conj().T @ prefix if suffix_norms is not None else s[:, None] * vt

        return TTChainTensor(cores, copy=False), s, vt
