import numpy as np
import pytest

from tdsm.tensor import RankOneTensor


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_normalized_times_scale_restores_tensor(dtype: type[np.number]) -> None:
    tensor = RankOneTensor([np.array([1, 2], dtype=dtype), np.array([3, 4], dtype=dtype)])

    normalized, scale = tensor.normalized()

    assert np.allclose(normalized.factor_norms(), 1.0)
    assert np.allclose(normalized.to_dense() * scale, tensor.to_dense())


def test_integer_tensor_can_be_multiplied_by_float() -> None:
    tensor = RankOneTensor([np.array([1, 2]), np.array([3, 4])])

    assert np.allclose((0.5 * tensor).to_dense(), 0.5 * np.outer([1, 2], [3, 4]))
