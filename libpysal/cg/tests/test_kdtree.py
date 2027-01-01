import numpy as np
import pytest

from ..kdtree import Arc_KDTree, KDTree


def test_arc_kdtree_query_single_point_k1():
    pts = [(0, 0), (1, 0), (0, 1), (1, 1)]
    with pytest.warns(FutureWarning):
        kd = KDTree(pts, distance_metric="Arc")
    assert isinstance(kd, Arc_KDTree)

    dist_scalar, idx_scalar = kd.query((0.5, 0.5))
    dist_arr, idx_arr = kd.query([(0.5, 0.5)])

    assert np.isscalar(dist_scalar)
    assert np.isclose(dist_scalar, dist_arr[0])
    assert idx_scalar == idx_arr[0]

    dists_k2, idxs_k2 = kd.query((0.5, 0.5), k=2)
    assert dists_k2.shape == (2,)
    assert idxs_k2.shape == (2,)


@pytest.mark.parametrize(
    ("max_distance", "expected_distance"), [(np.pi / 4, np.pi / 6), (np.pi / 12, 0)]
)
def test_arc_kdtree_sparse_distance_matrix_shape(max_distance, expected_distance):
    with pytest.warns(FutureWarning):
        left = Arc_KDTree([(0, 0), (90, 0)])
        right = Arc_KDTree([(30, 0), (150, 0), (180, 0)])

    distances = left.sparse_distance_matrix(right, max_distance)

    assert distances.shape == (2, 3)
    np.testing.assert_allclose(
        distances.toarray(), [[expected_distance, 0, 0], [0, 0, 0]]
    )
