import math

import numpy as np
import pytest
import scipy.sparse
import scipy.spatial

from ..kdtree import DISTANCE_METRICS, FLOAT_EPS, Arc_KDTree, KDTree
from ..sphere import RADIUS_EARTH_KM, RADIUS_EARTH_MILES, toXYZ

PTS = [(0, 90), (0, 0), (180, 0), (0, -90)]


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


def test_module_constants():
    assert DISTANCE_METRICS == ["Euclidean", "Arc"]
    assert np.finfo(float).eps == FLOAT_EPS


def test_kdtree_factory_metrics_and_warnings():
    with pytest.warns(FutureWarning, match="The KDTree class is deprecated"):
        kd_euc = KDTree(PTS, distance_metric="euclidean")
    assert isinstance(kd_euc, (scipy.spatial.KDTree, scipy.spatial.cKDTree))

    with pytest.warns(FutureWarning, match="The KDTree class is deprecated"):
        kd_arc = KDTree(PTS, distance_metric="arc", radius=RADIUS_EARTH_MILES)
    assert isinstance(kd_arc, Arc_KDTree)
    assert kd_arc.radius == RADIUS_EARTH_MILES
    assert math.isclose(kd_arc.circumference, 2 * math.pi * RADIUS_EARTH_MILES)

    with pytest.warns(FutureWarning, match="The KDTree class is deprecated"):
        kd_unknown = KDTree(PTS, distance_metric="Manhattan")
    assert kd_unknown is None


def test_arc_kdtree_deprecation_and_to_xyz():
    with pytest.warns(FutureWarning, match="The Arc_KDTree class is deprecated"):
        kd = Arc_KDTree(PTS, radius=RADIUS_EARTH_KM)

    xyz_1d = np.array([1.0, 0.0, 0.0])
    assert np.array_equal(kd._toXYZ(xyz_1d), xyz_1d)

    xyz_2d = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert np.array_equal(kd._toXYZ(xyz_2d), xyz_2d)

    res_1d = kd._toXYZ((0, 0))
    assert isinstance(res_1d, np.ndarray)
    assert np.allclose(res_1d, toXYZ((0, 0)))

    res_2d = kd._toXYZ([(0, 0), (180, 0)])
    assert np.allclose(res_2d, [toXYZ((0, 0)), toXYZ((180, 0))])


def test_arc_kdtree_query_variants():
    with pytest.warns(FutureWarning):
        kd = Arc_KDTree(PTS, radius=RADIUS_EARTH_KM)

    d_self, i_self = kd.query((0, 0))
    assert np.isclose(d_self, 0.0)
    assert i_self == 1

    d_eq, i_eq = kd.query((90, 0), k=4)
    assert d_eq.shape == (4,)
    assert i_eq.shape == (4,)
    assert np.allclose(d_eq, kd.circumference / 4.0)

    d_data, i_data = kd.query(kd.data, k=3)
    d_pts, i_pts = kd.query(PTS, k=3)
    assert d_data.shape == (4, 3)
    assert np.allclose(d_data, d_pts)
    assert np.array_equal(i_data, i_pts)

    d_bound_0d, i_bound_0d = kd.query((90, 0), k=1, distance_upper_bound=1.0)
    assert math.isinf(d_bound_0d)
    assert i_bound_0d == len(PTS)

    d_bound_1d, i_bound_1d = kd.query((90, 0), k=2, distance_upper_bound=1.0)
    assert np.all(np.isinf(d_bound_1d))
    assert np.all(i_bound_1d == len(PTS))


def test_arc_kdtree_count_neighbors_and_bounds():
    with pytest.warns(FutureWarning):
        kd = Arc_KDTree(PTS, radius=RADIUS_EARTH_KM)

    assert kd.count_neighbors(kd, 0) == 4
    assert kd.count_neighbors(kd, kd.circumference / 2.0) == 16

    with pytest.raises(ValueError, match="1/2 circumference"):
        kd.count_neighbors(kd, kd.circumference * 0.6)


def test_arc_kdtree_query_ball_point_and_tree():
    with pytest.warns(FutureWarning):
        kd = Arc_KDTree(PTS, radius=RADIUS_EARTH_KM)
    with pytest.warns(FutureWarning):
        kd_miles = Arc_KDTree(PTS, radius=RADIUS_EARTH_MILES)

    single = kd.query_ball_point((0, 90), kd.circumference / 4.0)
    assert sorted(single) == [0, 1, 2]

    quarter = kd.query_ball_point(PTS, kd.circumference / 4.0)
    assert [sorted(item) for item in quarter] == [
        [0, 1, 2],
        [0, 1, 3],
        [0, 2, 3],
        [1, 2, 3],
    ]

    half = kd.query_ball_point(PTS, kd.circumference / 2.0)
    assert [sorted(item) for item in half] == [[0, 1, 2, 3]] * 4

    with pytest.raises(ValueError, match="1/2 circumference"):
        kd.query_ball_point(PTS, kd.circumference * 0.6)

    tree_quarter = kd.query_ball_tree(kd, kd.circumference / 4.0)
    assert [sorted(item) for item in tree_quarter] == [
        [0, 1, 2],
        [0, 1, 3],
        [0, 2, 3],
        [1, 2, 3],
    ]

    with pytest.raises(ValueError, match="same radius"):
        kd.query_ball_tree(kd_miles, kd.circumference / 4.0)

    with pytest.raises(ValueError, match="1/2 circumference"):
        kd.query_ball_tree(kd, kd.circumference * 0.6)


def test_arc_kdtree_query_pairs_and_sparse_distance_matrix():
    with pytest.warns(FutureWarning):
        kd = Arc_KDTree(PTS, radius=RADIUS_EARTH_KM)
    with pytest.warns(FutureWarning):
        kd_miles = Arc_KDTree(PTS, radius=RADIUS_EARTH_MILES)

    assert kd.query_pairs(kd.circumference / 4.0) == {
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 3),
    }
    assert kd.query_pairs(kd.circumference / 2.0) == {
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    }

    with pytest.raises(ValueError, match="1/2 circumference"):
        kd.query_pairs(kd.circumference * 0.6)

    mat = kd.sparse_distance_matrix(kd, kd.circumference / 4.0)
    assert isinstance(mat, scipy.sparse.dok_matrix)
    assert mat.shape == (4, 4)
    assert np.allclose(mat[0, 1], kd.circumference / 4.0)
    assert mat[0, 3] == 0.0

    mat_half = kd.sparse_distance_matrix(kd, kd.circumference / 2.0)
    assert np.allclose(mat_half[0, 3], kd.circumference / 2.0)

    with pytest.raises(ValueError, match="same radius"):
        kd.sparse_distance_matrix(kd_miles, kd.circumference / 4.0)

    with pytest.raises(ValueError, match="1/2 circumference"):
        kd.sparse_distance_matrix(kd, kd.circumference * 0.6)
