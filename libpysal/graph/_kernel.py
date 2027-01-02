import warnings

import numpy
import pandas
import scipy
from packaging.version import Version
from scipy import optimize, sparse, spatial, stats

from libpysal.kernels import _kernel_functions
from libpysal.kernels import kernel as _lps_kernel

from ._utils import (
    CoplanarError,
    _build_coplanarity_lookup,
    _induce_cliques,
    _jitter_geoms,
    _reorder_adjtable_by_ids,
    _sparse_to_arrays,
    _validate_geometry_input,
)

try:
    from sklearn import metrics, neighbors

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

_VALID_GEOMETRY_TYPES = ["Point"]

# Kernels that are exactly zero beyond `bandwidth`. For these we can use
# KDTree.sparse_distance_matrix to avoid building the full N×N distance matrix.
# Infinite-support kernels (e.g. gaussian) also qualify when taper=True, because
# taper explicitly zeroes weights beyond bandwidth — see kernels.kernel().
_COMPACT_SUPPORT_KERNELS = frozenset(
    {
        "triangular",
        "parabolic",
        "bisquare",
        "tricube",
        "cosine",
        "boxcar",
        "discrete",
        "uniform",
    }
)


def _kernel(
    coordinates,
    bandwidth=None,
    metric="euclidean",
    kernel="gaussian",
    k=None,
    ids=None,
    p=2,
    taper=True,
    decay=False,
    coplanar="raise",
    resolve_isolates=True,
    exclude_self_weights=True,
    tree=None,
):
    """
    Compute a kernel function over a distance matrix.

    Paramters
    ---------
    coordinates : numpy.ndarray, geopandas.GeoSeries, geopandas.GeoDataFrame
        geometries over which to compute a kernel. If a geopandas.Geo* object
        is provided, the .geometry attribute is used. If a numpy.ndarray with
        a geometry dtype is used, then the coordinates are extracted and used.
    bandwidth : float or "auto" or "adaptive" (default: None)
        distance to use in the kernel computation. Should be on the same scale as
        the input coordinates. If "adaptive", a per-observation bandwidth
        is used equal to each observation's distance to its k-th nearest
        neighbor. This requires ``k`` to be set. If "auto", the bandwidth
        is optimized as a function of entropy for a given kernel function.
        This ensures that the entropy of the kernel is maximized for a given
        distance matrix. This will result in the smoothing that provide the most
        uniform distribution of kernel values, which is a good proxy for a
        "moderate" level of smoothing.
    metric : string or callable (default: 'euclidean')
        distance function to apply over the input coordinates. Supported options
        depend on whether or not scikit-learn is installed. If so, then any
        distance function supported by scikit-learn is supported here. Otherwise,
        only euclidean, minkowski, and manhattan/cityblock distances are admitted.
    kernel : string or callable (default: 'gaussian')
        kernel function to apply over the distance matrix computed by `metric`.
        The following kernels are supported:
            - triangular:
            - parabolic:
            - gaussian:
            - bisquare:
            - tricube:
            - cosine:
            - exponential:
            - boxcar/discrete/uniform: all distances less than `bandwidth` are 1,
                and all other distances are 0
            - identity/None : do nothing, weight similarity based on raw distance
            - callable : a user-defined function that takes the distance vector and
                the bandwidth and returns the kernel: kernel(distances, bandwidth)
    k : int (default: None)
        number of nearest neighbors used to truncate the kernel. This is assumed
        to be constant across samples. If None, no truncation is conduted.
    ids : numpy.narray (default: None)
        ids to use for each sample in coordinates. Generally, construction functions
        that are accessed via Graph.build_kernel() will set this automatically from
        the index of the input. Do not use this argument directly unless you intend
        to set the indices separately from your input data. Otherwise, use
        data.set_index(ids) to ensure ordering is respected. If None, then the index
        from the input coordinates will be used.
    p : int (default: 2)
        parameter for minkowski metric, ignored if metric != "minkowski".
    taper : bool (default: True)
        remove links with a weight equal to zero
    decay : bool (default: False)
        whether to calculate the kernel using the decay formulation.
        In the decay form, a kernel measures the distance decay in
        similarity between observations. It varies from from maximal
        similarity (1) at a distance of zero to minimal similarity (0
        or negative) at some very large (possibly infinite) distance.
        Otherwise, kernel functions are treated as proper
        volume-preserving probability distributions.
    resolve_isolates : bool
        Try to resolve isolates. Can be disabled if we are dealing with cliques later.
    exclude_self_weights : bool (default: True)
        Remove self-weights
    tree : scipy.spatial.KDTree, sklearn.neighbors.KDTree, \
           sklearn.neighbors.BallTree, optional
        A pre-built tree for distance computation. If provided, `coordinates`
        should be None or the tree's data will be used. This avoids rebuilding
        the tree when it has already been constructed.

    Notes
    -----
    When all weights beyond ``bandwidth`` are zero — either because ``kernel``
    has compact support (bisquare, boxcar, triangular, tricube, cosine,
    parabolic, discrete/uniform) or because ``taper=True`` explicitly zeroes them — and
    ``bandwidth`` is a fixed numeric value and ``metric`` is ``"euclidean"``, a
    fast path is taken using ``scipy.spatial.KDTree.sparse_distance_matrix``.
    This avoids allocating an O(N²) dense distance matrix and instead builds
    only the O(N × avg_neighbors) sparse matrix of pairs within ``bandwidth``.
    All other combinations fall through to the existing dense path unchanged.
    """
    if tree is not None:
        if hasattr(tree, "data"):
            if coordinates is not None:
                warnings.warn(
                    "`tree` provided, so `coordinate` information will be ignored.",
                    stacklevel=2,
                )
            coordinates = numpy.asarray(tree.data)
        else:
            raise ValueError("Provided tree must have a 'data' attribute.")

    if metric != "precomputed":
        coordinates, ids, _ = _validate_geometry_input(
            coordinates, ids=ids, valid_geometry_types=_VALID_GEOMETRY_TYPES
        )
    else:
        assert coordinates.shape[0] == coordinates.shape[1], (
            "coordinates should represent a distance matrix if metric='precomputed'"
        )
        if ids is None:
            ids = numpy.arange(coordinates.shape[0])

    if (
        metric == "haversine"
        and not (
            (coordinates[:, 0] > -180)
            & (coordinates[:, 0] < 180)
            & (coordinates[:, 1] > -90)
            & (coordinates[:, 1] < 90)
        ).all()
    ):
        raise ValueError(
            "'haversine' metric is limited to the range of latitude coordinates "
            "(-90, 90) and the range of longitude coordinates (-180, 180)."
        )

    if k is not None:
        if metric != "precomputed":
            d = _knn(coordinates, k=k, metric=metric, p=p, coplanar=coplanar, tree=tree)
        else:
            if exclude_self_weights:
                coords_for_ranking = coordinates.copy()
                numpy.fill_diagonal(coords_for_ranking, numpy.inf)
            else:
                coords_for_ranking = coordinates

            ranks = coords_for_ranking.argsort(axis=1, kind="stable").argsort(
                axis=1, kind="stable"
            )

            mask = ranks < k
            rows, cols = numpy.where(mask)
            values = coordinates[mask]
            d = sparse.csc_array((values, (rows, cols)), shape=coordinates.shape)
    else:
        if metric != "precomputed":
            # Fast path: when all weights beyond `bandwidth` are zero — either
            # because the kernel has compact support or because taper=True zeroes
            # them explicitly — we only need distances within `bandwidth`.  Use
            # KDTree.sparse_distance_matrix (O(N * neighbors) memory) instead of
            # building the full N×N dense matrix (O(N²) memory).
            if (
                (kernel in _COMPACT_SUPPORT_KERNELS or taper is True)
                and isinstance(bandwidth, (int, float))
                and metric == "euclidean"
            ):
                if tree is None or not isinstance(tree, spatial.KDTree):
                    tree = spatial.KDTree(coordinates)
                if Version(scipy.__version__) >= Version("1.18"):
                    d = sparse.csc_array(
                        tree.sparse_distance_matrix(
                            tree, bandwidth, output_type="coo_array"
                        )
                    )
                else:
                    d = sparse.csc_array(
                        tree.sparse_distance_matrix(
                            tree, bandwidth, output_type="coo_matrix"
                        )
                    )
                if exclude_self_weights:
                    d.setdiag(0)
                    d.eliminate_zeros()
            else:
                dist_kwds = {}
                if metric == "minkowski":
                    dist_kwds["p"] = p
                if tree is not None and hasattr(tree, "data"):
                    d = spatial.distance.pdist(
                        numpy.asarray(tree.data), metric=metric, **dist_kwds
                    )
                    sq = spatial.distance.squareform(d)
                elif HAS_SKLEARN:
                    sq = metrics.pairwise_distances(
                        coordinates, coordinates, metric=metric, **dist_kwds
                    )
                else:
                    if metric not in (
                        "euclidean",
                        "manhattan",
                        "cityblock",
                        "minkowski",
                    ):
                        raise ValueError(
                            f"metric {metric} is not supported by scipy or scikit-learn"
                            "could not be imported."
                        )
                    d = spatial.distance.pdist(coordinates, metric=metric, **dist_kwds)
                    sq = spatial.distance.squareform(d)

                # ensure that self-distance is dropped but 0 between co-located pts not
                # get data and ids for sparse constructor
                data = sq.flatten()
                i = numpy.tile(numpy.arange(sq.shape[0]), sq.shape[0])
                j = numpy.repeat(numpy.arange(sq.shape[0]), sq.shape[0])

                if exclude_self_weights:
                    data = numpy.delete(
                        data, numpy.arange(0, data.size, sq.shape[0] + 1)
                    )
                    i = numpy.delete(i, numpy.arange(0, i.size, sq.shape[0] + 1))
                    j = numpy.delete(j, numpy.arange(0, j.size, sq.shape[0] + 1))

                d = sparse.csc_array((data, (i, j)))
        else:
            d = sparse.csc_array(coordinates)
            if exclude_self_weights:
                # drop only the diagonal; eliminate_zeros() would also drop
                # genuine 0-distance edges between distinct, coincident points
                coo = d.tocoo()
                mask = coo.row != coo.col
                d = sparse.csc_array(
                    (coo.data[mask], (coo.row[mask], coo.col[mask])), shape=d.shape
                )

    if bandwidth == "adaptive":
        if k is None:
            raise ValueError(
                "bandwidth='adaptive' requires `k` to be set so that "
                "per-observation bandwidths can be computed from k-nearest-neighbor "
                "distances."
            )
        # each observation's bandwidth is its distance to its k-th neighbor,
        d_csr = d.tocsr()
        # NOTE: derive `rows` from indptr rather than d_csr.nonzero(). nonzero()
        # only returns indices of truthy values, so it silently drops explicit
        # stored zeros (e.g. the zero-distance edges coplanar="clique" induces
        # between coincident points), leaving `rows` shorter than `d_csr.data`
        # and breaking the maximum.at call below.
        rows = numpy.repeat(numpy.arange(d_csr.shape[0]), numpy.diff(d_csr.indptr))
        bw_per_row = numpy.zeros(d_csr.shape[0])
        numpy.maximum.at(bw_per_row, rows, d_csr.data)
        bandwidth = bw_per_row[rows] * 1.0000001
    elif bandwidth is None:
        bandwidth = numpy.percentile(d.data, 25) if k is None else d.data.max()
    elif bandwidth == "auto":
        if (kernel == "identity") or (kernel is None):
            bandwidth = numpy.nan  # ignored by identity
        else:
            bandwidth = _optimize_bandwidth(d, kernel)
    if callable(kernel):
        d.data = kernel(d.data, bandwidth)
    else:
        d.data = _lps_kernel(d.data, bandwidth, kernel=kernel, taper=taper, decay=decay)
    if taper:
        d.eliminate_zeros()
    return _sparse_to_arrays(d, ids=ids, resolve_isolates=resolve_isolates)


def _knn(coordinates, metric="euclidean", k=1, p=2, coplanar="raise", tree=None):
    """internal function called only within _kernel, never directly to build KNN"""
    coordinates, ids, geoms = _validate_geometry_input(
        coordinates, ids=None, valid_geometry_types=_VALID_GEOMETRY_TYPES
    )
    if coplanar == "jitter":
        if tree is not None:
            raise ValueError(
                "Cannot use a pre-built tree when `coplanar='jitter'`. "
                "The coordinates are modified during jittering, invalidating the "
                "tree. Please strip the 'tree' argument or set `coplanar='raise'` "
                "or `coplanar='clique'`."
            )
        coordinates, geoms = _jitter_geoms(coordinates, geoms=geoms)

    n_coplanar = geoms.geometry.duplicated().sum()
    n_samples, _ = coordinates.shape

    if n_coplanar == 0:
        if metric == "haversine":
            if tree is not None:
                raise ValueError(
                    "Cannot use a pre-built tree when `metric='haversine'`. "
                    "The coordinates are transformed (deg to rad) for this metric, "
                    "invalidating the tree. Please strip the 'tree' argument."
                )
            # sklearn haversine works with (lat,lng) in radians...
            coordinates = numpy.fliplr(numpy.deg2rad(coordinates))
        # Use provided tree if available, otherwise build one
        if tree is not None and hasattr(tree, "query"):
            query = tree.query
        else:
            query = _prepare_tree_query(coordinates, metric, p=p)
        d_linear, ixs = query(coordinates, k=k + 1)
        self_ix, neighbor_ix = ixs[:, 0], ixs[:, 1:]
        d_linear = d_linear[:, 1:]
        self_ix_flat = numpy.repeat(self_ix, k)
        neighbor_ix_flat = neighbor_ix.flatten()
        d_linear_flat = d_linear.flatten()
        if metric == "haversine":
            d_linear_flat * 6371  # express haversine distances in kilometers
        d = sparse.csr_array(
            (d_linear_flat, (self_ix_flat, neighbor_ix_flat)),
            shape=(n_samples, n_samples),
        )
        return d
    else:
        coplanar_lookup, nearest = _build_coplanarity_lookup(geoms)
        _, counts = numpy.unique(nearest, return_counts=True)
        max_at_one_site = counts.max()
        if coplanar == "raise":
            raise CoplanarError(
                f"There are {len(coordinates) - len(coplanar_lookup)} unique locations "
                f"in the dataset, but {len(coordinates)} observations. At least one of "
                f"these sites has {max_at_one_site} points, more than the {k} nearest "
                f"neighbors requested. This means there are more than {k} points in "
                "the same location, which makes this graph type undefined. To address "
                "this issue, consider setting `coplanar='clique'` or consult the "
                "documentation about coplanar points."
            )
        if coplanar == "jitter":
            # force re-jittering over and over again until the coplanarity is broken
            return _knn(
                _jitter_geoms(coordinates, geoms)[-1],
                metric=metric,
                k=k,
                p=p,
                coplanar="jitter",
            )

        if coplanar == "clique":
            heads, tails, weights = _sparse_to_arrays(
                _knn(
                    numpy.delete(coordinates, coplanar_lookup, 0),
                    metric=metric,
                    k=k,
                    p=p,
                    coplanar="raise",
                )
            )
            # map back head and tails to original
            remaining_ix = numpy.delete(numpy.arange(n_samples), coplanar_lookup)
            heads = remaining_ix[heads]
            tails = remaining_ix[tails]
            adjtable = pandas.DataFrame.from_dict(
                {"focal": heads, "neighbor": tails, "weight": weights}
            )
            adjtable = _induce_cliques(
                adjtable, coplanar_lookup, nearest, fill_value=-1
            )
            adjtable["focal"] = ids[adjtable.focal]
            adjtable["neighbor"] = ids[adjtable.neighbor]
            adjtable = _reorder_adjtable_by_ids(adjtable, ids)
            sparse_out = sparse.csr_array(
                (
                    adjtable.weight.values,
                    (adjtable.focal.values, adjtable.neighbor.values),
                ),
                shape=(n_samples, n_samples),
            )
            sparse_out.data[sparse_out.data < 0] = 0
            return sparse_out
        raise ValueError(
            f"'{coplanar}' is not a valid option. Use one of "
            "['raise', 'jitter', 'clique']."
        )


def _distance_band(coordinates, threshold, ids=None, tree=None):
    coordinates, ids, _ = _validate_geometry_input(
        coordinates, ids=ids, valid_geometry_types=_VALID_GEOMETRY_TYPES
    )
    if tree is None or not isinstance(tree, spatial.KDTree):
        tree = spatial.KDTree(coordinates)
    if Version(scipy.__version__) >= Version("1.18"):
        sp = sparse.csr_array(
            tree.sparse_distance_matrix(tree, threshold, output_type="coo_array")
        )
    else:
        sp = sparse.csr_array(
            tree.sparse_distance_matrix(tree, threshold, output_type="coo_matrix")
        )
    return sp


def _prepare_tree_query(coordinates, metric, p=2):
    """
    Construct a tree query function relevant to the input metric.
    Prefer scikit-learn trees if they are available.
    """
    if HAS_SKLEARN:
        dist_kwds = {}
        if metric == "minkowski":
            dist_kwds["p"] = p
        if metric in neighbors.VALID_METRICS["kd_tree"]:
            tree = neighbors.KDTree
        else:
            tree = neighbors.BallTree
        return tree(coordinates, metric=metric, **dist_kwds).query
    else:
        if metric in ("euclidean", "manhattan", "cityblock", "minkowski"):
            tree_ = spatial.KDTree(coordinates)
            p = {"euclidean": 2, "manhattan": 1, "cityblock": 1, "minkowski": p}[metric]

            def query(target, k):
                return tree_.query(target, k=k, p=p)

            return query
        else:
            raise ValueError(
                f"metric {metric} is not supported by scipy, and scikit-learn could "
                "not be imported"
            )


def _optimize_bandwidth(d, kernel):
    """
    Optimize the bandwidth as a function of entropy for a given kernel function.

    This ensures that the entropy of the kernel is maximized for a given
    distance matrix. This will result in the smoothing that provide the most
    uniform distribution of kernel values, which is a good proxy for a
    "moderate" level of smoothing.
    """
    kernel_function = _kernel_functions.get(kernel, kernel)
    assert callable(kernel_function), (
        f"kernel {kernel} was not in supported kernel types "
        f"{_kernel_functions.keys()} or callable"
    )

    def _loss(bandwidth, d=d, kernel_function=kernel_function):
        k_u = kernel_function(d.data, bandwidth)
        bins, _ = numpy.histogram(k_u, bins=int(d.shape[0] ** 0.5), range=(0, 1))
        return -stats.entropy(bins / bins.sum())

    xopt = optimize.minimize_scalar(
        _loss, bounds=(0, d.data.max() * 2), method="bounded"
    )
    return xopt.x
