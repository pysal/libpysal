import geodatasets
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal
from scipy.sparse import csr_array
from shapely import get_coordinates

from libpysal import graph

TRIANGULATIONS = ["delaunay", "gabriel", "relative_neighborhood", "voronoi"]

"""
This file tests Graph initialisation from various build_* constructors. The correctness
of the underlying data shall be tested in respective constructor test suites.
"""


@pytest.mark.network
class TestContiguity:
    def setup_method(self):
        self.gdf = gpd.read_file(geodatasets.get_path("nybb"))
        self.gdf_str = self.gdf.set_index("BoroName")

    def test_vertex_intids(self):
        g = graph.Graph.build_contiguity(self.gdf)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(self.gdf.index, g.unique_ids, exact="equiv")

    def test_vertex_strids(self):
        g = graph.Graph.build_contiguity(self.gdf_str)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(
            self.gdf_str.index, g.unique_ids, check_names=False, exact="equiv"
        )

    def test_rook_intids(self):
        g = graph.Graph.build_contiguity(self.gdf, strict=True)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_rook_strids(self):
        g = graph.Graph.build_contiguity(self.gdf_str, strict=True)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_queen_intids(self):
        g = graph.Graph.build_contiguity(self.gdf, rook=False, strict=True)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_queen_strids(self):
        g = graph.Graph.build_contiguity(self.gdf_str, rook=False, strict=True)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_vertex_intids_perimeter(self):
        g = graph.Graph.build_contiguity(self.gdf, by_perimeter=True)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_vertex_strid_perimeters(self):
        g = graph.Graph.build_contiguity(self.gdf_str, by_perimeter=True)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_rook_intids_perimeter(self):
        g = graph.Graph.build_contiguity(self.gdf, strict=True, by_perimeter=True)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_rook_strid_perimeters(self):
        g = graph.Graph.build_contiguity(self.gdf_str, strict=True, by_perimeter=True)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_queen_intid_perimeters(self):
        g = graph.Graph.build_contiguity(
            self.gdf, rook=False, strict=True, by_perimeter=True
        )

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_queen_strids_perimeter(self):
        g = graph.Graph.build_contiguity(
            self.gdf_str, rook=False, strict=True, by_perimeter=True
        )

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_block_contiguity(self):
        regimes = ["n", "n", "s", "s", "e", "e", "w", "w", "e", "l"]
        g = graph.Graph.build_block_contiguity(regimes)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        regimes = pd.Series(
            regimes,
            index=[
                "f",
                "g",
                "h",
                "i",
                "j",
                "a",
                "b",
                "c",
                "d",
                "e",
            ],
        )
        g = graph.Graph.build_block_contiguity(regimes)
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(regimes.index, g.unique_ids, exact="equiv")

    def test_fuzzy_contiguity_intids(self):
        g = graph.Graph.build_fuzzy_contiguity(self.gdf)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(self.gdf.index, g.unique_ids, exact="equiv")

    def test_fuzzy_contiguity_strids(self):
        g = graph.Graph.build_fuzzy_contiguity(self.gdf_str)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(
            self.gdf_str.index, g.unique_ids, check_names=False, exact="equiv"
        )

    def test_fuzzy_contiguity_kwargs(self):
        g = graph.Graph.build_fuzzy_contiguity(self.gdf_str, resolution=2)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)


@pytest.mark.network
class TestTriangulation:
    def setup_method(self):
        gdf = gpd.read_file(geodatasets.get_path("geoda liquor_stores")).explode(
            ignore_index=True
        )
        self.gdf = gdf[~gdf.geometry.duplicated()]
        self.gdf_str = self.gdf.set_index("placeid")

    @pytest.mark.parametrize("method", TRIANGULATIONS)
    def test_triangulation_intids(self, method):
        g = graph.Graph.build_triangulation(self.gdf, method)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(self.gdf.index, g.unique_ids, exact="equiv")

    @pytest.mark.parametrize("method", TRIANGULATIONS)
    def test_triangulation_strids(self, method):
        g = graph.Graph.build_triangulation(self.gdf_str, method)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(
            self.gdf_str.index, g.unique_ids, check_names=False, exact="equiv"
        )

    @pytest.mark.parametrize("method", TRIANGULATIONS)
    def test_triangulation_intids_kernel(self, method):
        g = graph.Graph.build_triangulation(
            self.gdf, method, kernel="parabolic", bandwidth=7500
        )
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    @pytest.mark.parametrize("method", TRIANGULATIONS)
    def test_triangulation_strids_kernel(self, method):
        g = graph.Graph.build_triangulation(
            self.gdf_str, method, kernel="parabolic", bandwidth=7500
        )

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_invalid_method(self):
        with pytest.raises(ValueError, match="Method 'invalid' is not supported"):
            graph.Graph.build_triangulation(
                self.gdf, method="invalid", kernel="parabolic", bandwidth=7500
            )

    def test_delunay_subsets(self):
        delaunay = graph.Graph.build_triangulation(
            self.gdf_str, "delaunay", kernel="identity"
        )
        gabriel = graph.Graph.build_triangulation(
            self.gdf_str, "gabriel", kernel="identity"
        )
        rn = graph.Graph.build_triangulation(
            self.gdf_str, "relative_neighborhood", kernel="identity"
        )
        pd.testing.assert_series_equal(
            gabriel.adjacency, delaunay.adjacency.loc[gabriel.adjacency.index]
        )
        pd.testing.assert_series_equal(
            rn.adjacency, delaunay.adjacency.loc[rn.adjacency.index]
        )

    def test_sorting(self):
        delaunay = graph.Graph.build_triangulation(self.gdf)
        pd.testing.assert_index_equal(
            pd.Index(self.gdf.index), delaunay.unique_ids, exact="equiv"
        )


@pytest.mark.network
class TestKernel:
    def setup_method(self):
        self.gdf = gpd.read_file(geodatasets.get_path("geoda liquor_stores")).explode(
            ignore_index=True
        )
        self.gdf_str = self.gdf.set_index("placeid")

    def test_kernel_precompute(self):
        pytest.importorskip("pyproj")
        sklearn = pytest.importorskip("sklearn")
        df = gpd.read_file(geodatasets.get_path("nybb"))
        df = df.to_crs(df.estimate_utm_crs())
        distmat = csr_array(
            sklearn.metrics.pairwise.euclidean_distances(get_coordinates(df.centroid))
        )
        g = graph.Graph.build_kernel(distmat, metric="precomputed", taper=False)
        expected = np.array(
            [
                0.04,
                0.177,
                0.076,
                0.013,
                0.04,
                0.271,
                0.242,
                0.212,
                0.177,
                0.271,
                0.241,
                0.105,
                0.076,
                0.242,
                0.241,
                0.288,
                0.013,
                0.212,
                0.105,
                0.288,
            ]
        )

        assert_array_almost_equal(g.adjacency.values, expected, 3)

        pd.testing.assert_index_equal(df.index, g.unique_ids, exact="equiv")

    def test_kernel_intids(self):
        g = graph.Graph.build_kernel(self.gdf)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(self.gdf.index, g.unique_ids, exact="equiv")

    def test_kernel_strids(self):
        g = graph.Graph.build_kernel(self.gdf_str)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(
            self.gdf_str.index, g.unique_ids, check_names=False, exact="equiv"
        )

    def test_adaptive_bandwidth(self):
        """build_kernel with bandwidth='adaptive' should work end-to-end."""
        from shapely.geometry import Point

        rng = np.random.default_rng(6301)
        coords = gpd.GeoSeries([Point(*p) for p in rng.laplace(size=(20, 2)) / 50])
        g_fixed = graph.Graph.build_kernel(coords, k=4)
        g_adaptive = graph.Graph.build_kernel(coords, k=4, bandwidth="adaptive")

        # Same neighbour topology between fixed and adaptive ...
        assert set(
            zip(
                g_fixed.adjacency.index.get_level_values("focal"),
                g_fixed.adjacency.index.get_level_values("neighbor"),
                strict=True,
            )
        ) == set(
            zip(
                g_adaptive.adjacency.index.get_level_values("focal"),
                g_adaptive.adjacency.index.get_level_values("neighbor"),
                strict=True,
            )
        )

        # ... but the kernel weights must differ.
        assert not np.allclose(g_fixed.adjacency.values, g_adaptive.adjacency.values)

        # Check against actual values
        assert g_adaptive.adjacency.values.mean() == pytest.approx(0.2946159834)
        assert g_adaptive.adjacency.values.max() == pytest.approx(0.3978916872)

    def test_knn_intids(self):
        g = graph.Graph.build_knn(self.gdf, k=3, coplanar="jitter")

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_knn_strids(self):
        g = graph.Graph.build_kernel(self.gdf_str, k=3, coplanar="jitter")

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_code_consistency(self):
        gdf = gpd.read_file(geodatasets.get_path("geoda guerry"))
        g = graph.Graph.build_kernel(gdf.centroid, k=2)

        assert g.sparse.shape == (85, 85)

    def test_knn_tree_scipy(self):
        from scipy import spatial

        gdf = gpd.read_file(geodatasets.get_path("nybb"))
        gdf = gdf.set_geometry(gdf.centroid)

        tree = spatial.KDTree(gdf.geometry.get_coordinates())
        g = graph.Graph.build_knn(tree, k=3)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)
        assert g.n == len(gdf)

    def test_knn_tree_sklearn_kdtree(self):
        pytest.importorskip("sklearn")
        from sklearn import neighbors

        gdf = gpd.read_file(geodatasets.get_path("nybb"))
        gdf = gdf.set_geometry(gdf.centroid)

        tree = neighbors.KDTree(gdf.geometry.get_coordinates())
        g = graph.Graph.build_knn(tree, k=3)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)
        assert g.n == len(gdf)

    def test_knn_tree_sklearn_balltree(self):
        pytest.importorskip("sklearn")
        from sklearn import neighbors

        gdf = gpd.read_file(geodatasets.get_path("nybb"))
        gdf = gdf.set_geometry(gdf.centroid)

        tree = neighbors.BallTree(gdf.geometry.get_coordinates())
        g = graph.Graph.build_knn(tree, k=3)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)
        assert g.n == len(gdf)


@pytest.mark.network
class TestDistanceBand:
    def setup_method(self):
        df = gpd.read_file(geodatasets.get_path("nybb"))
        self.gdf = df.set_geometry(df.centroid)
        self.gdf_str = self.gdf.set_index("BoroName")

    def test_distance_band_intids(self):
        g = graph.Graph.build_distance_band(self.gdf, 50000)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(self.gdf.index, g.unique_ids, exact="equiv")

    def test_distance_band_strids(self):
        g = graph.Graph.build_distance_band(self.gdf_str, 50000)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

        pd.testing.assert_index_equal(
            self.gdf_str.index, g.unique_ids, check_names=False, exact="equiv"
        )

    def test_distance_band_intids_weighted(self):
        g = graph.Graph.build_distance_band(self.gdf, 50000, binary=False)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_distance_band_strids_weighted(self):
        g = graph.Graph.build_distance_band(self.gdf_str, 50000, binary=False)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_distance_band_intids_kernel(self):
        g = graph.Graph.build_distance_band(
            self.gdf, 50000, binary=False, kernel="gaussian"
        )

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_distance_band_strids_kernel(self):
        g = graph.Graph.build_distance_band(
            self.gdf_str, 50000, binary=False, kernel="gaussian"
        )

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_distance_band_tree_scipy(self):
        from scipy import spatial

        tree = spatial.KDTree(self.gdf.geometry.get_coordinates())
        g = graph.Graph.build_distance_band(tree, 50000)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)
        assert g.n == len(self.gdf)


@pytest.mark.network
class TestAdjacency:
    def setup_method(self):
        self.gdf = gpd.read_file(geodatasets.get_path("nybb"))
        self.gdf_str = self.gdf.set_index("BoroName")
        self.expected_adjacency_intid = pd.DataFrame(
            {
                "focal": {
                    0: 0,
                    1: 1,
                    2: 1,
                    3: 1,
                    4: 2,
                    5: 2,
                    6: 3,
                    7: 3,
                    8: 3,
                    9: 4,
                    10: 4,
                },
                "neighbor": {
                    0: 0,
                    1: 2,
                    2: 3,
                    3: 4,
                    4: 1,
                    5: 3,
                    6: 1,
                    7: 2,
                    8: 4,
                    9: 1,
                    10: 3,
                },
                "weight": {
                    0: 0,
                    1: 1,
                    2: 1,
                    3: 1,
                    4: 1,
                    5: 1,
                    6: 1,
                    7: 1,
                    8: 1,
                    9: 1,
                    10: 1,
                },
            }
        )
        self.expected_adjacency_strid = pd.DataFrame(
            {
                "focal": {
                    0: "Staten Island",
                    1: "Queens",
                    2: "Queens",
                    3: "Queens",
                    4: "Brooklyn",
                    5: "Brooklyn",
                    6: "Manhattan",
                    7: "Manhattan",
                    8: "Manhattan",
                    9: "Bronx",
                    10: "Bronx",
                },
                "neighbor": {
                    0: "Staten Island",
                    1: "Brooklyn",
                    2: "Manhattan",
                    3: "Bronx",
                    4: "Queens",
                    5: "Manhattan",
                    6: "Queens",
                    7: "Brooklyn",
                    8: "Bronx",
                    9: "Queens",
                    10: "Manhattan",
                },
                "weight": {
                    0: 0,
                    1: 1,
                    2: 1,
                    3: 1,
                    4: 1,
                    5: 1,
                    6: 1,
                    7: 1,
                    8: 1,
                    9: 1,
                    10: 1,
                },
            }
        )

    def test_adjacency_intids(self):
        g = graph.Graph.from_adjacency(
            self.expected_adjacency_intid,
        )

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_adjacency_strids(self):
        g = graph.Graph.from_adjacency(
            self.expected_adjacency_strid,
        )

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_adjacency_rename(self):
        adj = self.expected_adjacency_intid
        adj.columns = ["focal", "neighbor", "cost"]  # no longer named weight
        _ = graph.Graph.from_adjacency(adj, weight_col="cost")

    def test_adjacency_wrong(self):
        adj = self.expected_adjacency_intid
        adj.columns = ["focal", "neighbor", "cost"]  # no longer named weight
        with pytest.raises(AssertionError, match='"weight" was given for `weight_col`'):
            graph.Graph.from_adjacency(adj)

    def test_adjacency_match_contiguity(self):
        contiguity = graph.Graph.build_contiguity(self.gdf)
        built = graph.Graph.from_adjacency(self.expected_adjacency_intid)
        assert contiguity == built

        contiguity_str = graph.Graph.build_contiguity(self.gdf_str)
        built_str = graph.Graph.from_adjacency(self.expected_adjacency_strid)
        assert contiguity_str == built_str


class TestMatching:
    def setup_method(self):
        pytest.importorskip("pulp")
        self.gdf = gpd.read_file(geodatasets.get_path("nybb"))
        self.gdf = self.gdf.set_geometry(self.gdf.centroid)
        self.gdf_str = self.gdf.set_index("BoroName")
        self.gdf_str = self.gdf_str.set_geometry(self.gdf_str.centroid)

    def test_matching_intids(self):
        g = graph.Graph.build_spatial_matches(self.gdf, k=1)

        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)

    def test_matching_strids(self):
        g = graph.Graph.build_spatial_matches(self.gdf_str, k=2)

        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["focal"])
        assert pd.api.types.is_string_dtype(g._adjacency.index.dtypes["neighbor"])
        assert pd.api.types.is_numeric_dtype(g._adjacency.dtype)


@pytest.mark.network
class TestTravelNetwork:
    def setup_method(self):
        try:
            import pandana as pandarm
        except ImportError:
            pandarm = pytest.importorskip("pandarm")
        import pooch

        self.net_path = pooch.retrieve(
            "https://spatial-ucr.s3.amazonaws.com/osm/metro_networks_8k/17140.h5",
            known_hash=None,
        )
        df = gpd.read_file(geodatasets.get_path("geoda cincinnati")).to_crs(4326)
        self.df = df.set_geometry(df.centroid)
        with pytest.warns(UserWarning, match="No CRS was passed to geometry input"):
            self.network = pandarm.Network.from_hdf5(self.net_path)

    def test_build_travel_network(self):
        g = graph.Graph.build_travel_cost(self.df, self.network, 500)
        assert_array_almost_equal(
            g.adjacency.head(10).to_numpy(),
            np.array(
                [
                    418.28601074,
                    228.23899841,
                    196.0269928,
                    0.0,
                    341.73498535,
                    478.47799683,
                    298.91699219,
                    445.60501099,
                    174.64199829,
                    0.0,
                ]
            ),
        )
        assert g.n == self.df.shape[0]

        pd.testing.assert_index_equal(self.df.index, g.unique_ids, exact="equiv")

    def test_build_travel_network_kernel(self):
        g = graph.Graph.build_travel_cost(
            self.df, self.network, 500, kernel="triangular"
        )
        assert_array_almost_equal(
            g.adjacency.head(10).to_numpy(),
            np.array(
                [
                    0.16342798,
                    0.543522,
                    0.60794601,
                    1.0,
                    0.31653003,
                    0.04304401,
                    0.40216602,
                    0.10878998,
                    0.650716,
                    1.0,
                ]
            ),
        )
        assert g.n == self.df.shape[0]

    def test_build_travel_network_series(self):
        g = graph.Graph.build_travel_cost(self.df.geometry, self.network, 500)
        assert_array_almost_equal(
            g.adjacency.head(10).to_numpy(),
            np.array(
                [
                    418.28601074,
                    228.23899841,
                    196.0269928,
                    0.0,
                    341.73498535,
                    478.47799683,
                    298.91699219,
                    445.60501099,
                    174.64199829,
                    0.0,
                ]
            ),
        )
        assert g.n == self.df.shape[0]
