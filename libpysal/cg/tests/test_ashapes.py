import os

import geopandas
import numpy as np
from shapely import geometry

from ...examples import get_path
from ..alpha_shapes import alpha_shape, alpha_shape_auto

this_directory = os.path.dirname(__file__)


class TestAlphaShapes:
    def setup_method(self):
        eberly = geopandas.read_file(get_path("eberly_net.shp"))
        eberly_vertices = eberly.geometry.apply(
            lambda x: np.hstack(x.xy).reshape(2, 2).T
        ).values
        eberly_vertices = np.vstack(eberly_vertices)
        self.vertices = eberly_vertices

        self.a05 = (
            geopandas.read_file(os.path.join(this_directory, "data/alpha_05.gpkg"))
            .geometry.to_numpy()
            .item()
        )
        self.a10 = (
            geopandas.read_file(os.path.join(this_directory, "data/alpha_tenth.gpkg"))
            .geometry.to_numpy()
            .item()
        )
        self.a2 = (
            geopandas.read_file(os.path.join(this_directory, "data/alpha_fifth.gpkg"))
            .geometry.to_numpy()
            .item()
        )
        self.a25 = (
            geopandas.read_file(os.path.join(this_directory, "data/alpha_fourth.gpkg"))
            .geometry.to_numpy()
            .item()
        )
        self.a25 = (
            geopandas.read_file(os.path.join(this_directory, "data/alpha_fourth.gpkg"))
            .geometry.to_numpy()
            .item()
        )
        circles = geopandas.read_file(
            os.path.join(this_directory, "data/eberly_bounding_circles.gpkg")
        )
        self.circle_radii = circles.radius.iloc[0]
        self.circle_verts = np.column_stack(
            (circles.geometry.x.values, circles.geometry.y.values)
        )

        self.autoalpha = geopandas.read_file(
            os.path.join(this_directory, "data/alpha_auto.gpkg")
        ).geometry[0]

    def test_alpha_shapes(self):
        new_a05 = alpha_shape(self.vertices, 0.05).to_numpy().item()
        new_a10 = alpha_shape(self.vertices, 0.10).to_numpy().item()
        new_a2 = alpha_shape(self.vertices, 0.2).to_numpy().item()
        new_a25 = alpha_shape(self.vertices, 0.25).to_numpy().item()

        assert new_a05.equals(self.a05)
        assert new_a10.equals(self.a10)
        assert new_a2.equals(self.a2)
        assert new_a25.equals(self.a25)

    def test_auto(self):
        auto_alpha = alpha_shape_auto(self.vertices, 5)

        assert self.autoalpha.equals(auto_alpha)

    def test_small_n(self):
        new_singleton = alpha_shape(self.vertices[0].reshape(1, -1), 0.5)
        assert isinstance(new_singleton, geometry.Polygon)
        new_duo = alpha_shape(self.vertices[:1], 0.5)
        assert isinstance(new_duo, geometry.Polygon)
        new_triple = alpha_shape(self.vertices[:2], 0.5)
        assert isinstance(new_triple, geometry.Polygon)
        new_triple = alpha_shape_auto(
            self.vertices[0].reshape(1, -1), return_circles=True
        )
        assert isinstance(new_triple[0], geometry.Polygon)
        new_triple = alpha_shape_auto(self.vertices[:1], return_circles=True)
        assert isinstance(new_triple[0], geometry.Polygon)
        new_triple = alpha_shape_auto(self.vertices[:2], return_circles=True)
        assert isinstance(new_triple[0], geometry.Polygon)

    def test_circles(self):
        ashape, radius, centers = alpha_shape_auto(self.vertices, return_circles=True)
        np.testing.assert_allclose(radius, self.circle_radii)
        np.testing.assert_allclose(centers, self.circle_verts)

    def test_holes(self):
        np.random.seed(seed=100)
        points = np.random.rand(1000, 2) * 100
        inv_alpha = 3.5
        geoms = alpha_shape(points, 1 / inv_alpha)
        assert len(geoms) == 1
        holes = geopandas.GeoSeries(geoms.interiors.explode()).reset_index(drop=True)
        assert len(holes) == 30
        # No holes are within the shape (shape has holes already)
        result = geoms.sindex.query(holes.centroid, predicate="within")

        assert result.shape == (2, 0)
        # All holes are within the exterior
        shell = geopandas.GeoSeries(geoms.exterior.apply(geometry.Polygon))
        within, outside = shell.sindex.query(holes.centroid, predicate="within")

        assert (outside == 0).all()
        np.testing.assert_array_equal(within, np.arange(30))

    def test_qhull_options_ill_conditioned(self):
        import pytest
        from scipy.spatial import QhullError

        collinear = np.column_stack(
            (np.arange(6, dtype=float), np.arange(6, dtype=float))
        )
        coincident = np.zeros((6, 2))
        two_coincident = np.vstack((np.zeros((3, 2)), np.ones((3, 2))))
        col_and_coi = np.vstack((collinear, coincident))
        nearly_collinear = np.array(
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [1.5, 1e-17]]
        )

        for pts in (
            collinear,
            coincident,
            two_coincident,
            col_and_coi,
            nearly_collinear,
        ):
            with pytest.raises(QhullError):
                alpha_shape_auto(pts)
            poly = alpha_shape_auto(pts, qhull_options="QJ")
            assert isinstance(poly, geometry.Polygon)
            assert poly.is_empty
            poly_r, radius, circles = alpha_shape_auto(
                pts, return_circles=True, qhull_options="QJ"
            )
            assert isinstance(poly_r, geometry.Polygon)
            assert radius == 0
            assert circles == []

            shapes = alpha_shape(pts, 0.5, qhull_options="QJ")
            assert len(shapes) == 0

        # Non-degenerate points mixed with coincident duplicates produce a valid hull
        good = np.array([[0.2, 0.8], [0.8, 0.2], [0.9, 0.9], [0.1, 0.3], [0.5, 0.6]])
        mixed = np.vstack((coincident, good))
        mixed_poly = alpha_shape_auto(mixed, qhull_options="QJ")
        assert isinstance(mixed_poly, geometry.Polygon)
        assert not mixed_poly.is_empty
        mixed_shapes = alpha_shape(mixed, 0.1, qhull_options="QJ")
        assert len(mixed_shapes) >= 1
