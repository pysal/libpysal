import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely

from ..skeleton import _clip, _is_within, snap_to_targets, voronoi_skeleton


def assert_same_geometries(observed, expected, tolerance=1e-6):
    """Compare geometries, ignoring their order, direction and redundant vertices.

    Collinear vertices are removed as their presence depends on the version of GEOS.
    Since 3.15, union merges lines, allowing simplify to drop the vertex between them.
    """
    assert len(observed) == len(expected)
    unmatched = list(shapely.normalize(shapely.simplify(expected, tolerance)))
    for geom in shapely.normalize(shapely.simplify(observed, tolerance)):
        match = [i for i, e in enumerate(unmatched) if geom.equals_exact(e, tolerance)]
        assert match, f"Unexpected geometry: {geom}"
        unmatched.pop(match[0])


class TestVoronoiSkeleton:
    def setup_method(self):
        self.square = [
            shapely.LineString([(0, 0), (100, 0)]),
            shapely.LineString([(100, 0), (100, 100)]),
            shapely.LineString([(0, 0), (0, 100)]),
            shapely.LineString([(0, 100), (100, 100)]),
        ]
        self.square_poly = shapely.box(0, 0, 100, 100)
        self.square_corners = shapely.points([(100, 0), (0, 0), (0, 100), (100, 100)])
        self.square_skeleton = [
            shapely.LineString([(100, 0), (98, 2), (50, 50)]),
            shapely.LineString([(0, 0), (2, 2), (50, 50)]),
            shapely.LineString([(100, 100), (98, 98), (50, 50)]),
            shapely.LineString([(0, 100), (2, 98), (50, 50)]),
        ]
        self.parallel = [
            shapely.LineString([(0, 0), (100, 0)]),
            shapely.LineString([(0, 10), (100, 10)]),
        ]

    @pytest.mark.parametrize(
        "lines_type",
        [list, np.array, gpd.GeoSeries, lambda x: gpd.GeoDataFrame(geometry=x)],
        ids=["list", "array", "GeoSeries", "GeoDataFrame"],
    )
    @pytest.mark.parametrize("as_poly", [True, False])
    @pytest.mark.parametrize("buffer", [None, 0.1, 5])
    def test_square(self, lines_type, as_poly, buffer):
        edgelines, splitters = voronoi_skeleton(
            lines_type(self.square),
            poly=self.square_poly if as_poly else None,
            buffer=buffer,
        )
        assert isinstance(edgelines, np.ndarray)
        assert isinstance(splitters, np.ndarray)
        assert_same_geometries(edgelines, self.square_skeleton)
        assert_same_geometries(splitters, [shapely.Point(0, 0)])

    @pytest.mark.parametrize(
        "snap_type",
        [list, np.array, gpd.GeoSeries, lambda x: gpd.GeoDataFrame(geometry=x)],
        ids=["list", "array", "GeoSeries", "GeoDataFrame"],
    )
    def test_square_snap_to(self, snap_type):
        edgelines, splitters = voronoi_skeleton(
            self.square, poly=self.square_poly, snap_to=snap_type(self.square_corners)
        )
        assert_same_geometries(edgelines, self.square_skeleton)
        assert_same_geometries(splitters, self.square_corners)

    def test_non_default_index(self):
        lines = gpd.GeoSeries(self.square, index=list("dbca"), crs="EPSG:3857")
        edgelines, _ = voronoi_skeleton(lines)
        assert_same_geometries(edgelines, self.square_skeleton)

    def test_parallel(self):
        # connected to the boundary on one side only
        edgelines, splitters = voronoi_skeleton(self.parallel)
        assert len(splitters) == 1
        end = splitters[0].x
        assert end in (0, 100)
        assert_same_geometries(
            edgelines,
            [
                shapely.LineString([(2, 5), (98, 5)]),
                shapely.LineString([(abs(end - 2), 5), (end, 5)]),
            ],
        )

    def test_snap_to_false(self):
        edgelines, splitters = voronoi_skeleton(self.parallel, snap_to=False)
        assert_same_geometries(edgelines, [shapely.LineString([(2, 5), (98, 5)])])
        assert splitters.shape == (0,)

    def test_snap_to_both_ends(self):
        targets = shapely.points([(0, 5), (100, 5)])
        edgelines, splitters = voronoi_skeleton(self.parallel, snap_to=targets)
        assert_same_geometries(
            edgelines,
            shapely.linestrings(
                [[(2, 5), (98, 5)], [(0, 5), (2, 5)], [(98, 5), (100, 5)]]
            ),
        )
        assert_same_geometries(splitters, targets)

    @pytest.mark.parametrize(
        "clip_limit,offset",
        # 40% of the inscribed circle radius (5) is the maximum
        [(0.5, 0.5), (2, 2), (50, 2), (0, 0), (None, 0)],
    )
    def test_clip_limit(self, clip_limit, offset):
        edgelines, _ = voronoi_skeleton(
            self.parallel, snap_to=False, clip_limit=clip_limit
        )
        assert_same_geometries(
            edgelines, [shapely.LineString([(offset, 5), (100 - offset, 5)])]
        )

    def test_unique_points_are_kept(self):
        # x and y coordinates of the two nodes shared by the outer lines, (0, 0) and
        # (10, 10), combine into (0, 10) and (10, 0), i.e. to vertices that are unique.
        # The middle vertices need to contribute to the diagram.
        lines = [
            shapely.LineString([(0, 0), (0, 10), (10, 10)]),
            shapely.LineString([(0, 0), (10, 0), (10, 10)]),
        ]
        edgelines, _ = voronoi_skeleton(lines, max_segment_length=20, snap_to=False)
        assert_same_geometries(
            edgelines, [shapely.LineString([(0, 0), (2, 2), (8, 8), (10, 10)])]
        )

    def test_multiple_components_snap_to(self):
        # two separate gaps enclosed by a single polygon
        poly = shapely.union_all(
            [
                shapely.box(0, 0, 100, 10),
                shapely.box(0, 50, 100, 60),
                shapely.box(-1, 0, 0, 60),
            ]
        )
        lines = shapely.linestrings(
            [[(0, y), (100, y)] for y in (0, 10, 50, 60)],
        )
        targets = shapely.points([(100, 5), (100, 55)])
        edgelines, splitters = voronoi_skeleton(lines, poly=poly, snap_to=targets)
        assert_same_geometries(splitters, targets)
        skeleton = shapely.union_all(edgelines)
        assert all(skeleton.distance(t) == pytest.approx(0) for t in targets)

    def test_no_skeleton(self):
        # the only ridge between the lines is outside of the polygon
        edgelines, splitters = voronoi_skeleton(
            self.parallel, poly=shapely.box(0, 6, 100, 10)
        )
        assert edgelines.shape == splitters.shape == (0,)

    def test_input_not_modified(self):
        lines = gpd.GeoSeries(self.square)
        original = lines.copy()
        voronoi_skeleton(lines)
        assert lines.geom_equals_exact(original, 0).all()

    def test_geographic_crs(self):
        with pytest.raises(ValueError, match="Geometry is in a geographic CRS"):
            voronoi_skeleton(gpd.GeoSeries(self.square, crs="EPSG:4326"))

    @pytest.mark.parametrize("n", [0, 1])
    @pytest.mark.parametrize("as_poly", [True, False])
    def test_not_enough_lines(self, n, as_poly):
        edgelines, splitters = voronoi_skeleton(
            self.square[:n], poly=self.square_poly if as_poly else None
        )
        assert edgelines.shape == splitters.shape == (0,)

    @pytest.mark.parametrize("empty", [None, shapely.LineString()])
    def test_empty_lines_are_dropped(self, empty):
        # two lines sharing both nodes are connected to them
        lines = [
            shapely.LineString([(0, 0), (0, 10), (10, 10)]),
            shapely.LineString([(0, 0), (10, 0), (10, 10)]),
        ]
        expected, _ = voronoi_skeleton(lines, snap_to=False)
        assert expected[0].length == pytest.approx(np.sqrt(200))
        observed, _ = voronoi_skeleton([empty, *lines], snap_to=False)
        assert_same_geometries(observed, expected)

    def test_ignored_lines_warn(self):
        # the short sides have no vertices other than the shared ones
        lines = shapely.linestrings(
            [
                [(0, 0), (100, 0)],
                [(100, 0), (100, 10)],
                [(100, 10), (0, 10)],
                [(0, 10), (0, 0)],
            ]
        )
        with pytest.warns(UserWarning, match=r"2 line\(s\) do not contribute"):
            voronoi_skeleton(lines, max_segment_length=20)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            voronoi_skeleton(lines, max_segment_length=5)

    @pytest.mark.parametrize("max_segment_length", [0, -1])
    def test_invalid_max_segment_length(self, max_segment_length):
        with pytest.raises(ValueError, match="must be greater than 0"):
            voronoi_skeleton(self.square, max_segment_length=max_segment_length)

    def test_no_space(self):
        lines = shapely.linestrings([[(0, 0), (1, 0)], [(1, 0), (2, 0)]])
        with pytest.raises(ValueError, match="There is no space between lines"):
            voronoi_skeleton(lines)


class TestSnapToTargets:
    def setup_method(self):
        self.poly = shapely.box(0, 0, 100, 10)
        self.connected = shapely.linestrings(
            [[(10, 5), (50, 5)], [(50, 5), (90, 5)]],
        )
        self.disconnected = shapely.linestrings(
            [[(10, 5), (40, 5)], [(60, 5), (90, 5)]],
        )

    def test_single_component(self):
        targets = shapely.points([(0, 5), (100, 5)])
        additions, splitters = snap_to_targets(self.connected, self.poly, targets)
        assert additions == [
            shapely.LineString([(10, 5), (0, 5)]),
            shapely.LineString([(90, 5), (100, 5)]),
        ]
        assert splitters == list(targets)

    def test_single_component_outside(self):
        targets = shapely.points([(0, 5), (120, 5)])
        with pytest.warns(UserWarning, match="Could not create a connection"):
            additions, splitters = snap_to_targets(self.connected, self.poly, targets)
        assert additions == [shapely.LineString([(10, 5), (0, 5)])]
        assert splitters == [targets[0]]

    def test_multiple_components(self):
        # each component is linked to its nearest target only
        targets = shapely.points([(0, 5), (100, 5)])
        additions, splitters = snap_to_targets(self.disconnected, self.poly, targets)
        assert additions == [
            shapely.LineString([(10, 5), (0, 5)]),
            shapely.LineString([(90, 5), (100, 5)]),
        ]
        assert splitters == list(targets)

    def test_connected_component_is_skipped(self):
        # the first component of two lines already reaches the target
        target = shapely.Point(0, 5)
        lines = shapely.linestrings(
            [[(0, 5), (10, 5)], [(10, 5), (40, 5)], [(60, 5), (90, 5)]],
        )
        additions, splitters = snap_to_targets(lines, self.poly, [target])
        assert additions == [shapely.LineString([(60, 5), (0, 5)])]
        assert splitters == [target]

    def test_secondary(self):
        primary = [shapely.Point(0, 5), shapely.Point(105, 5)]
        additions, splitters = snap_to_targets(self.disconnected, self.poly, primary)
        assert splitters == primary[:1]

        secondary = gpd.GeoSeries([shapely.Point(90, 10)])
        additions, splitters = snap_to_targets(
            self.disconnected, self.poly, primary, secondary_snap_to=secondary
        )
        assert additions == [
            shapely.LineString([(10, 5), (0, 5)]),
            shapely.LineString([(90, 5), (90, 10)]),
        ]
        assert splitters == [primary[0], secondary[0]]

    def test_closed_components(self):
        # loops have no endpoints to connect
        rings = [
            shapely.LineString(shapely.box(x, 2, x + 5, 8).exterior) for x in (10, 60)
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = snap_to_targets(rings, self.poly, [shapely.Point(0, 5)])
        assert result == ([], [])


def test_is_within():
    poly = shapely.box(0, 0, 10, 10)
    assert _is_within(shapely.LineString([(1, 1), (9, 9)]), poly)
    assert _is_within(shapely.LineString([(1, 1), (10.00001, 1)]), poly)
    assert not _is_within(shapely.LineString([(1, 1), (11, 1)]), poly)
    assert not _is_within(None, poly)


def test_clip():
    limit = shapely.union_all([shapely.box(0, 0, 10, 10), shapely.box(12, 0, 13, 10)])

    # the shorter piece on the other side of the gap is dropped
    line = shapely.LineString([(1, 5), (20, 5)])
    assert _clip(line, limit) == shapely.LineString([(1, 5), (10, 5)])

    # each part is clipped on its own
    lines = shapely.MultiLineString([[(1, 5), (20, 5)], [(1, 6), (9, 6)]])
    expected = shapely.MultiLineString([[(1, 5), (10, 5)], [(1, 6), (9, 6)]])
    assert _clip(lines, limit) == expected

    assert _clip(shapely.LineString([(20, 5), (30, 5)]), limit).is_empty
