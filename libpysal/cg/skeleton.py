"""
Voronoi skeletonization of linear geometries.

Ported from ``neatnet`` (https://github.com/uscuni/neatnet), which is distributed
under the BSD 3-Clause License, Copyright (c) 2024, Research Team on Urban Structure.
"""

import warnings

import geopandas as gpd
import numpy as np
import shapely
from scipy import spatial

__all__ = ["voronoi_skeleton", "snap_to_targets"]


def voronoi_skeleton(
    lines: list | np.ndarray | gpd.GeoSeries | gpd.GeoDataFrame,
    poly: shapely.Polygon | None = None,
    snap_to: gpd.GeoSeries | gpd.GeoDataFrame | list | np.ndarray | bool | None = None,
    max_segment_length: float = 1,
    buffer: float | None = None,
    secondary_snap_to: gpd.GeoSeries
    | gpd.GeoDataFrame
    | list
    | np.ndarray
    | None = None,
    clip_limit: float | None = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a skeleton (centerlines) of the space between lines.

    The lines are represented by densely sampled points, from which a Voronoi diagram
    is generated. The skeleton is composed of the Voronoi ridges that separate points
    coming from different lines.

    Parameters
    ----------
    lines : list | numpy.ndarray | GeoSeries | GeoDataFrame
        LineStrings meeting only at their endpoints (if at all). Lines crossing each
        other may lead to unexpected results. The skeleton is empty if there are fewer
        than two lines.
    poly : shapely.Polygon, optional
        Polygon enclosed by ``lines``. If None, the bounding box of ``lines`` is used.
    snap_to : GeoSeries | GeoDataFrame | list | numpy.ndarray | bool, optional
        Geometries that shall be connected to the skeleton. If None, the skeleton is
        connected to the nearest point on the boundary of ``poly``. If False, no
        connection is made. By default None
    max_segment_length : float, optional
        Vertices are added to ``lines`` so that no segment is longer than this value.
        It shall be small relative to both the distance between the lines and the
        length of the shortest line. The resulting skeleton is simplified using
        the same value as a tolerance. By default 1
    buffer : float, optional
        Distance around ``poly`` at which an auxiliary boundary is placed to ensure
        that the Voronoi ridges within ``poly`` are finite. If None,
        ``20 * max_segment_length`` is used.
    secondary_snap_to : GeoSeries | GeoDataFrame | list | numpy.ndarray, optional
        Fall-back geometries that shall be connected to the skeleton when it is composed
        of multiple components and a component cannot be connected to ``snap_to``.
    clip_limit : float, optional
        The skeleton is clipped by ``poly`` with a negative buffer to leave a space for
        proper connections between the skeleton and the points on the boundary of
        ``poly``. The buffer distance is either ``clip_limit`` or 40% of the radius
        of the maximum inscribed circle of ``poly``, whichever is smaller. If None,
        no negative buffer is applied and the skeleton is clipped by ``poly``
        itself. By default 2

    Returns
    -------
    edgelines : numpy.ndarray
        LineStrings composing the skeleton, including the connections to the snapping
        targets, which are kept as individual LineStrings.
    splitters : numpy.ndarray
        Points at which the skeleton is connected to the snapping targets (or to the
        boundary of ``poly``).

    See Also
    --------
    libpysal.cg.snap_to_targets
    libpysal.cg.voronoi_frames

    Examples
    --------
    >>> import shapely
    >>> from libpysal.cg import voronoi_skeleton

    Get a centerline of two parallel lines.

    >>> lines = [
    ...     shapely.LineString([(0, 0), (100, 0)]),
    ...     shapely.LineString([(0, 10), (100, 10)]),
    ... ]
    >>> edgelines, _ = voronoi_skeleton(lines, snap_to=False)
    >>> edgelines
    array([<LINESTRING (2 5, 98 5)>], dtype=object)
    """
    if isinstance(lines, gpd.GeoSeries | gpd.GeoDataFrame):
        if lines.crs and lines.crs.is_geographic:
            raise ValueError(
                "Geometry is in a geographic CRS. "
                "Use 'GeoSeries.to_crs()' to re-project geometries to a "
                "projected CRS before using voronoi_skeleton."
            )
        lines = lines.geometry
    # empty lines cannot contribute but would affect the treatment of shared nodes
    lines = [line for line in lines if line is not None and not line.is_empty]

    if max_segment_length <= 0:
        raise ValueError("'max_segment_length' must be greater than 0.")

    # a skeleton is a line between lines, there is none if there are not at least two
    if len(lines) < 2:
        return np.array([], dtype=object), np.array([], dtype=object)

    if poly is None:
        poly = shapely.box(*shapely.total_bounds(lines))
    if not poly.area > 0:
        raise ValueError("There is no space between lines to generate a skeleton in.")

    if buffer is None:
        buffer = max_segment_length * 20

    # get an additional line around the lines to avoid infinity issues with Voronoi
    boundary_id = len(lines)
    extended_lines = lines + [poly.buffer(buffer).boundary]

    # interpolate lines to represent them as points for Voronoi
    points, ids = shapely.get_coordinates(
        shapely.segmentize(extended_lines, max_segment_length), return_index=True
    )

    # remove all occurrences of duplicated coordinates (i.e. shared nodes)
    _, inverse, count = np.unique(
        points, axis=0, return_inverse=True, return_counts=True
    )
    is_unique = count[inverse.reshape(-1)] == 1
    n_ignored = len(np.setdiff1d(ids, ids[is_unique]))
    if n_ignored > 0:
        warnings.warn(
            f"{n_ignored} line(s) do not contribute to the skeleton as all of their "
            "points are shared with other lines. Consider using a smaller "
            "'max_segment_length'.",
            UserWarning,
            stacklevel=2,
        )
    points = points[is_unique]
    ids = ids[is_unique]

    # generate Voronoi diagram and link its ridges to the original lines
    voronoi_diagram = spatial.Voronoi(points)
    mapped = np.sort(ids[voronoi_diagram.ridge_points], axis=1)
    ridge_vertices = np.array(voronoi_diagram.ridge_vertices)

    # keep only finite ridges between two different input lines
    keep = (
        (mapped[:, 0] != mapped[:, 1])
        & (mapped[:, 1] != boundary_id)
        & (ridge_vertices != -1).all(axis=1)
    )
    mapped = mapped[keep]
    ridge_vertices = ridge_vertices[keep]

    # determine the negative buffer distance to avoid overclipping of narrow polygons
    # this can still result in some missing links, but only in rare cases
    if clip_limit is None:
        limit = poly
    else:
        inradius = shapely.ops.polylabel(poly).distance(poly.boundary)
        limit = poly.buffer(-min(clip_limit, inradius * 0.4))

    # iterate over pairs of lines and generate the line in between
    edgelines = []
    for a, b in np.unique(mapped, axis=0):
        vertices = ridge_vertices[(mapped[:, 0] == a) & (mapped[:, 1] == b)]
        edgeline = shapely.line_merge(
            shapely.multilinestrings(voronoi_diagram.vertices[vertices])
        )
        edgeline = _clip(edgeline, limit)

        # if lines share a node, add the shortest line from the edgeline to the shared
        # node and combine it with the edgeline. Avoid an inner loop in more complex
        # input that would create connection across
        shared = lines[b].intersection(lines[a])
        if not shared.is_empty and not (
            shared.geom_type == "MultiPoint"
            and len(shared.geoms) == 2
            and len(lines) != 2
        ):
            # we need union of edgeline and shortest because snap is buggy in GEOS
            # and line_merge as well. This results in a MultiLineString but we can
            # deal with those later. For now, we just need this extended edgeline to
            # be a single geometry to ensure the component discovery below works as
            # intended. get_parts is needed as two lines may intersect on both ends,
            # hence both need to be extended
            edgeline = shapely.union(
                edgeline,
                shapely.union_all(
                    shapely.shortest_line(shapely.get_parts(shared), edgeline.boundary)
                ),
            )
        if not edgeline.is_empty:
            edgelines.append(edgeline)

    if not edgelines:
        return np.array([], dtype=object), np.array([], dtype=object)

    splitters = []
    if snap_to is None:
        # if there is no explicit snapping target, snap to the boundary of the polygon
        # via the shortest line. That is by definition always within the polygon
        connection = shapely.shortest_line(
            shapely.union_all(edgelines).boundary, poly.boundary
        )
        # there is nothing to connect if the skeleton is a closed loop
        if connection is not None:
            edgelines.append(connection)
            splitters.append(shapely.get_point(connection, -1))
    elif snap_to is not False:
        additions, splitters = snap_to_targets(
            edgelines, poly, snap_to, secondary_snap_to
        )
        edgelines.extend(additions)

    # simplify to avoid unnecessary point density and some wobbliness
    edgelines = shapely.simplify(edgelines, max_segment_length)
    edgelines = shapely.line_merge(edgelines[shapely.length(edgelines) > 0])

    return shapely.get_parts(edgelines), np.array(splitters, dtype=object)


def snap_to_targets(
    edgelines: list | np.ndarray | gpd.GeoSeries,
    poly: shapely.Polygon,
    snap_to: gpd.GeoSeries | gpd.GeoDataFrame | list | np.ndarray,
    secondary_snap_to: gpd.GeoSeries
    | gpd.GeoDataFrame
    | list
    | np.ndarray
    | None = None,
) -> tuple[list[shapely.LineString], list[shapely.Point]]:
    """
    Connect endpoints of a skeleton to target geometries.

    If the skeleton forms a single connected component, the component is connected to
    each geometry in ``snap_to``. If there are multiple components, each that is not yet
    connected is linked to the nearest geometry in ``snap_to``. Connections are made via
    the shortest line and those to ``snap_to`` need to be within ``poly``.

    Parameters
    ----------
    edgelines : list | numpy.ndarray | GeoSeries
        LineStrings composing the skeleton.
    poly : shapely.Polygon
        Polygon the skeleton belongs to.
    snap_to : GeoSeries | GeoDataFrame | list | numpy.ndarray
        Geometries that shall be connected to the skeleton.
    secondary_snap_to : GeoSeries | GeoDataFrame | list | numpy.ndarray, optional
        Fall-back geometries used when there are multiple components and the
        connection to ``snap_to`` would lead outside of ``poly``.

    Returns
    -------
    additions : list[shapely.LineString]
        Connections between the skeleton and the targets.
    splitters : list[shapely.Point]
        Endpoints of ``additions`` on the targets.

    See Also
    --------
    libpysal.cg.voronoi_skeleton
    """
    snap_to = _to_array(snap_to)
    components, counts = _get_components(_to_array(edgelines))

    connections = []
    if len(components) > 1:
        primary = shapely.union_all(snap_to)
        secondary = (
            None
            if secondary_snap_to is None
            else shapely.union_all(_to_array(secondary_snap_to))
        )
        for component, count in zip(components, counts, strict=True):
            # if a component does not intersect the boundary, it needs to be snapped.
            # If it does but has only one part, this part intersects only on one side
            # and needs to be snapped on the other side as well
            if (
                component.intersects(poly.boundary)
                and count > 1
                and component.intersects(primary)
            ):
                continue

            # use boundary to snap to endpoints of edgelines only
            connection = shapely.shortest_line(component.boundary, primary)
            if not _is_within(connection, poly):
                connection = shapely.shortest_line(component.boundary, secondary)
            connections.append(connection)
    else:
        for target in snap_to:
            connection = shapely.shortest_line(components[0].boundary, target)
            if _is_within(connection, poly):
                connections.append(connection)
            else:
                warnings.warn(
                    "Could not create a connection as it would lead outside "
                    "of the polygon.",
                    UserWarning,
                    stacklevel=2,
                )

    # the shortest line is None if there is no endpoint or no target to connect
    additions = [line for line in connections if line is not None]
    splitters = [shapely.get_point(line, -1) for line in additions]
    return additions, splitters


def _to_array(geometry):
    """Get an array of geometries from any supported input."""
    if isinstance(geometry, gpd.GeoSeries | gpd.GeoDataFrame):
        return geometry.geometry.to_numpy()
    return np.asarray(geometry, dtype=object)


def _is_within(line, poly, atol=1e-4):
    """Check if at most ``atol`` of the length of the line is outside of the polygon."""
    if shapely.within(line, poly):
        return True
    outside = shapely.length(line) - shapely.length(shapely.intersection(line, poly))
    return bool(np.abs(outside) <= atol)


def _clip(edgeline, limit):
    """Clip each part of the edgeline, keeping only the longest piece of each."""
    if edgeline.within(limit):
        return edgeline

    parts = []
    for part in shapely.get_parts(edgeline):
        pieces = shapely.get_parts(shapely.intersection(part, limit))
        # clipping can result in additional sliver pieces
        if len(pieces) > 0:
            parts.append(pieces[np.argmax(shapely.length(pieces))])
    parts = [part for part in parts if part.geom_type == "LineString"]

    return parts[0] if len(parts) == 1 else shapely.MultiLineString(parts)


def _get_components(edgelines):
    """Merge edgelines to connected components and get the number of lines in each."""
    # avoid circular import
    from ..graph import Graph

    lines = gpd.GeoSeries(edgelines)
    labels = Graph.build_contiguity(lines, rook=False).component_labels
    grouped = lines.groupby(labels.to_numpy())
    return (
        [shapely.union_all(group.to_numpy()) for _, group in grouped],
        grouped.size().to_list(),
    )
