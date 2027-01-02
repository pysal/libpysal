.. _api_ref:

libpysal API reference
======================

Spatial Graph
-------------

Modern implementation of spatial graphs encoding spatial weights matrices.

.. autosummary::
   :toctree: generated/

   libpysal.graph.Graph
   libpysal.graph.GraphSummary
   libpysal.graph.read_parquet
   libpysal.graph.read_gal
   libpysal.graph.read_gwt

Spatial Weights
---------------

Legacy implementation of spatial weights matrices. For users interested in migration from
using :class:`~libpysal.weights.W` to the new :class:`~libpysal.graph.Graph` class, see the
:doc:`migration guide <user-guide/graph/w_g_migration>`. For developers interested in the technical
details, see :doc:`W and Graph Components <user-guide/graph/migration>`.

.. autosummary::
   :toctree: generated/

   libpysal.weights.W

Distance Weights
++++++++++++++++
.. autosummary::
   :toctree: generated/

   libpysal.weights.DistanceBand
   libpysal.weights.Kernel
   libpysal.weights.KNN
   libpysal.weights.Gabriel
   libpysal.weights.Delaunay
   libpysal.weights.Relative_Neighborhood

Contiguity Weights
++++++++++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.weights.Queen
   libpysal.weights.Rook
   libpysal.weights.Voronoi

spint Weights
+++++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.weights.WSP
   libpysal.weights.netW
   libpysal.weights.mat2L
   libpysal.weights.ODW
   libpysal.weights.vecW

Weights tools to interface with rasters
+++++++++++++++++++++++++++++++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.weights.da2W
   libpysal.weights.da2WSP
   libpysal.weights.w2da
   libpysal.weights.wsp2da
   libpysal.weights.testDataArray

Weights Util Classes and Functions
++++++++++++++++++++++++++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.weights.block_weights
   libpysal.weights.lat2W
   libpysal.weights.comb
   libpysal.weights.order
   libpysal.weights.higher_order
   libpysal.weights.shimbel
   libpysal.weights.remap_ids
   libpysal.weights.full2W
   libpysal.weights.full
   libpysal.weights.WSP2W
   libpysal.weights.get_ids
   libpysal.weights.get_points_array_from_shapefile
   libpysal.weights.fill_diagonal

Weights user Classes and Functions
++++++++++++++++++++++++++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.weights.min_threshold_distance
   libpysal.weights.lat2SW
   libpysal.weights.w_local_cluster
   libpysal.weights.higher_order_sp
   libpysal.weights.hexLat2W
   libpysal.weights.attach_islands
   libpysal.weights.nonplanar_neighbors
   libpysal.weights.fuzzy_contiguity
   libpysal.weights.min_threshold_dist_from_shapefile
   libpysal.weights.build_lattice_shapefile
   libpysal.weights.spw_from_gal
   libpysal.weights.neighbor_equality


Set Theoretic Weights
+++++++++++++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.weights.w_union
   libpysal.weights.w_intersection
   libpysal.weights.w_difference
   libpysal.weights.w_symmetric_difference
   libpysal.weights.w_subset
   libpysal.weights.w_clip


Spatial Lag
+++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.weights.lag_spatial
   libpysal.weights.lag_categorical


cg: Computational Geometry
--------------------------

alpha_shapes
++++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.cg.alpha_shape
   libpysal.cg.alpha_shape_auto

voronoi
+++++++

.. autosummary::
   :toctree: generated/

   libpysal.cg.voronoi_frames
   libpysal.cg.voronoi_skeleton
   libpysal.cg.snap_to_targets


sphere
++++++

.. autosummary::
   :toctree: generated/

   libpysal.cg.RADIUS_EARTH_KM
   libpysal.cg.RADIUS_EARTH_MILES
   libpysal.cg.arcdist
   libpysal.cg.arcdist2linear
   libpysal.cg.brute_knn
   libpysal.cg.fast_knn
   libpysal.cg.fast_threshold
   libpysal.cg.linear2arcdist
   libpysal.cg.toLngLat
   libpysal.cg.toXYZ
   libpysal.cg.lonlat
   libpysal.cg.harcdist
   libpysal.cg.geointerpolate
   libpysal.cg.geogrid

shapes
++++++

.. autosummary::
   :toctree: generated/

   libpysal.cg.Point
   libpysal.cg.LineSegment
   libpysal.cg.Line
   libpysal.cg.Ray
   libpysal.cg.Chain
   libpysal.cg.Polygon
   libpysal.cg.Rectangle
   libpysal.cg.asShape

standalone
++++++++++

.. autosummary::
   :toctree: generated/

   libpysal.cg.bbcommon
   libpysal.cg.get_bounding_box
   libpysal.cg.get_angle_between
   libpysal.cg.is_collinear
   libpysal.cg.get_segments_intersect
   libpysal.cg.get_segment_point_intersect
   libpysal.cg.get_polygon_point_intersect
   libpysal.cg.get_rectangle_point_intersect
   libpysal.cg.get_ray_segment_intersect
   libpysal.cg.get_rectangle_rectangle_intersection
   libpysal.cg.get_polygon_point_dist
   libpysal.cg.get_points_dist
   libpysal.cg.get_segment_point_dist
   libpysal.cg.get_point_at_angle_and_dist
   libpysal.cg.convex_hull
   libpysal.cg.is_clockwise
   libpysal.cg.point_touches_rectangle
   libpysal.cg.get_shared_segments
   libpysal.cg.distance_matrix


locators
++++++++

.. autosummary::
   :toctree: generated/

   libpysal.cg.Grid
   libpysal.cg.PointLocator
   libpysal.cg.PolygonLocator


kdtree
++++++

.. autosummary::
   :toctree: generated/

   libpysal.cg.KDTree


io
--

.. autosummary::
   :toctree: generated/

   libpysal.io.open
   libpysal.io.fileio.FileIO


kernels
-------


.. autosummary::
   :toctree: generated/

   libpysal.kernels.kernel



examples
--------


.. autosummary::
   :toctree: generated/

   libpysal.examples.available
   libpysal.examples.explain
   libpysal.examples.get_path
