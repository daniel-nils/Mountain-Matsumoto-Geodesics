# Mountain Matsumoto Geodesics

This project visualizes geodesics induced by uniform Matsumoto metrics on realistic mountain meshes, and compares them with Euclidean shortest paths.

## Context

A Matsumoto metric is a Finsler metric, meaning a possibly asymmetric extension of Riemannian metrics. With a uniform upward-pointing vector `omega`, it can be interpreted as a travel cost or travel time along a slope under the effect of gravity.

Theory predicts that Matsumoto-optimal paths tend to favor gentle and regular slopes, even if this means taking small detours compared with the shortest Euclidean path.

The Randers metric, the most common Finsler metric, does not have these properties when it is uniform: its geodesics then coincide with those of the associated Riemannian metric.

`finsler_gaussian_bump_demo.py` was an initial attempt to visualize this difference, but the project now focuses on more realistic meshes.

## Pipeline

The scripts display the selected mesh in 3D with `trimesh`, together with optimal geodesic paths between points.

The graph used to compute geodesic paths with Dijkstra's algorithm is not the original mesh graph. The original graph is too regular and creates artifacts. Instead, the project uses a 3-hop version of this graph. This can sometimes introduce unwanted shortcuts through the mesh, but it produces smoother-looking trajectories. The ideal solution would be a fast-marching-style algorithm, but it would need to be adapted to the Matsumoto metric.

Three path types can be drawn:

- the Matsumoto-optimal path in the uphill direction;
- the Matsumoto-optimal path in the downhill direction;
- the Euclidean shortest path, which does not depend on direction.

Each of these visualizations can be enabled or disabled in the scripts.

## Main Files

`paths_core.py` is the main utility file. It contains the shared functions and global parameters, including:

- the STL file to use;
- the mesh display style;
- path colors;
- graph construction;
- metrics and shortest-path computations.

`random_paths.py` and `summit_paths.py` are mainly used to explore the mesh and find interesting pairs of points.

`random_paths.py` selects several points uniformly at random, then draws paths for every pair.

`summit_paths.py` takes the highest point of the mesh, randomly selects a few points in a low-altitude region of the mesh, called bases here, then draws paths between the summit and these bases. It does not draw paths between bases.

`pair_paths.py` is used to inspect paths between two manually selected points. The two desired vertex identifiers must be set in that file.

The `SHOW_POINT_LABELS` option makes the selected points identifiable in the visualization. Point identifiers are also printed in the logs, so they can be copied into `pair_paths.py` later.

The distinction between uphill and downhill paths is handled automatically in all three scripts: for each pair of points, the higher point is identified from its altitude.

## Data

Data files are stored in the `Data/` directory.

The project currently contains two meshes:

- `Mount Fuji.stl`;
- `Neouvielle.stl`.

For Mount Fuji, a satellite texture is also available and can be applied to the mesh instead of coloring it by altitude. The same logic could be extended to other meshes if compatible textures are available.
