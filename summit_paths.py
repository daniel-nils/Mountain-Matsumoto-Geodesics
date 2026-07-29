# -*- coding: utf-8 -*-

import time

import numpy as np

from paths_core import (
    DOWNHILL_COLOR,
    EUCLIDEAN_COLOR,
    UPHILL_COLOR,
    GRAPH_HOPS,
    add_numbered_markers,
    add_path_line,
    add_point_marker,
    build_mesh_graph,
    euclidean_metric,
    graph_edges,
    find_summit_and_bases,
    load_mesh,
    matsumoto_metric,
    mesh_scene,
    solve_and_print_jobs,
)


OMEGA = np.array([0.0, 0.0, 0.5])
N_BASE = 6
BASE_SELECTION_SEED = 48
Z_SCALE = 2

SHOW_BASE_LABELS = True
SHOW_DESCENT_PATHS = True    # Rose: Matsumoto sommet -> base
SHOW_ASCENT_PATHS = True      # Violet: Matsumoto base -> sommet
SHOW_EUCLIDEAN_PATHS = True   # Bleu: Euclidien sommet -> base


def main():
    print("CHEMINS SOMMET <-> BASES")
    mesh = load_mesh(Z_SCALE)
    vertices = mesh.vertices
    summit_idx, base_indices = find_summit_and_bases(vertices, N_BASE, BASE_SELECTION_SEED)

    print(f"Sommet idx={summit_idx}: {vertices[summit_idx]}")
    print(f"Seed bases: {BASE_SELECTION_SEED}")
    for i, idx in enumerate(base_indices, 1):
        print(f"Base {i} idx={idx}: {vertices[idx]}")

    G_matsumoto = None
    G_euclidean = None
    edges = graph_edges(mesh, GRAPH_HOPS)
    if SHOW_DESCENT_PATHS or SHOW_ASCENT_PATHS:
        t0 = time.time()
        G_matsumoto = build_mesh_graph(vertices, edges, matsumoto_metric, OMEGA)
        print(f"Graphe Matsumoto: {G_matsumoto.nnz} arcs ({time.time() - t0:.2f}s)")
    if SHOW_EUCLIDEAN_PATHS:
        t0 = time.time()
        G_euclidean = build_mesh_graph(vertices, edges, euclidean_metric)
        print(f"Graphe euclidien: {G_euclidean.nnz} arcs ({time.time() - t0:.2f}s)")

    matsumoto_jobs = []
    euclidean_jobs = []
    for base_idx in base_indices:
        if SHOW_DESCENT_PATHS:
            matsumoto_jobs.append(("Descente Matsumoto", summit_idx, base_idx, DOWNHILL_COLOR, matsumoto_metric, OMEGA))
        if SHOW_ASCENT_PATHS:
            matsumoto_jobs.append(("Montee Matsumoto", base_idx, summit_idx, UPHILL_COLOR, matsumoto_metric, OMEGA))
        if SHOW_EUCLIDEAN_PATHS:
            euclidean_jobs.append(("Euclidien", summit_idx, base_idx, EUCLIDEAN_COLOR, euclidean_metric, None))

    paths = []
    paths += solve_and_print_jobs(G_matsumoto, matsumoto_jobs, vertices, print=False)
    paths += solve_and_print_jobs(G_euclidean, euclidean_jobs, vertices, print=False)

    scene = mesh_scene(mesh)
    add_numbered_markers(scene, vertices, base_indices, show_labels=SHOW_BASE_LABELS)
    add_point_marker(scene, vertices, summit_idx)
    for path, color in paths:
        if path is not None and len(path) > 1:
            add_path_line(scene, vertices[path], color)
    scene.show()


if __name__ == "__main__":
    main()
