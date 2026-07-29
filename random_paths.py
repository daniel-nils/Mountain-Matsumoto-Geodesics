# -*- coding: utf-8 -*-

from itertools import combinations
import time

import numpy as np

from paths_core import (
    DOWNHILL_COLOR,
    EUCLIDEAN_COLOR,
    GRAPH_HOPS,
    UPHILL_COLOR,
    add_numbered_markers,
    add_path_line,
    altitude_order,
    build_mesh_graph,
    graph_edges,
    euclidean_metric,
    load_mesh,
    matsumoto_metric,
    mesh_scene,
    random_vertex_indices,
    solve_and_print_jobs,
)


N_RANDOM_POINTS = 10
RANDOM_SEED = 36
OMEGA = np.array([0.0, 0.0, 0.5])
Z_SCALE = 1

SHOW_POINT_LABELS = True
SHOW_UPHILL_PATHS = False      # Violet: point bas -> point haut
SHOW_DOWNHILL_PATHS = False    # Rose: point haut -> point bas
SHOW_EUCLIDEAN_PATHS = True   # Bleu: premier point -> second point


def main():
    print("CHEMINS ENTRE POINTS ALEATOIRES")
    mesh = load_mesh(Z_SCALE)
    vertices = mesh.vertices
    point_indices = random_vertex_indices(vertices, N_RANDOM_POINTS, RANDOM_SEED)

    for label, idx in enumerate(point_indices, 1):
        print(f"Point {label} idx={idx}: {vertices[idx]}")

    pairs = list(combinations(point_indices, 2))
    matsumoto_jobs = []
    euclidean_jobs = []
    for a_idx, b_idx in pairs:
        low_idx, high_idx = altitude_order(vertices, int(a_idx), int(b_idx))
        pair_name = f"{int(a_idx)} <-> {int(b_idx)}"
        if SHOW_UPHILL_PATHS:
            matsumoto_jobs.append((f"Montee Matsumoto {pair_name}", low_idx, high_idx, UPHILL_COLOR, matsumoto_metric, OMEGA))
        if SHOW_DOWNHILL_PATHS:
            matsumoto_jobs.append((f"Descente Matsumoto {pair_name}", high_idx, low_idx, DOWNHILL_COLOR, matsumoto_metric, OMEGA))
        if SHOW_EUCLIDEAN_PATHS:
            euclidean_jobs.append((f"Euclidien {pair_name}", int(a_idx), int(b_idx), EUCLIDEAN_COLOR, euclidean_metric, None))

    paths = []
    edges = graph_edges(mesh, GRAPH_HOPS)
    if matsumoto_jobs:
        t0 = time.time()
        G_matsumoto = build_mesh_graph(vertices, edges, matsumoto_metric, OMEGA)
        paths += solve_and_print_jobs(G_matsumoto, matsumoto_jobs, vertices, print=False)

    if euclidean_jobs:
        t0 = time.time()
        G_euclidean = build_mesh_graph(vertices, edges, euclidean_metric)
        paths += solve_and_print_jobs(G_euclidean, euclidean_jobs, vertices, print=False)

    scene = mesh_scene(mesh)
    add_numbered_markers(scene, vertices, point_indices, show_labels=SHOW_POINT_LABELS)
    for path, color in paths:
        if path is not None and len(path) > 1:
            add_path_line(scene, vertices[path], color)
    scene.show()

if __name__ == "__main__":
    main()
