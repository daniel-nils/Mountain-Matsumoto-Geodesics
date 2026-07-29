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
    altitude_order,
    build_mesh_graph,
    check_index,
    euclidean_metric,
    graph_edges,
    load_mesh,
    matsumoto_metric,
    mesh_scene,
    solve_and_print_jobs,
)


POINT_A_IDX = 35700
POINT_B_IDX = 58712
OMEGA = np.array([0.0, 0.0, 1])
Z_SCALE = 2

SHOW_POINT_LABELS = False
SHOW_UPHILL_PATH = True      # Rouge: point bas -> point haut
SHOW_DOWNHILL_PATH = True    # Vert: point haut -> point bas
SHOW_EUCLIDEAN_PATH = True   # Bleu

# Idx de bases intéressantes: 121471 [-0.48225802 -0.4394274  -0.05458197], 
# 691 [ 0.50132626  0.49083572 -0.02473197], 63024 [-0.07600727  0.01809282  0.32491803] 
# 130191 [-0.46210862 -0.50746662 -0.08197596], 66840 [-0.43915715 -0.01272467  0.02582404]


def main():
    print("CHEMINS ENTRE DEUX POINTS")
    mesh = load_mesh(Z_SCALE)
    vertices = mesh.vertices
    check_index(POINT_A_IDX, len(vertices), "POINT_A_IDX")
    check_index(POINT_B_IDX, len(vertices), "POINT_B_IDX")

    low_idx, high_idx = altitude_order(vertices, POINT_A_IDX, POINT_B_IDX)
    print(f"A idx={POINT_A_IDX}: {vertices[POINT_A_IDX]}")
    print(f"B idx={POINT_B_IDX}: {vertices[POINT_B_IDX]}")
    print(f"Montee: {low_idx} -> {high_idx}")
    print(f"Descente: {high_idx} -> {low_idx}")

    paths = []
    matsumoto_jobs = []
    edges = graph_edges(mesh, GRAPH_HOPS)
    if SHOW_UPHILL_PATH:
        matsumoto_jobs.append(("Montee Matsumoto", low_idx, high_idx, UPHILL_COLOR))
    if SHOW_DOWNHILL_PATH:
        matsumoto_jobs.append(("Descente Matsumoto", high_idx, low_idx, DOWNHILL_COLOR))

    if matsumoto_jobs:
        t0 = time.time()
        G_matsumoto = build_mesh_graph(vertices, edges, matsumoto_metric, OMEGA)
        jobs = [(name, start, end, color, matsumoto_metric, OMEGA) for name, start, end, color in matsumoto_jobs]
        paths += solve_and_print_jobs(G_matsumoto, jobs, vertices, print=False)

    if SHOW_EUCLIDEAN_PATH:
        t0 = time.time()
        G_euclidean = build_mesh_graph(vertices, edges, euclidean_metric)
        job = ("Euclidien A -> B", POINT_A_IDX, POINT_B_IDX, EUCLIDEAN_COLOR, euclidean_metric, None)
        paths += solve_and_print_jobs(G_euclidean, [job], vertices, print=False)

    scene = mesh_scene(mesh)
    add_numbered_markers(scene, vertices, np.array([POINT_A_IDX, POINT_B_IDX]), show_labels=SHOW_POINT_LABELS)
    for path, color in paths:
        if path is not None and len(path) > 1:
            add_path_line(scene, vertices[path], color)
    scene.show()


if __name__ == "__main__":
    main()
