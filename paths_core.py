# -*- coding: utf-8 -*-

import numpy as np
import trimesh
from pathlib import Path
from PIL import Image
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import shortest_path
from trimesh.visual.texture import SimpleMaterial, TextureVisuals

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"
FILENAME = DATA_DIR / "Mount Fuji.stl"
FUJI_TEXTURE_FILE = DATA_DIR / "Mount Fuji map.jpg"
MESH_VISUAL_STYLE = "texture"  # "altitude", "plain", or "texture", for Mount Fuji only
UPHILL_COLOR = (255, 0, 100, 255)
DOWNHILL_COLOR = (255, 255, 0, 255)
EUCLIDEAN_COLOR = (0, 0, 255, 255)
GRAPH_HOPS = 3

def matsumoto_metric(u, omega, eps=1e-9):
    s = np.linalg.norm(u)
    a = float(np.dot(omega, u))
    if s < eps:
        return 0.0
    denom = s - a
    if denom <= eps:
        return 1e12
    return (s * s) / denom


def euclidean_metric(u, omega=None, eps=1e-9):
    return float(np.linalg.norm(u))


def metric_costs(steps, metric_fn, omega=None):
    lengths = np.linalg.norm(steps, axis=1)
    if metric_fn == euclidean_metric:
        return lengths
    if omega is None:
        raise ValueError("omega est requis pour la metrique Matsumoto")

    denom = lengths - (steps @ omega)
    costs = np.divide(
        lengths * lengths,
        denom,
        out=np.full_like(lengths, 1e12, dtype=float),
        where=denom > 1e-9,
    )
    costs[lengths < 1e-9] = 0.0
    return costs


def expanded_topological_edges(edges, n_vertices, hops):
    if hops < 1:
        raise ValueError("hops doit etre >= 1")

    edges = np.asarray(edges, dtype=np.int64)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adjacency = csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n_vertices, n_vertices))
    reach = adjacency.copy()
    power = adjacency.copy()

    for _ in range(2, hops + 1):
        power = power @ adjacency
        power.data[:] = True
        power.setdiag(False)
        power.eliminate_zeros()
        reach = reach + power
        reach.data[:] = True
        reach.setdiag(False)
        reach.eliminate_zeros()

    upper = triu(reach, k=1).tocoo()
    return np.column_stack([upper.row, upper.col])


def graph_edges(mesh, hops=1):
    if hops == 1:
        return mesh.edges_unique
    return expanded_topological_edges(mesh.edges_unique, len(mesh.vertices), hops)

def build_mesh_graph(vertices, edges, metric_fn, omega=None):
    starts = edges[:, 0]
    ends = edges[:, 1]
    forward_steps = vertices[ends] - vertices[starts]
    steps = np.vstack([forward_steps, -forward_steps])
    rows = np.concatenate([starts, ends])
    cols = np.concatenate([ends, starts])
    return csr_matrix((metric_costs(steps, metric_fn, omega), (rows, cols)), shape=(len(vertices), len(vertices)))


def reconstruct_path(preds, start, end):
    if preds.ndim == 1:
        if preds[end] == -9999:
            return None
        path = [end]
        k = end
        while k != start:
            k = preds[k]
            path.append(k)
    else:
        if preds[start, end] == -9999:
            return None
        path = [end]
        k = end
        while k != start:
            k = preds[start, k]
            path.append(k)
    path.reverse()
    return path


def solve_path_jobs(graph, jobs):
    if not jobs:
        return []
    sources = np.array(sorted({int(job[1]) for job in jobs}))
    _, preds = shortest_path(graph, directed=True, return_predecessors=True, indices=sources)
    preds = np.atleast_2d(preds)
    pred_by_source = {source: preds[pos] for pos, source in enumerate(sources)}
    return [(job, reconstruct_path(pred_by_source[int(job[1])], int(job[1]), int(job[2]))) for job in jobs]


def solve_and_print_jobs(graph, jobs, vertices, print=True):
    paths = []
    for job, path in solve_path_jobs(graph, jobs):
        name, _, _, color, metric_fn, omega = job
        if print:
            print_path(name, vertices, path, metric_fn, omega)
        paths.append((path, color))
    return paths


def path_cost(vertices, path, metric_fn, omega=None):
    if path is None or len(path) < 2:
        return 0.0
    steps = vertices[path][1:] - vertices[path][:-1]
    return float(np.sum(metric_costs(steps, metric_fn, omega)))


def find_summit_and_bases(vertices, n_base, seed):
    z = vertices[:, 2]
    rng = np.random.default_rng(seed)
    summit_idx = int(np.argmax(z))
    z_min = np.min(z)
    z_low = z_min + 0.05 * (np.max(z) - z_min)
    z_high = z_min + 0.30 * (np.max(z) - z_min)
    base_candidates = np.where((z > z_low) & (z < z_high))[0]

    if len(base_candidates) <= n_base:
        return summit_idx, base_candidates[:n_base]

    return summit_idx, rng.choice(base_candidates, size=n_base, replace=False)


def load_mesh(z_scale, filename=FILENAME, visual_style=MESH_VISUAL_STYLE):
    mesh = trimesh.load(filename)
    mesh.faces = mesh.faces[mesh.nondegenerate_faces()]
    mesh.apply_scale(1.0 / max(mesh.bounds[1] - mesh.bounds[0]))
    mesh.apply_translation(-mesh.centroid)
    mesh.apply_transform(np.diag([1.0, 1.0, z_scale, 1.0]))
    apply_mesh_visual(mesh, filename, visual_style)
    return mesh


load_fuji_mesh = load_mesh


def check_index(idx, n_vertices, name):
    if not 0 <= idx < n_vertices:
        raise ValueError(f"{name}={idx} invalide pour un mesh de {n_vertices} sommets")


def altitude_order(vertices, idx_a, idx_b):
    za = vertices[idx_a, 2]
    zb = vertices[idx_b, 2]
    if abs(za - zb) < 1e-12:
        print("Altitudes quasiment egales; le premier point est utilise comme depart de montee.")
        return idx_a, idx_b
    return (idx_a, idx_b) if za < zb else (idx_b, idx_a)


def print_path(name, vertices, path, metric_fn, omega=None):
    if path is None:
        print(f"{name}: pas de chemin")
        return
    cost = path_cost(vertices, path, metric_fn, omega)
    print(f"{name}: {len(path)} noeuds, cout={cost:.6f}")


def random_vertex_indices(vertices, n_points, seed):
    if n_points > len(vertices):
        raise ValueError(f"n_points={n_points} superieur au nombre de sommets ({len(vertices)})")
    rng = np.random.default_rng(seed)
    return rng.choice(len(vertices), size=n_points, replace=False)


def apply_mesh_visual(mesh, filename, visual_style):
    if visual_style == "texture" and is_fuji_mesh(filename):
        apply_fuji_texture(mesh)
    elif visual_style == "plain" and is_fuji_mesh(filename):
        mesh.visual.vertex_colors = np.tile(np.array([[185, 185, 185, 255]], dtype=np.uint8), (len(mesh.vertices), 1))
    else:
        mesh.visual.vertex_colors = altitude_colors(mesh.vertices)


def is_fuji_mesh(filename):
    return str(filename).replace("\\", "/").split("/")[-1].lower() == "mount fuji.stl"


def apply_fuji_texture(mesh):
    image = Image.open(FUJI_TEXTURE_FILE).convert("RGB")
    uv = projected_fuji_uv(mesh.vertices)
    material = SimpleMaterial(image=image)
    mesh.visual = TextureVisuals(uv=uv, image=image, material=material)


def projected_fuji_uv(vertices):
    xy = vertices[:, [0, 1]]
    xy_min = xy.min(axis=0)
    xy_span = xy.max(axis=0) - xy_min
    return np.clip((xy - xy_min) / (xy_span + 1e-12), 0.0, 1.0)


def mesh_scene(mesh):
    return trimesh.Scene(mesh_display_geometries(mesh))


def mesh_display_geometries(mesh):
    if not isinstance(mesh.visual, TextureVisuals):
        return [mesh]

    side_mask = side_face_mask(mesh)
    if not np.any(side_mask):
        return [mesh]

    top = mesh.submesh([~side_mask], append=True, repair=False)
    sides = mesh.submesh([side_mask], append=True, repair=False)
    sides.visual = trimesh.visual.ColorVisuals(
        mesh=sides,
        face_colors=np.tile(np.array([(255, 255, 255, 255)], dtype=np.uint8), (len(sides.faces), 1)),
    )
    return [top, sides]


def side_face_mask(mesh):
    vertices = mesh.vertices
    centers = mesh.triangles_center
    bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
    tol = 1e-4 * scene_extent(vertices)
    near_edge = (
        (np.abs(centers[:, 0] - bounds[0, 0]) < tol)
        | (np.abs(centers[:, 0] - bounds[1, 0]) < tol)
        | (np.abs(centers[:, 1] - bounds[0, 1]) < tol)
        | (np.abs(centers[:, 1] - bounds[1, 1]) < tol)
    )
    return near_edge & (np.abs(mesh.face_normals[:, 2]) < 0.2)


def altitude_colors(vertices):
    z = vertices[:, 2]
    zn = (z - np.min(z)) / (np.max(z) - np.min(z) + 1e-9)
    colors = np.zeros((len(vertices), 3), dtype=np.uint8)

    for i, value in enumerate(zn):
        if value < 0.25:
            colors[i] = [0, int(255 * value / 0.25), 255]
        elif value < 0.5:
            colors[i] = [0, 255, int(255 * (1 - (value - 0.25) / 0.25))]
        elif value < 0.65:
            colors[i] = [int(255 * (value - 0.5) / 0.15), 255, 0]
        elif value < 0.8:
            colors[i] = [255, int(255 * (1 - (value - 0.65) / 0.15)), 0]
        else:
            colors[i] = [255, int(100 * (1 - (value - 0.8) / 0.2)), 0]
    return colors


DIGIT_SEGMENTS = {
    "0": ("a", "b", "c", "d", "e", "f"),
    "1": ("b", "c"),
    "2": ("a", "b", "g", "e", "d"),
    "3": ("a", "b", "g", "c", "d"),
    "4": ("f", "g", "b", "c"),
    "5": ("a", "f", "g", "c", "d"),
    "6": ("a", "f", "g", "e", "c", "d"),
    "7": ("a", "b", "c"),
    "8": ("a", "b", "c", "d", "e", "f", "g"),
    "9": ("a", "b", "c", "d", "f", "g"),
}

SEGMENT_ENDPOINTS = {
    "a": ((0.0, 2.0), (1.0, 2.0)),
    "b": ((1.0, 2.0), (1.0, 1.0)),
    "c": ((1.0, 1.0), (1.0, 0.0)),
    "d": ((0.0, 0.0), (1.0, 0.0)),
    "e": ((0.0, 1.0), (0.0, 0.0)),
    "f": ((0.0, 2.0), (0.0, 1.0)),
    "g": ((0.0, 1.0), (1.0, 1.0)),
}


def scene_extent(vertices):
    return float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))


def add_colored_sphere(scene, center, radius, color):
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    sphere.apply_translation(center)
    sphere.visual.vertex_colors = np.array([color] * len(sphere.vertices), dtype=np.uint8)
    scene.add_geometry(sphere)


def add_digit_label(scene, text, origin, scale, color):
    for char_pos, char in enumerate(str(text)):
        x_offset = char_pos * 1.35 * scale
        for segment_name in DIGIT_SEGMENTS.get(char, ()):
            p0, p1 = SEGMENT_ENDPOINTS[segment_name]
            points = np.array([
                origin + np.array([(p0[0] * scale) + x_offset, p0[1] * scale, 0.0]),
                origin + np.array([(p1[0] * scale) + x_offset, p1[1] * scale, 0.0]),
            ])
            add_path_line(scene, points, color)


def add_numbered_markers(scene, vertices, indices, show_labels=True):
    extent = scene_extent(vertices)
    center_xy = vertices[:, :2].mean(axis=0)
    black = (0, 0, 0, 255)

    for label_num, idx in enumerate(indices, 1):
        point = vertices[idx]
        add_colored_sphere(scene, point, 0.010 * extent, black)
        if not show_labels:
            continue

        radial = point[:2] - center_xy
        radial_norm = np.linalg.norm(radial)
        radial = np.array([1.0, 0.0]) if radial_norm < 1e-9 else radial / radial_norm
        origin = point + np.array([radial[0] * 0.025 * extent, radial[1] * 0.025 * extent, 0.018 * extent])
        add_digit_label(scene, label_num, origin, 0.025 * extent, black)


def add_point_marker(scene, vertices, idx):
    add_colored_sphere(scene, vertices[idx], 0.012 * scene_extent(vertices), (0, 0, 0, 255))


def add_path_line(scene, points, color):
    line = trimesh.load_path(points)
    line.colors = np.array([color] * len(line.entities), dtype=np.uint8)
    scene.add_geometry(line)

