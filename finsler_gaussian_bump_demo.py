import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.sparse.csgraph import shortest_path

def randers_metric(u: np.ndarray, omega: np.ndarray) -> float:
    s = np.linalg.norm(u)
    return s + float(np.dot(omega, u))


def matsumoto_metric(u: np.ndarray, omega: np.ndarray, eps: float = 1e-9) -> float:
    s = np.linalg.norm(u)
    a = float(np.dot(omega, u))
    if s < eps:
        return 0.0
    denom = s - a
    if denom <= eps:
        return 1e12
    return (s * s) / denom


def gaussian_bump(x, y, h, sigma):
    return h * np.exp(- (x**2 + y**2) / (2 * sigma**2))


def build_grid_surface(n_grid=61, h=0.8, sigma=0.45):
    xs = np.linspace(-1.0, 1.0, n_grid)
    ys = np.linspace(-1.0, 1.0, n_grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = gaussian_bump(X, Y, h=h, sigma=sigma)
    points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    return xs, ys, points


def grid_index(i, j, n_grid):
    return i * n_grid + j


def nearest_grid_node(xs, ys, x, y):
    i = int(np.argmin(np.abs(xs - x)))
    j = int(np.argmin(np.abs(ys - y)))
    return i, j


def build_surface_graph(points, n_grid, metric_fn, omega, connectivity=8):
    """
    Directed graph on the regular grid surface.
    connectivity = 4 or 8
    """
    from scipy.sparse import lil_matrix

    G = lil_matrix((len(points), len(points)), dtype=float)

    if connectivity == 4:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    elif connectivity == 8:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (-1, 1), (1, -1), (1, 1)]
    elif connectivity == 16:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (-1, 1), (1, -1), (1, 1),
                   (-2, 1), (2, 1), (1, -2), (1, 2),
                   (-2, -1), (2, -1), (-1, -2), (-1, 2)]
    else:
        raise ValueError("connectivity must be 4, 8, or 16")

    for i in range(n_grid):
        for j in range(n_grid):
            idx = grid_index(i, j, n_grid)
            p = points[idx]
            for di, dj in offsets:
                ni, nj = i + di, j + dj
                if 0 <= ni < n_grid and 0 <= nj < n_grid:
                    nidx = grid_index(ni, nj, n_grid)
                    q = points[nidx]
                    u = q - p
                    G[idx, nidx] = metric_fn(u, omega)

    return G.tocsr()


def reconstruct_path(preds, start, end):
    if preds[start, end] == -9999:
        raise RuntimeError("No path found between A and B.")
    path = [end]
    k = end
    while k != start:
        k = preds[start, k]
        path.append(k)
    path.reverse()
    return path


def path_length(points, path, metric_fn, omega):
    total = 0.0
    for i, j in zip(path[:-1], path[1:]):
        total += metric_fn(points[j] - points[i], omega)
    return float(total)


def main():
    # -----------------------------
    # Tunable parameters
    # -----------------------------
    n_grid = 61
    h = 1.30
    sigma = 0.55
    omega = np.array([0.0, 0.0, 1.938])  # keep < 0.5 for valid Matsumoto-Finsler regime
    connectivity = 16

    # Build surface
    xs, ys, points = build_grid_surface(n_grid=n_grid, h=h, sigma=sigma)

    # Endpoints A and B on the surface
    Ai, Aj = nearest_grid_node(xs, ys, -1.0, -1.0)
    Bi, Bj = nearest_grid_node(xs, ys,  0,  0)
    idx_A = grid_index(Ai, Aj, n_grid)
    idx_B = grid_index(Bi, Bj, n_grid)

    A = points[idx_A]
    B = points[idx_B]

    # Directed shortest paths with Randers
    G_r = build_surface_graph(points, n_grid, randers_metric, omega, connectivity=connectivity)
    dist_r, preds_r = shortest_path(G_r, directed=True, return_predecessors=True)
    path_r_ab = reconstruct_path(preds_r, idx_A, idx_B)

    # Directed shortest paths with Matsumoto
    G_m = build_surface_graph(points, n_grid, matsumoto_metric, omega, connectivity=connectivity)
    dist_m, preds_m = shortest_path(G_m, directed=True, return_predecessors=True)
    path_m_ab = reconstruct_path(preds_m, idx_A, idx_B)

    P_r = points[path_r_ab]
    P_m = points[path_m_ab]
    segment = np.vstack([A, B])

    len_r = path_length(points, path_r_ab, randers_metric, omega)
    len_m = path_length(points, path_m_ab, matsumoto_metric, omega)

    # Plot
    print("A =", A)
    print("B =", B)
    print(f"Randers length A->B:   {len_r:.6f}   with {len(path_r_ab)} nodes")
    print(f"Matsumoto length A->B: {len_m:.6f}   with {len(path_m_ab)} nodes")

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=8, alpha=0.22, color="gray")
    ax.scatter(*A, color="black", s=90)
    ax.scatter(*B, color="black", s=90)
    ax.text(*(A + np.array([0.03, 0.03, 0.03])), "A", fontsize=12)
    ax.text(*(B + np.array([0.03, 0.03, 0.03])), "B", fontsize=12)

    ax.plot(P_r[:, 0], P_r[:, 1], P_r[:, 2], color="black", lw=3.0, alpha=0.8)
    ax.plot(P_m[:, 0], P_m[:, 1], P_m[:, 2], color="crimson", lw=3.0, alpha=0.8)
    ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], color="purple", lw=2.3, ls=":", alpha=0.8)

    arrow_start = np.array([1.15, -1.05, 0.05])
    ax.quiver(
        arrow_start[0], arrow_start[1], arrow_start[2],
        0, 0, 0.7,
        color="black", linewidth=2.2, arrow_length_ratio=0.15
    )
    ax.text(*(arrow_start + np.array([0.02, 0.0, 0.78])), r"$\omega$", fontsize=13)

    legend_handles = [
        Line2D([0], [0], color="black", lw=3.0, alpha=0.8, label="Randers optimal path"),
        Line2D([0], [0], color="crimson", lw=3.0, alpha=0.8, label="Matsumoto optimal path"),
        Line2D([0], [0], color="purple", lw=2.3, ls=":", alpha=0.8, label="Ambient straight segment A–B"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.0, 1.0))

    ax.set_title(
        "Gaussian bump manifold: Randers vs Matsumoto shortest paths\n"
        f"n_grid={n_grid}, h={h:.2f}, sigma={sigma:.2f}, omega=(0,0,{omega[2]:.2f}), connectivity={connectivity}",
        fontsize=11, pad=16
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=28, azim=-55)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
