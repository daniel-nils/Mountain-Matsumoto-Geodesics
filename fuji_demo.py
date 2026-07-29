# -*- coding: utf-8 -*-

import numpy as np
import trimesh
from pathlib import Path
from PIL import Image
from trimesh.visual.texture import SimpleMaterial, TextureVisuals


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"
MESH_FILE = DATA_DIR / "Mount Fuji.stl"
TEXTURE_FILE = DATA_DIR / "Mount Fuji map.jpg"
Z_SCALE = 1.0

TEXTURE_FLIP_U = False
TEXTURE_FLIP_V = False
TEXTURE_SWAP_XY = False


def main():
    mesh = load_textured_mesh()
    print_mesh_info(mesh)
    mesh.show()


def load_textured_mesh():
    mesh = trimesh.load(MESH_FILE)
    mesh.faces = mesh.faces[mesh.nondegenerate_faces()]
    mesh.apply_scale(1.0 / max(mesh.bounds[1] - mesh.bounds[0]))
    mesh.apply_translation(-mesh.centroid)
    mesh.apply_transform(np.diag([1.0, 1.0, Z_SCALE, 1.0]))
    apply_projected_texture(mesh)
    return mesh


def apply_projected_texture(mesh):
    image = Image.open(TEXTURE_FILE).convert("RGB")
    uv = projected_uv(mesh.vertices)
    material = SimpleMaterial(image=image)
    mesh.visual = TextureVisuals(uv=uv, image=image, material=material)


def projected_uv(vertices):
    xy = vertices[:, [1, 0]] if TEXTURE_SWAP_XY else vertices[:, [0, 1]]
    xy_min = xy.min(axis=0)
    xy_span = xy.max(axis=0) - xy_min
    uv = (xy - xy_min) / (xy_span + 1e-12)

    if TEXTURE_FLIP_U:
        uv[:, 0] = 1.0 - uv[:, 0]
    if TEXTURE_FLIP_V:
        uv[:, 1] = 1.0 - uv[:, 1]
    return np.clip(uv, 0.0, 1.0)


def texture_vertex_colors(mesh):
    image = np.asarray(Image.open(TEXTURE_FILE).convert("RGB"))
    uv = projected_uv(mesh.vertices)
    width = image.shape[1]
    height = image.shape[0]
    px = np.clip((uv[:, 0] * (width - 1)).round().astype(int), 0, width - 1)
    py = np.clip(((1.0 - uv[:, 1]) * (height - 1)).round().astype(int), 0, height - 1)
    return image[py, px]


def print_mesh_info(mesh):
    print("=" * 60)
    print("MESH TEXTURE")
    print("=" * 60)
    print(f"Mesh: {MESH_FILE}")
    print(f"Texture: {TEXTURE_FILE}")
    print(f"Vertices: {len(mesh.vertices)}")
    print(f"Faces: {len(mesh.faces)}")
    print(f"Bounds min: {mesh.bounds[0]}")
    print(f"Bounds max: {mesh.bounds[1]}")
    print(f"Z scale: {Z_SCALE}")
    print(f"Texture flip u/v/swap: {TEXTURE_FLIP_U}/{TEXTURE_FLIP_V}/{TEXTURE_SWAP_XY}")


if __name__ == "__main__":
    main()

