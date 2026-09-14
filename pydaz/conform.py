"""Barycentric conforming of secondary DAZ meshes to a base figure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pydaz.data_types import ConformContext


def compute_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted normals per vertex; tris is an (N, 3) int index array."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
    normals = np.zeros((len(verts), 3), dtype=np.float64)
    np.add.at(normals, a, n)
    np.add.at(normals, b, n)
    np.add.at(normals, c, n)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    length[length == 0] = 1.0
    return normals / length


def make_conform_context(
    base_rest: np.ndarray,
    base_triangles: np.ndarray,
    cells: int = 32,
) -> ConformContext:
    origin = base_rest.min(axis=0)
    size = base_rest.max(axis=0) - origin
    cell_size = size / cells
    cell_size[cell_size <= 0] = 1.0

    cell_map: dict[tuple[int, int, int], list[int]] = {}
    coords = np.floor((base_rest - origin) / cell_size).astype(int)
    for i, c in enumerate(coords):
        cell_map.setdefault((int(c[0]), int(c[1]), int(c[2])), []).append(int(i))

    vertex_tris: list[list[int]] = [[] for _ in range(len(base_rest))]
    for ti, tri in enumerate(base_triangles):
        for v in tri:
            vertex_tris[int(v)].append(int(ti))

    return ConformContext(
        base_rest=base_rest,
        base_triangles=base_triangles,
        origin=origin,
        cell_size=cell_size,
        cells=cell_map,
        vertex_tris=vertex_tris,
    )


def _closest_barycentric(points: np.ndarray, tri_verts: np.ndarray):
    """Closest point and barycentric weights for points vs triangles."""
    t = len(tri_verts)
    b = len(points)
    if t == 0:
        empty = np.empty((0, b))
        return empty, empty, empty, empty

    v0 = tri_verts[:, 0][:, None, :]
    v1 = tri_verts[:, 1][:, None, :]
    v2 = tri_verts[:, 2][:, None, :]
    p = points[None, :, :]

    e0 = v1 - v0
    e1 = v2 - v0
    pv = p - v0

    b00 = np.einsum("tij,tij->ti", e0, e0)
    b01 = np.einsum("tij,tij->ti", e0, e1)
    b11 = np.einsum("tij,tij->ti", e1, e1)
    pv0 = np.einsum("tij,tij->ti", pv, e0)
    pv1 = np.einsum("tij,tij->ti", pv, e1)

    denom = b00 * b11 - b01 * b01
    denom = np.where(denom < 1e-12, 1e-12, denom)

    v = (b11 * pv0 - b01 * pv1) / denom
    w = (b00 * pv1 - b01 * pv0) / denom
    a = 1.0 - v - w

    m0 = (v < 0) & (w < 0)
    m1 = (a < 0) & (w < 0) & ~m0
    m2 = (a < 0) & (v < 0) & ~m0 & ~m1
    m3 = (a < 0) & ~m0 & ~m1 & ~m2
    m4 = (v < 0) & ~m0 & ~m1 & ~m2 & ~m3
    m5 = (w < 0) & ~m0 & ~m1 & ~m2 & ~m3 & ~m4

    v = np.where(m0, 0.0, v)
    w = np.where(m0, 0.0, w)
    a = np.where(m0, 1.0, a)
    v = np.where(m1, 1.0, v)
    w = np.where(m1, 0.0, w)
    a = np.where(m1, 0.0, a)
    v = np.where(m2, 0.0, v)
    w = np.where(m2, 1.0, w)
    a = np.where(m2, 0.0, a)

    s = np.where(v + w == 0, 1.0, v + w)
    v = np.where(m3, v / s, v)
    w = np.where(m3, w / s, w)
    a = np.where(m3, 0.0, a)

    s = np.where(a + w == 0, 1.0, a + w)
    v = np.where(m4, 0.0, v)
    a = np.where(m4, a / s, a)
    w = np.where(m4, w / s, w)

    s = np.where(a + v == 0, 1.0, a + v)
    w = np.where(m5, 0.0, w)
    a = np.where(m5, a / s, a)
    v = np.where(m5, v / s, v)

    cp = a[..., None] * v0 + v[..., None] * v1 + w[..., None] * v2
    d2 = np.sum((cp - p) ** 2, axis=2)
    return a, v, w, d2


def _candidate_vertex_ids(
    ctx: ConformContext,
    points: np.ndarray,
    radius: int = 1,
    max_candidates: int = 4096,
) -> np.ndarray:
    keys: set[tuple[int, int, int]] = set()
    for p in points:
        c = np.floor((p - ctx.origin) / ctx.cell_size).astype(int)
        c0, c1, c2 = int(c[0]), int(c[1]), int(c[2])
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    keys.add((c0 + dx, c1 + dy, c2 + dz))

    ids: list[int] = []
    for key in keys:
        ids.extend(ctx.cells.get(key, ()))

    if not ids and radius < 8:
        return _candidate_vertex_ids(ctx, points, radius * 2, max_candidates)
    if not ids:
        return np.arange(len(ctx.base_rest), dtype=np.int64)

    ids = np.unique(np.asarray(ids, dtype=np.int64))
    if len(ids) > max_candidates:
        centroid = np.mean(points, axis=0)
        d2 = np.sum((ctx.base_rest[ids] - centroid) ** 2, axis=1)
        ids = ids[np.argpartition(d2, max_candidates - 1)[:max_candidates]]
    return ids


def _smooth_field_edges(
    field: np.ndarray,
    triangles: np.ndarray,
    strength: float,
    iterations: int = 1,
) -> np.ndarray:
    """Topology-only Laplacian relaxation of a per-vertex vector field."""
    n = len(field)
    if n == 0 or len(triangles) == 0 or strength <= 0:
        return field
    strength = float(np.clip(strength, 0.0, 1.0))

    edges = np.vstack(
        [
            triangles[:, [0, 1]],
            triangles[:, [1, 2]],
            triangles[:, [2, 0]],
        ]
    )
    edges = np.unique(edges.reshape(-1, 2), axis=0)
    a, b = edges[:, 0], edges[:, 1]
    counts = np.zeros(n, dtype=np.float64)
    np.add.at(counts, a, 1.0)
    np.add.at(counts, b, 1.0)

    out = np.array(field, dtype=np.float64, copy=True)
    for _ in range(max(1, int(iterations))):
        sums = np.zeros_like(out)
        np.add.at(sums, a, out[b])
        np.add.at(sums, b, out[a])
        avg = np.zeros_like(out)
        np.divide(sums, counts[:, None], out=avg, where=counts[:, None] > 0)
        avg = np.where(counts[:, None] > 0, avg, out)
        out = (1.0 - strength) * out + strength * avg
    return out


@dataclass
class ConformMapping:
    triangle_ids: np.ndarray
    bary: np.ndarray


def make_conform_mapping(cloth_rest: np.ndarray, context: ConformContext) -> ConformMapping:
    n = len(cloth_rest)
    triangle_ids = -np.ones(n, dtype=np.int64)
    bary = np.zeros((n, 3), dtype=np.float32)
    block = 16

    for start in range(0, n, block):
        pts = cloth_rest[start : start + block]
        b = len(pts)

        cand_ids = _candidate_vertex_ids(context, pts)
        if len(cand_ids) == 0:
            continue

        cand_verts = context.base_rest[cand_ids]
        d2 = np.sum((pts[:, None, :] - cand_verts[None, :, :]) ** 2, axis=2)
        k = min(12, len(cand_ids))
        top_local = np.argpartition(d2, k - 1, axis=1)[:, :k]
        top_ids = cand_ids[top_local]

        tri_list: list[int] = []
        for row in top_ids:
            for vid in row:
                tri_list.extend(context.vertex_tris[int(vid)])
        if not tri_list:
            continue

        tri_ids = np.unique(np.asarray(tri_list, dtype=np.int64))
        tri_verts = context.base_rest[context.base_triangles[tri_ids]]
        a, v, w, d2t = _closest_barycentric(pts, tri_verts)
        best = np.argmin(d2t, axis=0)
        idx = np.arange(b)

        triangle_ids[start : start + b] = tri_ids[best]
        bary[start : start + b] = np.column_stack((a[best, idx], v[best, idx], w[best, idx]))

    return ConformMapping(triangle_ids=triangle_ids, bary=bary)


def conform_transfer(
    mapping: ConformMapping,
    context: ConformContext,
    base_delta: np.ndarray,
    cloth_triangles: np.ndarray | None = None,
    edge_smooth: float | None = None,
    edge_smooth_iterations: int = 1,
) -> np.ndarray:
    transfer = np.zeros((len(mapping.bary), 3), dtype=np.float32)
    valid = mapping.triangle_ids >= 0
    if valid.any():
        tris = context.base_triangles[mapping.triangle_ids[valid]]
        deltas = np.asarray(base_delta, dtype=np.float32)[tris]
        transfer[valid] = np.einsum("ij,ijk->ik", mapping.bary[valid], deltas)
    if edge_smooth is not None and edge_smooth > 0 and cloth_triangles is not None:
        transfer = _smooth_field_edges(transfer, cloth_triangles, edge_smooth, edge_smooth_iterations)
    return np.asarray(transfer, dtype=np.float32)

