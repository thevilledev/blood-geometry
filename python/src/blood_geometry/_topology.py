"""Triangle incidence, boundary loops, connected components and rendering normals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._mesh import _raise_for_numbers

_ERR_BAD_TOPOLOGY = -14


@dataclass(frozen=True)
class MeshTopology:
    """Connectivity of an indexed triangle mesh.

    Edges are sorted pairs of vertex IDs. For edge i, slice edge_faces
    from edge_offsets[i] to edge_offsets[i + 1] to get incident face IDs.
    Edge flags are 0 for a consistent interior edge, 1 for a boundary,
    2 for more than two incident faces and 4 for a winding conflict.
    Vertex flags are 2 at non-manifold vertices and 0 elsewhere.
    Face components are numbered from zero in order of first face.
    """

    edges: NDArray[np.uint32]
    edge_offsets: NDArray[np.uint64]
    edge_faces: NDArray[np.uint32]
    edge_flags: NDArray[np.uint8]
    vertex_flags: NDArray[np.uint8]
    face_components: NDArray[np.uint32]
    loop_offsets: NDArray[np.uint64]
    loop_vertices: NDArray[np.uint32]

    @property
    def boundary_edges(self) -> NDArray[np.uint32]:
        """Vertex pairs incident to just one face."""
        return self.edges[self.edge_flags == 1]

    @property
    def non_manifold_edges(self) -> NDArray[np.uint32]:
        """Vertex pairs incident to more than two faces."""
        return self.edges[self.edge_flags == 2]

    @property
    def non_manifold_vertices(self) -> NDArray[np.uint32]:
        """Vertex IDs with disconnected fans or a non-manifold incident edge."""
        return np.flatnonzero(self.vertex_flags == 2).astype(np.uint32)

    @property
    def winding_conflicts(self) -> NDArray[np.uint32]:
        """Vertex pairs traversed in the same direction by both incident faces."""
        return self.edges[self.edge_flags == 4]

    @property
    def boundary_loops(self) -> tuple[NDArray[np.uint32], ...]:
        """Simple boundary cycles as vertex IDs, without repeating the start.

        Branching boundaries and open chains remain in boundary_edges.
        """
        return tuple(self.loop_vertices[a:b] for a, b in zip(self.loop_offsets, self.loop_offsets[1:]))


def _inputs(vertices, faces):
    verts = np.require(_native.as_points(vertices, "vertices", 3), requirements=["A"])
    tris = np.require(_native.as_indices(faces, "faces", 3, len(verts)), requirements=["A"])
    return verts, tris


def _call(export, verts, tris, *outputs):
    code, info = _native.call(export, verts, tris, *outputs)
    _raise_for_numbers(code, info, verts, "vertices")
    if code == _ERR_BAD_TOPOLOGY:
        raise ValueError("each triangle must have three distinct vertex indices")
    if code == _native.ERR_TOO_MANY:
        raise ValueError("the mesh has too many vertices or faces")
    if code != _native.OK:
        raise _native.unexpected(export, code)
    return info


def mesh_topology(vertices: ArrayLike, faces: ArrayLike) -> MeshTopology:
    """Inspect an indexed (n, 3) vertex array and (m, 3) triangle array.

    Connectivity is by shared vertex IDs. Faces are in the same component
    if connected through shared edges, including non-manifold edges.
    A triangle must reference three distinct vertex IDs.
    """
    verts, tris = _inputs(vertices, faces)
    edges, loops, size = map(int, _call("geo_mesh_topology_size", verts, tris)[:3])
    arrays = (
        np.empty((edges, 2), dtype=np.uint32),
        np.empty(edges + 1, dtype=np.uint64),
        np.empty(tris.size, dtype=np.uint32),
        np.empty(edges, dtype=np.uint8),
        np.empty(len(verts), dtype=np.uint8),
        np.empty(len(tris), dtype=np.uint32),
        np.empty(loops + 1, dtype=np.uint64),
        np.empty(size, dtype=np.uint32),
    )
    _call("geo_mesh_topology", verts, tris, *arrays)
    return MeshTopology(*arrays)


def vertex_normals(vertices: ArrayLike, faces: ArrayLike) -> NDArray[np.float64]:
    """Compute area-weighted unit normals for smooth rendering.

    Pass (n, 3) vertices and (m, 3) faces as for mesh_topology. Winding
    determines direction. Degenerate triangles contribute nothing. A zero
    sum, including at an unused vertex, returns the zero vector.
    """
    verts, tris = _inputs(vertices, faces)
    result = np.empty_like(verts)
    _call("geo_vertex_normals", verts, tris, result)
    return result
