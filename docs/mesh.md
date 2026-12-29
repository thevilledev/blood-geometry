# Inspect and shade indexed triangles

Use `mesh_topology(vertices, faces)` to check a surface before picking or
shading it. Pass an `(n, 3)` array of xyz coordinates and an `(m, 3)` integer
array of triangle corners. Each face must reference three distinct vertices.
The library accepts distinct IDs with coincident positions. Use
`merge_vertices` first if shared corners in your triangle soup ought to
be connected.

```python
import numpy as np
import blood_geometry as bg

vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
faces = np.array([[0, 1, 2], [0, 2, 3]])
mesh = bg.mesh_topology(vertices, faces)
assert mesh.boundary_loops[0].tolist() == [0, 1, 2, 3]
assert mesh.face_components.tolist() == [0, 0]
assert mesh.winding_conflicts.size == 0
```

## Connectivity

`MeshTopology.edges` contains sorted vertex pairs, in lexicographic order.
Find the faces sharing the diagonal of the square with the two offsets
for that edge.

```python
i = 1
assert mesh.edges[i].tolist() == [0, 2]
start, end = mesh.edge_offsets[i:i + 2]
assert mesh.edge_faces[start:end].tolist() == [0, 1]
```

A face component joins triangles through shared edges, including edges
with more than two incident faces. Component IDs start at zero in order
of first face. These diagnostics distinguish several common problems.

| Property | Contents |
| --- | --- |
| `boundary_edges` | Vertex pairs incident to just one face |
| `non_manifold_edges` | Vertex pairs incident to three or more faces |
| `non_manifold_vertices` | Vertex IDs at a non-manifold edge or where separate fans of triangles meet |
| `winding_conflicts` | Vertex pairs traversed in the same direction by both incident faces |

Each simple boundary loop starts at its smallest vertex ID and visits
the smaller neighbor first. The closing edge is implicit. Branches and
open chains remain in the boundary edges. They have no unique loop.
Connectivity diagnostics cannot prove a mesh is free of self-intersections
or determine outward orientation.

## Picking and shading

`vertex_normals(vertices, faces)` returns one `float64` xyz vector per
vertex. Each vector is the normalized sum of incident face cross products,
so larger triangles contribute more. Reversing the winding reverses the
normal. Collinear triangles contribute nothing. Unused vertices and zero
sums receive the zero vector.

The [picking example](../examples/pick_mesh.py) casts rays at a tent roof,
checks the hit position and interpolates a shading normal using barycentric
weights. Normalize the interpolated result before lighting. The BVH keeps
its own angle-weighted pseudonormals for signed distances.

## C buffers

Pass the usual [pointer and element-count pairs](c-abi.md) for all arguments.
For `n` vertices and `m` faces, call `geo_mesh_topology_size(verts, faces, info)`
first. It returns edge count `e`, loop count `b` and total loop vertices `k`
in the first three slots of `info`. Use the same unchanged inputs for
`geo_mesh_topology`, followed by these output buffers in order, then `info`.

| Buffer | Type | Elements | Meaning |
| --- | --- | ---: | --- |
| edges | uint32_t | 2e | Vertex pairs |
| edge_offsets | uint64_t | e+1 | Offsets into edge_faces |
| edge_faces | uint32_t | 3m | Incident face IDs |
| edge_flags | uint8_t | e | 0 ordinary, 1 boundary, 2 non-manifold, 4 winding conflict |
| vertex_flags | uint8_t | n | 2 non-manifold, otherwise 0 |
| face_components | uint32_t | m | Component IDs |
| loop_offsets | uint64_t | b+1 | Offsets into loop_vertices |
| loop_vertices | uint32_t | k | Concatenated loops |

If any output is short, the call returns `ERR_OUTPUT` with the same three
counts and leaves all output buffers unchanged. `geo_vertex_normals(verts,
faces, normals, info)` takes `3n` doubles for normals and reports that
element count in `info[0]`. All three calls reject repeated vertex IDs
within a triangle with `ERR_BAD_TOPOLOGY` (-14).

The generated header in `build/geo.h` declares these functions.

```c
extern int32_t geo_mesh_topology_size(
    const double *verts_ptr, size_t verts_len,
    const uint32_t *faces_ptr, size_t faces_len,
    uint64_t *info_ptr, size_t info_len);

extern int32_t geo_mesh_topology(
    const double *verts_ptr, size_t verts_len,
    const uint32_t *faces_ptr, size_t faces_len,
    uint32_t *edges_ptr, size_t edges_len,
    uint64_t *edge_offsets_ptr, size_t edge_offsets_len,
    uint32_t *edge_faces_ptr, size_t edge_faces_len,
    uint8_t *edge_flags_ptr, size_t edge_flags_len,
    uint8_t *vertex_flags_ptr, size_t vertex_flags_len,
    uint32_t *face_components_ptr, size_t face_components_len,
    uint64_t *loop_offsets_ptr, size_t loop_offsets_len,
    uint32_t *loop_vertices_ptr, size_t loop_vertices_len,
    uint64_t *info_ptr, size_t info_len);

extern int32_t geo_vertex_normals(
    const double *verts_ptr, size_t verts_len,
    const uint32_t *faces_ptr, size_t faces_len,
    double *normals_ptr, size_t normals_len,
    uint64_t *info_ptr, size_t info_len);
```
