"""
Static 2:1 quadtree refinement of conforming quadrilateral meshes.

Every *root* element of a conforming base mesh may be split into a quadtree of
*leaves*. A leaf's map is its root's map restricted to a sub-square
(isoparametric refinement): it is the only choice that gives the two sides of a
hanging edge the same geometry. Hanging edges are then handled by the mortar
tables of :mod:`pyses.mesh_generation.mortar_tables`.

Leaf logical coordinates
------------------------
Within a root we use ``(s, t)`` in ``[0, 1]^2`` with ``s = (1 - alpha) / 2`` and
``t = (1 - beta) / 2``, so ``s`` increases with the GLL index ``i`` and ``t`` with
``j``. Vertex 0 sits at ``(0, 0)``, vertex 1 at ``(1, 0)``, vertex 2 at ``(0, 1)``
and vertex 3 at ``(1, 1)``. A leaf ``(level, ix, iy)`` covers
``[ix, ix + 1] / 2**level x [iy, iy + 1] / 2**level``.

This module is host-side NumPy only.
"""
import numpy as np

from .._config import get_backend as _get_backend
from .bilinear_utils import eval_bilinear_mapping
from .cubed_sphere import init_cube_topo
from .element_local_metric import eval_metric_terms_elem_local_cart
from .equiangular_metric import eval_metric_terms_equiangular
from .mesh import mesh_to_cart_bilinear, vert_red_flat_to_hierarchy
from .mesh import metric_terms_to_grid as sphere_metric_terms_to_grid
from .mesh_definitions import TOP_EDGE, LEFT_EDGE, RIGHT_EDGE, BOTTOM_EDGE
from .mortar_tables import EDGES, init_mortar_topology, coincidence_pairs, edge_node_indices
from .periodic_plane import metric_terms_to_grid as plane_metric_terms_to_grid
from .spectral import init_spectral
from .spherical_coord_utils import unit_sphere_to_cart_coords

_be = _get_backend()
use_wrapper = _be.use_wrapper

POLE_TOLERANCE = 1e-8


def init_quadtree_leaves(levels, num_roots):
  """
  Enumerate the leaves of a quadtree refinement of each root element.

  Parameters
  ----------
  levels : sequence or dict
      Refinement request per root, indexed by root id (a dict may omit roots,
      which are then left unrefined). Each entry is either an ``int`` (refine
      the whole root uniformly to that level) or an integer array of shape
      ``(2**K, 2**K)`` giving the requested level of each finest cell, indexed
      ``[ix, iy]`` (``ix`` along ``s``, ``iy`` along ``t``). A cell is split while
      any requested level inside it exceeds its own level.
  num_roots : int
      Number of root elements.

  Returns
  -------
  dict
      ``root``, ``level``, ``ix``, ``iy``: integer arrays of shape ``(nleaf,)``.
      Leaves are ordered by root, then depth-first with children in the order
      ``(0, 0), (1, 0), (0, 1), (1, 1)``.

  Notes
  -----
  Edge 2:1 balance is not enforced here; :func:`init_mortar_topology` raises
  if it is violated.
  """
  if isinstance(levels, dict):
    spec = [levels.get(r, 0) for r in range(num_roots)]
  else:
    spec = list(levels)
    if len(spec) != num_roots:
      raise ValueError(f"levels has {len(spec)} entries for {num_roots} roots")
  out = {"root": [], "level": [], "ix": [], "iy": []}

  def target(sp, level, ix, iy):
    if np.ndim(sp) == 0:
      return int(sp)
    arr = np.asarray(sp)
    n = arr.shape[0]
    K = int(round(np.log2(n)))
    if arr.shape != (n, n) or 2**K != n:
      raise ValueError("a per-root level array must be square with a power-of-two side")
    if arr.max() > K:
      raise ValueError(f"a {n} x {n} level array can request levels up to {K}, got {arr.max()}")
    if level >= K:
      return level
    size = n >> level
    return int(arr[ix * size:(ix + 1) * size, iy * size:(iy + 1) * size].max())

  def visit(root, level, ix, iy):
    if target(spec[root], level, ix, iy) > level:
      for cy in (0, 1):
        for cx in (0, 1):
          visit(root, level + 1, 2 * ix + cx, 2 * iy + cy)
    else:
      out["root"].append(root)
      out["level"].append(level)
      out["ix"].append(ix)
      out["iy"].append(iy)

  for root in range(num_roots):
    if np.min(spec[root]) < 0:
      raise ValueError("refinement levels must be non-negative")
    visit(root, 0, 0, 0)
  return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def leaf_logical_point(leaves, s_local, t_local):
  """
  Root logical coordinates of a point given in each leaf's local ``(s, t)``.

  Parameters
  ----------
  leaves : dict
      Output of :func:`init_quadtree_leaves`.
  s_local, t_local : float or np.ndarray, broadcastable to ``(nleaf, ...)``

  Returns
  -------
  s, t : np.ndarray
      Coordinates in the root's ``[0, 1]^2``.
  """
  extra = (1,) * max(np.ndim(s_local) - 1, 0)
  h = (1.0 / (2.0**leaves["level"])).reshape((-1,) + extra)
  ix = leaves["ix"].reshape((-1,) + extra)
  iy = leaves["iy"].reshape((-1,) + extra)
  return ix * h + h * s_local, iy * h + h * t_local


def eval_root_bilinear(root_corners, roots, s, t):
  """
  Evaluate each root's bilinear corner map (not normalized).

  Parameters
  ----------
  root_corners : np.ndarray, shape (nroot, 4, d)
      Root corners in pyses vertex order.
  roots : np.ndarray, shape (n,)
      Root id of each point.
  s, t : np.ndarray, shape (n,)
      Root logical coordinates.

  Returns
  -------
  np.ndarray, shape (n, d)
  """
  c = root_corners[roots]
  alpha = (1.0 - 2.0 * s)[:, np.newaxis]
  beta = (1.0 - 2.0 * t)[:, np.newaxis]
  return eval_bilinear_mapping(c[:, 0, :], c[:, 1, :], c[:, 2, :], c[:, 3, :], alpha, beta)


_CORNER_ST = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
_EDGE_MID_ST = {TOP_EDGE: (0.5, 0.0), LEFT_EDGE: (0.0, 0.5), RIGHT_EDGE: (1.0, 0.5), BOTTOM_EDGE: (0.5, 1.0)}


def leaf_corner_and_midpoint_maps(root_corners, leaves):
  """
  Root bilinear map at each leaf's corners and edge midpoints (not normalized).

  Returns
  -------
  corners : np.ndarray, shape (nleaf, 4, d)
      Leaf corners in vertex order. These are the leaves' own bilinear corners:
      a bilinear map restricted to a sub-square is the bilinear map through the
      sub-square's image corners.
  mids : np.ndarray, shape (nleaf, 4, d)
      Edge midpoints, indexed by edge id.
  """
  nleaf = leaves["root"].size
  d = root_corners.shape[-1]
  corners = np.zeros((nleaf, 4, d))
  mids = np.zeros((nleaf, 4, d))
  for v, (sl, tl) in enumerate(_CORNER_ST):
    s, t = leaf_logical_point(leaves, sl, tl)
    corners[:, v, :] = eval_root_bilinear(root_corners, leaves["root"], s, t)
  for edge in EDGES:
    sl, tl = _EDGE_MID_ST[edge]
    s, t = leaf_logical_point(leaves, sl, tl)
    mids[:, edge, :] = eval_root_bilinear(root_corners, leaves["root"], s, t)
  return corners, mids


def hanging_edge_nodes(topology):
  """
  All element-local nodes on master or slave edges.

  Returns
  -------
  list of tuple
      ``(e, i, j)`` for every node of every edge listed in ``topology["hanging"]``.
  """
  npt = topology["npt"]
  nodes = set()
  for (me, medge, se, sedge, *_rest) in topology["hanging"]:
    for (e, edge) in ((me, medge), (se, sedge)):
      ii, jj, _ = edge_node_indices(edge, npt)
      nodes.update((e, int(i), int(j)) for i, j in zip(ii, jj))
  return sorted(nodes)


def _redundancy_hierarchy(topology):
  """Coincidence hierarchy among unconstrained nodes (all nodes on a conforming mesh)."""
  gid = topology["gid"]
  return vert_red_flat_to_hierarchy(coincidence_pairs(np.where(gid >= 0, gid, -1)))


def _sphere_root_corners(nx, npt):
  """Unit-sphere Cartesian corners of the cubed-sphere roots, as in ``init_grid_from_topo_elem_local``."""
  face_connectivity, face_mask, face_position, face_position_2d = init_cube_topo(nx)
  warped_position_2d = np.tan(np.pi / 4.0 * face_position_2d)
  gll_position_equi, _ = mesh_to_cart_bilinear(warped_position_2d, npt)
  gll_latlon_equi, _ = eval_metric_terms_equiangular(face_mask, gll_position_equi, npt)
  latlon_corners = np.zeros((gll_latlon_equi.shape[0], 4, 2))
  for vert_idx, (i_in, j_in) in enumerate([(0, 0), (npt - 1, 0), (0, npt - 1), (npt - 1, npt - 1)]):
    latlon_corners[:, vert_idx, :] = gll_latlon_equi[:, i_in, j_in, :]
  return unit_sphere_to_cart_coords(latlon_corners)


def init_refined_cubed_sphere(nx,
                              npt,
                              levels,
                              wrapped=use_wrapper,
                              calc_smooth_tensor=False,
                              return_mesh_info=False):
  """
  Cubed-sphere grid with static 2:1 quadtree refinement.

  The base mesh is :func:`init_quasi_uniform_grid_elem_local`'s, element for
  element: with all levels zero the leaves are the roots in the same order and
  their metric terms are bit-identical. Children use the root's flat bilinear
  patch restricted to a sub-square, projected radially (isoparametric).

  Parameters
  ----------
  nx : int
      Elements per cube-face edge of the base mesh.
  npt : int
      GLL points per element edge.
  levels : sequence or dict
      Refinement request per root; see :func:`init_quadtree_leaves`. Root ids
      are the element ids of the unrefined grid.
  wrapped : bool, default=use_wrapper
      Move arrays to the backend device.
  calc_smooth_tensor : bool, default=False
      Smooth the hyperviscosity tensor after assembly.
  return_mesh_info : bool, default=False
      Also return the leaves, root corners and topology (for tests and
      diagnostics).

  Returns
  -------
  grid : dict
      ``SpectralElementGrid``; has a ``"mortar"`` entry iff some edge hangs.
  dims : frozendict
  info : dict, optional
      ``leaves``, ``root_corners``, ``topology``, ``kind="sphere"``.

  Raises
  ------
  ValueError
      If edge 2:1 balance is violated, or a hanging edge has a node within
      ``POLE_TOLERANCE`` of a pole (lat/lon vector components are singular
      there; handoff section 2.7).
  """
  root_corners = _sphere_root_corners(nx, npt)
  leaves = init_quadtree_leaves(levels, root_corners.shape[0])
  corners, mids = leaf_corner_and_midpoint_maps(root_corners, leaves)
  gll_latlon, gll_to_cart_jacobian, cart_to_sphere_jacobian = eval_metric_terms_elem_local_cart(corners, npt)

  norm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
  node_keys, _ = mesh_to_cart_bilinear(corners, npt)
  topology = init_mortar_topology(norm(corners), norm(mids), norm(node_keys), npt)

  if topology["hanging"]:
    lat = gll_latlon[..., 0]
    for node in hanging_edge_nodes(topology):
      if abs(abs(lat[node]) - np.pi / 2) < POLE_TOLERANCE:
        raise ValueError(f"hanging edge node {node} lies on a pole; lat/lon vector components "
                         "cannot be interpolated there. Choose a refinement pattern whose "
                         "hanging edges avoid the poles.")
  mortar = topology if topology["hanging"] else None
  grid, dims = sphere_metric_terms_to_grid(gll_latlon,
                                           gll_to_cart_jacobian,
                                           cart_to_sphere_jacobian,
                                           _redundancy_hierarchy(topology),
                                           npt,
                                           wrapped=wrapped,
                                           calc_smooth_tensor=calc_smooth_tensor,
                                           mortar_topology=mortar)
  if return_mesh_info:
    return grid, dims, {"leaves": leaves, "root_corners": root_corners, "topology": topology, "kind": "sphere"}
  return grid, dims


def sinusoidal_warp(length_x, length_y, amp, origin=(0.0, 0.0)):
  """
  Smooth periodic warp of the plane, for testing curved element edges.

  ``x' = x + a_x sin(k_x X) cos(k_y Y)``, ``y' = y + a_y sin(k_x X + 2 k_y Y)``
  with ``X = x - origin_x``, ``k = 2 pi / L`` and ``a = amp L / (2 pi)``. With
  ``length_x = length_y = nb`` and zero origin this is the warp of the mortar
  reference implementation.

  Returns
  -------
  callable
      ``warp(xy) -> (xy', d xy' / d xy)`` for ``xy`` of shape ``(..., 2)``.
  """
  kx, ky = 2 * np.pi / length_x, 2 * np.pi / length_y
  ax, ay = amp * length_x / (2 * np.pi), amp * length_y / (2 * np.pi)

  def warp(xy):
    X, Y = xy[..., 0] - origin[0], xy[..., 1] - origin[1]
    out = np.stack([xy[..., 0] + ax * np.sin(kx * X) * np.cos(ky * Y),
                    xy[..., 1] + ay * np.sin(kx * X + 2 * ky * Y)], axis=-1)
    jac = np.zeros(xy.shape + (2,))
    jac[..., 0, 0] = 1 + ax * kx * np.cos(kx * X) * np.cos(ky * Y)
    jac[..., 0, 1] = -ax * ky * np.sin(kx * X) * np.sin(ky * Y)
    jac[..., 1, 0] = ay * kx * np.cos(kx * X + 2 * ky * Y)
    jac[..., 1, 1] = 1 + 2 * ay * ky * np.cos(kx * X + 2 * ky * Y)
    return out, jac
  return warp


def plane_root_corners(nx, ny, length_x, length_y, origin):
  """
  Logical corners of the plane's root elements.

  Root ``m * nx + l`` covers ``[l, l + 1] * dx`` by ``[m, m + 1] * dy``, offset by
  ``origin``; ``s`` runs along ``x`` and ``t`` along ``y``.

  Returns
  -------
  np.ndarray, shape (nx * ny, 4, 2)
  """
  dx, dy = length_x / nx, length_y / ny
  corners = np.zeros((nx * ny, 4, 2))
  for m in range(ny):
    for l in range(nx):
      for v, (sl, tl) in enumerate(_CORNER_ST):
        corners[m * nx + l, v] = (origin[0] + (l + sl) * dx, origin[1] + (m + tl) * dy)
  return corners


def init_refined_periodic_plane(nx,
                                ny,
                                npt,
                                levels,
                                length_x=2.0,
                                length_y=2.0,
                                origin=None,
                                warp=None,
                                wrapped=use_wrapper,
                                calc_smooth_tensor=False,
                                return_mesh_info=False):
  """
  Doubly periodic plane with static 2:1 quadtree refinement and an optional warp.

  Elements are first laid out on a logical, axis-aligned periodic grid; the
  optional ``warp`` then maps logical to physical positions (it must commute
  with the periodic shifts). The vector-component convention matches
  :func:`init_uniform_grid`, including its metric pre-swap.

  Parameters
  ----------
  nx, ny : int
      Root elements in each direction (at least 2 each).
  npt : int
      GLL points per element edge.
  levels : sequence or dict
      Refinement request per root; see :func:`init_quadtree_leaves`. Root
      ``m * nx + l`` is the ``l``-th along ``x`` and ``m``-th along ``y``.
  length_x, length_y : float, default=2.0
      Domain lengths.
  origin : tuple of float, optional
      Lower-left logical corner; defaults to ``(-length_x / 2, -length_y / 2)``
      as in :func:`init_uniform_grid`.
  warp : callable, optional
      ``warp(xy) -> (xy', jacobian)``, e.g. :func:`sinusoidal_warp`.
  wrapped, calc_smooth_tensor, return_mesh_info
      As in :func:`init_refined_cubed_sphere`.

  Returns
  -------
  grid : dict
  dims : frozendict
  info : dict, optional
      ``leaves``, ``root_corners``, ``topology``, ``warp``, ``kind="plane"``.
  """
  if nx < 2 or ny < 2:
    raise ValueError("a periodic refined plane needs at least two roots in each direction")
  if origin is None:
    origin = (-length_x / 2.0, -length_y / 2.0)
  origin = np.asarray(origin, dtype=np.float64)
  root_corners = plane_root_corners(nx, ny, length_x, length_y, origin)
  leaves = init_quadtree_leaves(levels, root_corners.shape[0])
  corners, mids = leaf_corner_and_midpoint_maps(root_corners, leaves)
  logical, logical_jac = mesh_to_cart_bilinear(corners, npt)
  box = np.array([length_x, length_y])
  topology = init_mortar_topology(corners - origin, mids - origin, logical - origin, npt, boxsize=box)

  if warp is None:
    physical, ref_to_planar = logical, logical_jac
  else:
    physical, dwarp = warp(logical)
    ref_to_planar = np.einsum("fijpx,fijxa->fijpa", dwarp, logical_jac)
  mortar = topology if topology["hanging"] else None
  grid, dims = plane_metric_terms_to_grid(physical,
                                          ref_to_planar,
                                          _redundancy_hierarchy(topology),
                                          npt,
                                          calc_smooth_tensor=calc_smooth_tensor,
                                          wrapped=wrapped,
                                          mortar_topology=mortar)
  # same pre-swap as init_uniform_grid: see the comment there
  grid["physical_to_contra"] = _be.np.flip(grid["physical_to_contra"], axis=-1)
  grid["contra_to_physical"] = _be.np.flip(grid["contra_to_physical"], axis=-2)
  if return_mesh_info:
    return grid, dims, {"leaves": leaves, "root_corners": root_corners, "topology": topology,
                        "warp": warp, "origin": origin, "kind": "plane"}
  return grid, dims


def eval_leaf_map(info, elem, s_local, t_local):
  """
  Physical position of a point given in one leaf's local ``(s, t)``.

  Used by tests to evaluate a master element's map at arbitrary edge positions.

  Parameters
  ----------
  info : dict
      ``info`` returned by a refined-grid constructor.
  elem : int
  s_local, t_local : np.ndarray, shape (n,)

  Returns
  -------
  np.ndarray, shape (n, d)
      Unit-sphere Cartesian position (sphere) or warped physical position (plane).
  """
  leaves = {k: v[[elem]] for k, v in info["leaves"].items()}
  s_local, t_local = np.atleast_1d(s_local), np.atleast_1d(t_local)
  s, t = leaf_logical_point(leaves, s_local[np.newaxis, :], t_local[np.newaxis, :])
  roots = np.full(s.size, leaves["root"][0])
  X = eval_root_bilinear(info["root_corners"], roots, s.reshape(-1), t.reshape(-1))
  if info["kind"] == "sphere":
    return X / np.linalg.norm(X, axis=-1, keepdims=True)
  if info["warp"] is not None:
    X, _ = info["warp"](X)
  return X


def gll_edge_parameters(npt):
  """Edge parameters ``sigma = (1 - x) / 2`` of the GLL nodes, increasing with node index."""
  return (1.0 - init_spectral(npt)["gll_points"]) / 2.0
