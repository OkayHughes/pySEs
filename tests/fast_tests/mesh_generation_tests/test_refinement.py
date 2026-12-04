"""
Gate 1 of the mortar AMR plan: refined meshes (``pyses.mesh_generation.refinement``).

Host-side NumPy only: grids are built with ``wrapped=False``.
"""
import numpy as np
import pytest

from pyses.mesh_generation.element_local_metric import init_quasi_uniform_grid_elem_local
from pyses.mesh_generation.mortar_tables import coincidence_pairs, edge_node_indices
from pyses.mesh_generation.mesh_definitions import TOP_EDGE, LEFT_EDGE, RIGHT_EDGE, BOTTOM_EDGE
from pyses.mesh_generation.refinement import (init_refined_cubed_sphere, init_refined_periodic_plane,
                                              init_quadtree_leaves, eval_leaf_map, gll_edge_parameters,
                                              _sphere_root_corners)
from pyses.mesh_generation.spherical_coord_utils import unit_sphere_to_cart_coords
from pyses.operations_2d.horizontal_grid import shard_grid, make_grid_mpi_ready
from pyses.mpi.global_assembly import project_scalar_global
from ..mortar_utils import PATTERNS, build_plane_pair

# face-interior element, a cube-corner element, and an element next to a cube edge
SPHERE_LEVELS = {4: 1, 8: 1, 20: 1}


def _master_edge_st(edge, sig):
  """Local (s, t) of a point at edge parameter ``sig`` on an element edge."""
  zero, one = np.zeros_like(sig), np.ones_like(sig)
  return {TOP_EDGE: (sig, zero), LEFT_EDGE: (zero, sig), RIGHT_EDGE: (one, sig), BOTTOM_EDGE: (sig, one)}[edge]


def _positions(grid, info):
  """Node positions: unit-sphere Cartesian (sphere) or physical (plane)."""
  coords = np.asarray(grid["physical_coords"])
  if info["kind"] == "sphere":
    return unit_sphere_to_cart_coords(coords)
  return coords


def _periodic_diff(a, b, info):
  diff = a - b
  if info["kind"] == "plane":
    box = np.array([info["root_corners"][:, :, 0].max() - info["origin"][0],
                    info["root_corners"][:, :, 1].max() - info["origin"][1]])
    diff = diff - box * np.rint(diff / box)
  return diff


def _slave_position_error(grid, info):
  """Max over slave nodes of |slave position - master map at tau| / master edge length."""
  topo = info["topology"]
  npt = topo["npt"]
  sigma = gll_edge_parameters(npt)
  pos = _positions(grid, info)
  worst = 0.0
  for (me, medge, se, sedge, s0, s1) in topo["hanging"]:
    tau = s0 + (s1 - s0) * sigma
    s, t = _master_edge_st(medge, tau)
    expected = eval_leaf_map(info, me, s, t)
    si, sj, _ = edge_node_indices(sedge, npt)
    actual = pos[se, si, sj]
    mi, mj, _ = edge_node_indices(medge, npt)
    length = np.linalg.norm(_periodic_diff(pos[me, mi[-1], mj[-1]], pos[me, mi[0], mj[0]], info))
    worst = max(worst, np.abs(_periodic_diff(actual, expected, info)).max() / length)
  return worst


def _coincidence_error(grid, info):
  """Max distance between coincident unconstrained copies, relative to the smallest element edge."""
  gid = info["topology"]["gid"]
  pos = _positions(grid, info)
  pairs = np.array(coincidence_pairs(np.where(gid >= 0, gid, -1)))
  a, b = pairs[:, 0], pairs[:, 1]
  diff = _periodic_diff(pos[a[:, 0], a[:, 1], a[:, 2]], pos[b[:, 0], b[:, 1], b[:, 2]], info)
  edge = np.linalg.norm(_periodic_diff(pos[:, -1, 0], pos[:, 0, 0], info), axis=-1).min()
  return np.abs(diff).max() / edge


@pytest.fixture(scope="module", params=list(PATTERNS))
def plane_pair(request):
  return (request.param,) + build_plane_pair(request.param)


@pytest.fixture(scope="module")
def sphere_case():
  return init_refined_cubed_sphere(3, 4, SPHERE_LEVELS, wrapped=False, return_mesh_info=True)


def test_quadtree_leaves():
  fine_corner = np.zeros((4, 4), dtype=int)
  fine_corner[2:, 2:] = 2
  leaves = init_quadtree_leaves({1: 1, 2: fine_corner}, 3)
  assert list(leaves["root"]) == [0, 1, 1, 1, 1] + [2] * 7
  assert list(leaves["level"]) == [0, 1, 1, 1, 1] + [1, 1, 1, 2, 2, 2, 2]
  assert list(leaves["ix"][-4:]) == [2, 3, 2, 3] and list(leaves["iy"][-4:]) == [2, 2, 3, 3]
  with pytest.raises(ValueError):
    init_quadtree_leaves({0: np.full((2, 2), 2)}, 1)


def test_plane_area():
  for name in PATTERNS:
    nb = PATTERNS[name][0]
    grid, dims, *_ = build_plane_pair(name, warp=False)
    assert abs(np.sum(grid["mass_matrix"]) - nb * nb) / (nb * nb) <= 1e-13


def test_plane_matches_reference(plane_pair):
  name, grid, dims, info, ref, elem_map = plane_pair
  pos = np.asarray(grid["physical_coords"])
  assert np.abs(pos - ref.phys[elem_map]).max() <= 1e-12
  # same constrained nodes, same constraint rows
  ours = info["topology"]["constraints"]
  inv = np.argsort(elem_map)
  theirs = {(int(inv[e]), i, j): v for (e, i, j), v in ref.constraint.items()}
  assert set(ours) == set(theirs)
  # compare rows as functionals of global DOFs: a fine corner on two slave edges
  # has two valid (unit-row) masters, and either may be recorded
  npt = dims["npt"]
  gid = info["topology"]["gid"]
  for node, (me, medge, wts) in ours.items():
    m_ref, w_ref = theirs[node]
    mi, mj, _ = edge_node_indices(medge, npt)
    row = {}
    for k in range(npt):
      row[gid[me, mi[k], mj[k]]] = row.get(gid[me, mi[k], mj[k]], 0.0) + wts[k]
    row_ref = {}
    for a, b in zip(*np.nonzero(w_ref)):
      g = gid[inv[m_ref], a, b]
      row_ref[g] = row_ref.get(g, 0.0) + w_ref[a, b]
    keys = set(row) | set(row_ref)
    assert max(abs(row.get(k, 0.0) - row_ref.get(k, 0.0)) for k in keys) <= 1e-13


def test_interface_dof_count(plane_pair):
  name, grid, dims, info, ref, elem_map = plane_pair
  n_gamma = PATTERNS[name][-1]
  if n_gamma == 0:
    assert "mortar" not in grid
  else:
    assert grid["mortar"]["gamma_mass_inv"].shape == (n_gamma, n_gamma)


def test_plane_slave_positions(plane_pair):
  name, grid, dims, info, ref, elem_map = plane_pair
  if info["topology"]["hanging"]:
    assert _slave_position_error(grid, info) <= 1e-12
  assert _coincidence_error(grid, info) <= 1e-12


def test_sphere_slave_positions(sphere_case):
  grid, dims, info = sphere_case
  assert len(info["topology"]["hanging"]) > 0
  assert _slave_position_error(grid, info) <= 1e-12
  assert _coincidence_error(grid, info) <= 1e-12


def test_sphere_unrefined_matches_quasi_uniform():
  grid, dims = init_refined_cubed_sphere(3, 4, {}, wrapped=False)
  base, base_dims = init_quasi_uniform_grid_elem_local(3, 4, wrapped=False)
  assert "mortar" not in grid
  assert dims == base_dims
  for key in ("physical_coords", "contra_to_physical", "metric_determinant", "mass_matrix"):
    assert np.array_equal(np.asarray(grid[key]), np.asarray(base[key])), key
  assert np.allclose(grid["mass_matrix_denominator"], base["mass_matrix_denominator"], rtol=1e-14, atol=0)
  assert set(map(tuple, grid["vertex_redundancy"])) == set(map(tuple, base["vertex_redundancy"]))


def test_edge_balance_violation_raises():
  with pytest.raises(ValueError, match="balance"):
    init_refined_periodic_plane(4, 4, 4, {5: 2}, wrapped=False)


def test_pole_hanging_edge_raises():
  # nx = 2: the poles are element corners; refining an element at a pole makes
  # hanging edges that end on it
  corners = _sphere_root_corners(2, 4)
  at_pole = np.flatnonzero(np.any(np.abs(np.abs(corners[..., 2]) - 1.0) < 1e-12, axis=1))
  with pytest.raises(ValueError, match="pole"):
    init_refined_cubed_sphere(2, 4, {int(at_pole[0]): 1}, wrapped=False)


def test_parallel_paths_refuse_mortar(sphere_case):
  grid, dims, _ = sphere_case
  with pytest.raises(NotImplementedError):
    shard_grid(grid, dims)
  with pytest.raises(NotImplementedError):
    make_grid_mpi_ready(grid, dims, 0)
  with pytest.raises(NotImplementedError):
    project_scalar_global([grid["mass_matrix"]], grid, dims)
