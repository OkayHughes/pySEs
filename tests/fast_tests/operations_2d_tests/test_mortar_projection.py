"""
Gate 2 of the mortar AMR plan: the mortar projector ``P_h = S (S^T W S)^-1 S^T W``.

Runs on the active backend. pySEs results are compared with the dense oracle in
``tests/reference_implementations/mortar_reference.py``.
"""
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.mesh_generation.refinement import init_refined_cubed_sphere
from pyses.operations_2d.local_assembly import (project_scalar, project_scalar_sparse, minmax_scalar,
                                              init_mortar_projection_matrix)
from ...context import to_host
from ..mortar_utils import PATTERNS, build_plane_pair, to_reference, from_reference
from ..ad_tests.probe_utils import probe_forward_reverse, probe_fd_directional

_be = _get_backend()
has_ad = _be.wrapper_type in ("jax", "torch")
requires_ad = pytest.mark.skipif(not has_ad, reason="backend has no AD support")
TOL = 1e-12
REFINED = [name for name in PATTERNS if PATTERNS[name][-1] > 0]


@pytest.fixture(scope="module", params=list(PATTERNS))
def pair(request):
  return (request.param,) + build_plane_pair(request.param, wrapped=True)


@pytest.fixture(scope="module")
def sphere():
  return init_refined_cubed_sphere(3, 4, {4: 1, 8: 1, 20: 1}, wrapped=True)


def _proj(f, grid, dims):
  return np.asarray(to_host(project_scalar(_be.array(f), grid, dims)))


def _ip(f, g, W):
  return float(np.sum(W * f * g))


def _identity_errors(grid, dims, rng):
  W = np.asarray(to_host(grid["mass_matrix"]))
  f, g = rng.standard_normal(W.shape), rng.standard_normal(W.shape)
  Pf, Pg = _proj(f, grid, dims), _proj(g, grid, dims)
  scale = np.sqrt(_ip(f, f, W) * _ip(g, g, W))
  return {
      "idempotent": np.abs(_proj(Pf, grid, dims) - Pf).max() / np.abs(Pf).max(),
      "self_adjoint": abs(_ip(Pf, g, W) - _ip(f, Pg, W)) / scale,
      "constants": np.abs(_proj(np.ones(W.shape), grid, dims) - 1.0).max(),
      "mass": abs(_ip(Pf, 1.0, W) - _ip(f, 1.0, W)) / _ip(np.abs(f), 1.0, W),
  }


def test_matches_reference(pair):
  name, grid, dims, info, ref, elem_map = pair
  f = np.random.default_rng(0).standard_normal(ref.W.shape)
  expected = from_reference(ref.proj(f), elem_map)
  got = _proj(from_reference(f, elem_map), grid, dims)
  assert np.abs(got - expected).max() <= TOL * np.abs(expected).max()


def test_projector_identities(pair):
  name, grid, dims, *_ = pair
  errs = _identity_errors(grid, dims, np.random.default_rng(1))
  assert max(errs.values()) <= TOL, errs


def test_sparse_matrix_matches_reference(pair):
  name, grid, dims, info, ref, elem_map = pair
  if "mortar" not in grid:
    pytest.skip("conforming grid: the sparse path is the existing DSS matrix")
  P = init_mortar_projection_matrix(grid)
  f = np.random.default_rng(2).standard_normal(ref.W.shape)
  got = project_scalar_sparse(from_reference(f, elem_map), grid, P)
  assert np.abs(got - from_reference(ref.proj(f), elem_map)).max() <= TOL * np.abs(f).max()


def test_sphere_identities(sphere):
  grid, dims = sphere
  errs = _identity_errors(grid, dims, np.random.default_rng(3))
  assert max(errs.values()) <= TOL, errs


def test_minmax_element_constant(pair):
  """Element-wise constant input: the max over every element touching a node, including across hanging edges."""
  name, grid, dims, info, ref, elem_map = pair
  vals = np.random.default_rng(4).standard_normal(dims["num_elem"])
  f = np.broadcast_to(vals[:, None, None], dims["shape"]).copy()
  got = np.asarray(to_host(minmax_scalar(_be.array(f), grid, dims, max=True)))
  elem_max = got.max(axis=(1, 2))
  # brute force: neighbours share a point (corner) or a hanging edge
  topo = info["topology"]
  for e in range(dims["num_elem"]):
    touching = [o for o in range(dims["num_elem"])
                if np.any(np.isin(topo["all_node_cluster"][o], topo["all_node_cluster"][e]))]
    touching += [h[0] for h in topo["hanging"] if h[2] == e] + [h[2] for h in topo["hanging"] if h[0] == e]
    assert elem_max[e] == pytest.approx(vals[touching].max(), abs=0), (e, name)


@requires_ad
@pytest.mark.parametrize("name", REFINED[:2])
def test_projector_ad_probes(name):
  grid, dims, *_ = build_plane_pair(name, wrapped=True)
  f0 = _be.array(np.random.default_rng(5).standard_normal(dims["shape"]))

  def fn(f):
    return project_scalar(f, grid, dims)

  probe_forward_reverse(fn, (f0,), what="mortar project_scalar", rtol=1e-12)
  probe_fd_directional(fn, (f0,), what="mortar project_scalar")
