"""
Gate 3 of the mortar AMR plan: the hanging-edge flux correction of the strong
divergence (``operators.mortar_flux_correction``).

Runs on the active backend and compares with the dense oracle in
``tests/reference_implementations/mortar_reference.py``.
"""
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.mesh_generation.refinement import init_refined_periodic_plane, sinusoidal_warp, hanging_edge_nodes
from pyses.operations_2d.operators import horizontal_divergence, horizontal_gradient
from pyses.operations_2d.local_assembly import project_scalar
from ...context import to_host
from ..mortar_utils import PATTERNS, build_plane_pair, build_sphere_pair, from_reference
from ..ad_tests.probe_utils import probe_forward_reverse, probe_fd_directional

_be = _get_backend()
has_ad = _be.wrapper_type in ("jax", "torch")
requires_ad = pytest.mark.skipif(not has_ad, reason="backend has no AD support")


def _host(x):
  return np.asarray(to_host(x))


def _project_vec(u, grid, dims):
  return _be.np.stack([project_scalar(u[..., k], grid, dims) for k in range(2)], axis=-1)


def _divergence_theorem(grid, dims, f, u):
  """
  Relative defects of (GD_h) and of the discrete mass of the divergence.

  Returns
  -------
  gd : float
      ``|<f, div u>_W + <u, grad f>_W| / (sqrt(<f,f> <u,u>) npt^2)``
  div_mass : float
      ``|<1, div u>_W| / (sqrt(<1,1> <u,u>) npt^2)``
  """
  W = _host(grid["mass_matrix"])
  div = _host(horizontal_divergence(u, grid))
  grad = _host(horizontal_gradient(f, grid))
  f, u = _host(f), _host(u)
  uu = np.sum(W[..., None] * u * u)
  npt2 = dims["npt"]**2
  gd = abs(np.sum(W * f * div) + np.sum(W[..., None] * u * grad)) / (np.sqrt(np.sum(W * f * f) * uu) * npt2)
  div_mass = abs(np.sum(W * div)) / (np.sqrt(np.sum(W) * uu) * npt2)
  return gd, div_mass


@pytest.fixture(scope="module", params=list(PATTERNS))
def pair(request):
  return (request.param,) + build_plane_pair(request.param, wrapped=True)


@pytest.fixture(scope="module")
def sphere_pair():
  return build_sphere_pair(wrapped=True)


def test_divergence_theorem_projected(pair):
  name, grid, dims, *_ = pair
  rng = np.random.default_rng(0)
  f = project_scalar(_be.array(rng.standard_normal(dims["shape"])), grid, dims)
  u = _project_vec(_be.array(rng.standard_normal(dims["shape"] + (2,))), grid, dims)
  gd, div_mass = _divergence_theorem(grid, dims, f, u)
  assert gd <= 1e-12
  assert div_mass <= 1e-13


def test_divergence_theorem_raw_product(pair):
  """``u`` need not be in the constrained space: a nodal product of projected fields."""
  name, grid, dims, *_ = pair
  rng = np.random.default_rng(1)
  f = project_scalar(_be.array(rng.standard_normal(dims["shape"])), grid, dims)
  h = project_scalar(_be.array(rng.standard_normal(dims["shape"])), grid, dims)
  u = h[..., None] * _project_vec(_be.array(rng.standard_normal(dims["shape"] + (2,))), grid, dims)
  gd, div_mass = _divergence_theorem(grid, dims, f, u)
  assert gd <= 1e-12
  assert div_mass <= 1e-13


def test_matches_reference(pair):
  name, grid, dims, info, ref, elem_map = pair
  u = np.random.default_rng(2).standard_normal(ref.W.shape + (2,))
  expected = from_reference(ref.div(u, correct=True), elem_map)
  got = _host(horizontal_divergence(_be.array(from_reference(u, elem_map)), grid))
  assert np.abs(got - expected).max() <= 1e-11 * np.abs(expected).max()


def test_sphere(sphere_pair):
  grid, dims, info, ref, node_map = sphere_pair
  rng = np.random.default_rng(3)
  f = project_scalar(_be.array(rng.standard_normal(dims["shape"])), grid, dims)
  u = _project_vec(_be.array(rng.standard_normal(dims["shape"] + (2,))), grid, dims)
  gd, div_mass = _divergence_theorem(grid, dims, f, u)
  assert gd <= 1e-11
  assert div_mass <= 1e-11
  # agreement with SphereMesh: same mesh, same (lon, lat) component storage
  u_ref = rng.standard_normal(ref.W.shape + (2,))
  expected = ref.div(u_ref, correct=True)[node_map]
  got = _host(horizontal_divergence(_be.array(u_ref[node_map]), grid))
  assert np.abs(got - expected).max() <= 1e-10 * np.abs(expected).max()


def _smooth_errors(nx):
  """Max error of ``P_h div u`` for a smooth field: (on interface DOFs, elsewhere, uniform mesh)."""
  out = []
  for refine in (True, False):
    levels = {}
    if refine:   # a fixed physical square, [0.25, 0.5]^2 in logical coordinates
      levels = {m * nx + l: 1 for m in range(nx) for l in range(nx)
                if 0.25 < (l + 0.5) / nx < 0.5 and 0.25 < (m + 0.5) / nx < 0.5}
    grid, dims, info = init_refined_periodic_plane(nx, nx, 4, levels, 1.0, 1.0, origin=(0.0, 0.0),
                                                   warp=sinusoidal_warp(1.0, 1.0, 0.08), return_mesh_info=True)
    X = _host(grid["physical_coords"])
    k = 2 * np.pi
    px, py = X[..., 0], X[..., 1]
    u = np.stack([np.sin(k * px) * np.cos(k * py), np.cos(k * (px - py))], axis=-1)
    exact = k * np.cos(k * px) * np.cos(k * py) + k * np.sin(k * (px - py))
    err = np.abs(_host(project_scalar(horizontal_divergence(_be.array(u), grid), grid, dims)) - exact)
    if refine:
      # every coincident copy of a hanging-edge node, e.g. a block corner seen by a diagonal neighbour
      cluster = info["topology"]["all_node_cluster"]
      on_interface = np.zeros(dims["shape"], dtype=bool)
      for node in hanging_edge_nodes(info["topology"]):
        on_interface |= cluster == cluster[node]
      out += [err[on_interface].max(), err[~on_interface].max()]
    else:
      out.append(err.max())
  return out


def test_smooth_convergence():
  coarse, fine = _smooth_errors(8), _smooth_errors(32)
  rates = [np.log2(c / f) / 2.0 for c, f in zip(coarse, fine)]
  hanging_rate, elsewhere_rate, uniform_rate = rates
  # one order below the element's own at hanging-edge nodes (d - 1 = 2 for npt = 4)
  assert hanging_rate >= 2.0, rates
  # unaffected elsewhere
  assert elsewhere_rate >= uniform_rate - 0.1, rates
  assert fine[1] <= 1.1 * fine[2], fine


@requires_ad
def test_divergence_ad_probes():
  grid, dims, *_ = build_plane_pair("two_level", wrapped=True)
  u0 = _be.array(np.random.default_rng(4).standard_normal(dims["shape"] + (2,)))

  def fn(u):
    return horizontal_divergence(u, grid)

  probe_forward_reverse(fn, (u0,), what="mortar divergence", rtol=1e-12)
  probe_fd_directional(fn, (u0,), what="mortar divergence")
