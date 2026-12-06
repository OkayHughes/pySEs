"""
Gate 5, tracer assembly (``docs/mortar_amr_handoff.md`` section 2.8): the
bound-preserving flux-corrected assembly against the reference's
``TracerAssembly.assemble``, and its guarantees on random data.
"""
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.operations_2d.local_assembly import project_scalar
from pyses.tracer_transport.mortar_fct import assemble_tracer_fct
from pyses.mesh_generation.refinement import init_refined_cubed_sphere
from ....context import to_host
from ...mortar_utils import PATTERNS, build_plane_pair, build_sphere_pair, to_reference
from ...ad_tests.probe_utils import probe_forward_reverse, probe_fd_directional
from ....reference_implementations import mortar_reference as mr

_be = _get_backend()
jnp = _be.np
has_ad = _be.wrapper_type in ("jax", "torch")

REFINED = [name for name in PATTERNS if name != "conforming"]


def _host(x):
  return np.asarray(to_host(x))


def _assemble(q, dps, lo, hi, grid, dims, num_iter=8):
  """2-D NumPy inputs -> q_new (2-D NumPy), through the 3-D entry point with one level."""
  dpn = _host(project_scalar(_be.array(dps), grid, dims))
  mass = assemble_tracer_fct(_be.array(q[..., None]), _be.array(dps[..., None]), _be.array(lo[:, None]),
                             _be.array(hi[:, None]), _be.array(dpn[..., None]), grid, dims, num_iter=num_iter)
  return _host(mass)[..., 0] / dpn, dpn


def _random(rng, shape):
  dps = 1.0 + 0.3 * rng.random(shape)
  q = (rng.random(shape) > 0.6) * rng.random(shape)
  return dps, q


@pytest.mark.parametrize("name", REFINED)
def test_matches_reference_plane(name):
  grid, dims, _, ref, elem_map = build_plane_pair(name, wrapped=True)
  ta = mr.TracerAssembly(ref)
  rng = np.random.default_rng(1)
  worst = 0.0
  for trial in range(4):
    dps, q = _random(rng, dims["shape"])
    if trial % 2 == 0:
      lo, hi = np.zeros(dims["num_elem"]), np.ones(dims["num_elem"])
    else:
      # tight per-element bounds that q satisfies: limiting is active
      lo, hi = q.min(axis=(1, 2)), q.max(axis=(1, 2))
    q_new, _ = _assemble(q, dps, lo, hi, grid, dims)
    bc = np.broadcast_to
    q_ref, _ = ta.assemble(to_reference(q, elem_map, ref), to_reference(dps, elem_map, ref),
                           to_reference(bc(lo[:, None, None], q.shape), elem_map, ref),
                           to_reference(bc(hi[:, None, None], q.shape), elem_map, ref))
    worst = max(worst, np.abs(to_reference(q_new, elem_map, ref) - q_ref).max())
  assert worst <= 1e-11, worst


def test_matches_reference_sphere():
  grid, dims, _, ref, node_map = build_sphere_pair(wrapped=True)
  ta = mr.TracerAssembly(ref)
  rng = np.random.default_rng(2)
  worst = 0.0
  for trial in range(4):
    dps, q = _random(rng, dims["shape"])
    lo, hi = (q.min(axis=(1, 2)), q.max(axis=(1, 2))) if trial % 2 else (np.zeros(dims["num_elem"]),
                                                                          np.ones(dims["num_elem"]))
    q_new, _ = _assemble(q, dps, lo, hi, grid, dims)
    # scatter the pySEs arrays into the reference layout
    shape_ref = ref.W.shape

    def to_ref(f):
      out = np.zeros(shape_ref)
      out[node_map] = f
      return out
    bc = np.broadcast_to
    q_ref, _ = ta.assemble(to_ref(q), to_ref(dps), to_ref(bc(lo[:, None, None], q.shape)),
                           to_ref(bc(hi[:, None, None], q.shape)))
    worst = max(worst, np.abs(q_ref[node_map] - q_new).max())
  assert worst <= 1e-11, worst


@pytest.fixture(scope="module")
def sphere():
  return init_refined_cubed_sphere(3, 4, {4: 1, 8: 1, 20: 1})


def test_guarantees_random(sphere):
  """Bounds, exact mass and q = 1, three levels with different data, element bounds active."""
  grid, dims = sphere
  rng = np.random.default_rng(3)
  nlev = 3
  shape = dims["shape"] + (nlev,)
  W = _host(grid["mass_matrix"])
  dps = 1.0 + 0.3 * rng.random(shape)
  q = (rng.random(shape) > 0.6) * rng.random(shape)
  lo, hi = q.min(axis=(1, 2)), q.max(axis=(1, 2))
  dpn = np.stack([_host(project_scalar(_be.array(dps[..., k]), grid, dims)) for k in range(nlev)], -1)
  args = (_be.array(dps), _be.array(lo), _be.array(hi), _be.array(dpn), grid, dims)
  mass, alpha = assemble_tracer_fct(_be.array(q), *args, diagnostics=True)
  # every node within the bounds of the unknowns it combines
  _, _, _, violation = assemble_tracer_fct(_be.array(q), *args, diagnostics="sums")
  assert float(_host(violation)) <= 1e-12
  q_new = _host(mass) / dpn
  # bounds: every node of every element within the union of the bounds of the
  # elements around it (the stencil); the global [min lo, max hi] is implied
  assert q_new.min() >= lo.min() - 1e-12
  assert q_new.max() <= hi.max() + 1e-12
  mass_in = np.sum(W[..., None] * dps * q, axis=(0, 1, 2))
  mass_out = np.sum(W[..., None] * _host(mass), axis=(0, 1, 2))
  assert np.abs(mass_out - mass_in).max() <= 1e-14 * mass_in.max()
  # q = 1 with bounds that contain it, as the model's relaxed bounds always do
  ones_args = (_be.array(dps), _be.array(np.minimum(lo, 1.0)), _be.array(np.maximum(hi, 1.0)),
               _be.array(dpn), grid, dims)
  ones = _host(assemble_tracer_fct(_be.array(np.ones(shape)), *ones_args)) / dpn
  assert np.abs(ones - 1.0).max() <= 1e-12
  # continuity: the result is in the constrained space
  for k in range(nlev):
    assert np.abs(_host(project_scalar(_be.array(q_new[..., k]), grid, dims)) - q_new[..., k]).max() <= 1e-12
  # the limiter was active, and the plain projector would have left the bounds
  assert 0.0 < float(_host(alpha)) < 1.0
  raw = np.stack([_host(project_scalar(_be.array(dps[..., k] * q[..., k]), grid, dims)) for k in range(nlev)], -1)
  assert (raw / dpn).min() < -1e-3


def test_local_bounds(sphere):
  """Per-node bound: q_new at each unknown within the bounds of its stencil's elements."""
  grid, dims = sphere
  rng = np.random.default_rng(4)
  shape = dims["shape"] + (1,)
  dps = 1.0 + 0.3 * rng.random(shape)
  q = rng.random(shape)
  lo, hi = q.min(axis=(1, 2)), q.max(axis=(1, 2))
  dpn = _host(project_scalar(_be.array(dps[..., 0]), grid, dims))[..., None]
  q_new = _host(assemble_tracer_fct(_be.array(q), _be.array(dps), _be.array(lo), _be.array(hi),
                                    _be.array(dpn), grid, dims)) / dpn
  # the stencil of any node is contained in the min/max neighbourhood (minmax_triple):
  # check against element bounds gathered over every element touching the node
  mortar = grid["mortar"]
  _, rows, cols = mortar["minmax_triple"]
  rows = [_host(r) for r in rows]
  cols = [_host(c) for c in cols]
  node_lo = np.broadcast_to(lo[:, None, None, 0], dims["shape"]).copy()
  node_hi = np.broadcast_to(hi[:, None, None, 0], dims["shape"]).copy()
  for _ in range(2):   # two hops: slave nodes reach the master edge's full stencil
    np.minimum.at(node_lo, tuple(rows), node_lo[tuple(cols)])
    np.maximum.at(node_hi, tuple(rows), node_hi[tuple(cols)])
    elem_lo = node_lo.min(axis=(1, 2), keepdims=True)
    elem_hi = node_hi.max(axis=(1, 2), keepdims=True)
    node_lo = np.broadcast_to(elem_lo, dims["shape"]).copy()
    node_hi = np.broadcast_to(elem_hi, dims["shape"]).copy()
  assert (q_new[..., 0] >= node_lo - 1e-12).all()
  assert (q_new[..., 0] <= node_hi + 1e-12).all()


@pytest.mark.parametrize("name", ["one_refined", "l_shaped"])
def test_smooth_field_unchanged(name):
  grid, dims, _, ref, elem_map = build_plane_pair(name, wrapped=True)
  phys = _host(grid["physical_coords"])
  k = 2 * np.pi / ref.nb
  smooth = 0.5 + 0.4 * np.sin(k * phys[..., 0]) * np.cos(k * phys[..., 1])
  smooth = _host(project_scalar(_be.array(smooth), grid, dims))
  ones = np.ones(dims["shape"])
  q_new, _ = _assemble(smooth, ones, np.zeros(dims["num_elem"]), np.ones(dims["num_elem"]), grid, dims)
  assert np.abs(q_new - smooth).max() <= 1e-8


@pytest.mark.skipif(not has_ad, reason="backend has no AD support")
def test_ad_probes(sphere):
  grid, dims = sphere
  rng = np.random.default_rng(5)
  shape = dims["shape"] + (2,)
  dps = 1.0 + 0.3 * rng.random(shape)
  q = 0.2 + 0.6 * rng.random(shape)
  # loose bounds: the limiter's switches are away from equality
  lo, hi = np.zeros(shape[:1] + (2,)), np.ones(shape[:1] + (2,))
  dpn = np.stack([_host(project_scalar(_be.array(dps[..., k]), grid, dims)) for k in range(2)], -1)

  def fn(q_star, d_mass_star):
    return assemble_tracer_fct(q_star, d_mass_star, _be.array(lo), _be.array(hi), _be.array(dpn), grid, dims)

  args = (_be.array(q), _be.array(dps))
  probe_forward_reverse(fn, args, what="mortar tracer assembly", rtol=1e-10)
  probe_fd_directional(fn, args, what="mortar tracer assembly")
