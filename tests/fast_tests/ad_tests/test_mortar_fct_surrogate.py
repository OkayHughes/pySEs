"""
The straight-through surrogate of the mortar tracer assembly (``assemble_tracer_fct`` with
``smooth_tau``), on the refined ``ne = 3`` sphere: the same contract as the element limiter's
(``docs/limiter_surrogate.md``).

* the value is the exact assembly's, bitwise;
* forward and reverse mode differentiate the same function (dot-product identity);
* the tangent conserves mass, as the exact one does;
* the tangent is no more expansive than the exact one (both contract in the w-weighted norm);
* on a plateau, where the exact switches flip on roundoff, a 1-ulp input change moves the
  tangent by O(ulp / tau), not O(1).
"""
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.mesh_generation.refinement import init_refined_cubed_sphere
from pyses.operations_2d.local_assembly import project_scalar
from pyses.tracer_transport.mortar_fct import assemble_tracer_fct
from ...context import to_host

_be = _get_backend()
jnp = _be.np
needs_ad = pytest.mark.skipif(_be.wrapper_type not in ("jax", "torch"), reason="backend has no AD support")

TAU = 1e-8
NLEV = 2


def _host(x):
  return np.asarray(to_host(x), dtype=float)


@pytest.fixture(scope="module")
def sphere():
  return init_refined_cubed_sphere(3, 4, {4: 1, 8: 1, 20: 1})


def _inputs(grid, dims, kind, seed=3):
  """
  ``active``: sparse random q with per-element bounds equal to its own min and max (limiting
  active, bounds tied by construction). ``plateau``: q = 0.1 to within 1e-12, bounds from an
  independent draw, so every Zalesak switch sits within roundoff of its threshold.
  """
  rng = np.random.default_rng(seed)
  shape = dims["shape"] + (NLEV,)
  dps = 1.0 + 0.3 * rng.random(shape)
  if kind == "active":
    q = (rng.random(shape) > 0.6) * rng.random(shape)
    lo, hi = q.min(axis=(1, 2)), q.max(axis=(1, 2))
  else:
    q = 0.1 + 1e-12 * rng.standard_normal(shape)
    ref = 0.1 + 1e-12 * rng.standard_normal(shape)
    lo = np.minimum(ref.min(axis=(1, 2)), q.min(axis=(1, 2)))
    hi = np.maximum(ref.max(axis=(1, 2)), q.max(axis=(1, 2)))
  dpn = np.stack([_host(project_scalar(_be.array(dps[..., k]), grid, dims)) for k in range(NLEV)], -1)
  return q, dps, lo, hi, dpn


def _fn(grid, dims, dps, dpn, tau):
  return lambda q, lo, hi: assemble_tracer_fct(q, _be.array(dps), lo, hi, _be.array(dpn), grid, dims,
                                               smooth_tau=tau)


@pytest.mark.parametrize("kind", ["active", "plateau"])
def test_value_is_exact_bitwise(sphere, kind):
  grid, dims = sphere
  q, dps, lo, hi, dpn = _inputs(grid, dims, kind)
  primals = (_be.array(q), _be.array(lo), _be.array(hi))
  np.testing.assert_array_equal(_host(_fn(grid, dims, dps, dpn, TAU)(*primals)),
                                _host(_fn(grid, dims, dps, dpn, None)(*primals)))


@needs_ad
@pytest.mark.parametrize("kind", ["active", "plateau"])
def test_forward_reverse_identity(sphere, kind):
  grid, dims = sphere
  q, dps, lo, hi, dpn = _inputs(grid, dims, kind)
  rng = np.random.default_rng(5)
  primals = (_be.array(q), _be.array(lo), _be.array(hi))
  tangents = tuple(_be.array(rng.standard_normal(np.shape(a))) for a in (q, lo, hi))
  fn = _fn(grid, dims, dps, dpn, TAU)
  _, jv = _be.jvp(fn, primals, tangents)
  _, pull = _be.vjp(fn, *primals)
  w = rng.standard_normal(q.shape)
  lhs = float(np.vdot(w, _host(jv)))
  rhs = sum(float(np.vdot(_host(c), _host(t))) for c, t in zip(pull(_be.array(w)), tangents))
  assert np.all(np.isfinite(_host(jv)))
  assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs), 1.0), (lhs, rhs)


def _tangent_stats(grid, dims, kind, tau, n=20):
  """Ratios |J v|_w / |v|_w and relative mass errors of the tangent, for q tangents."""
  q, dps, lo, hi, dpn = _inputs(grid, dims, kind)
  W = _host(grid["mass_matrix"])[..., None]
  fn = _fn(grid, dims, dps, dpn, tau)
  primals = (_be.array(q), _be.array(lo), _be.array(hi))
  zeros = (_be.array(np.zeros_like(lo)), _be.array(np.zeros_like(hi)))
  rng = np.random.default_rng(7)
  ratios, mass_err = [], []
  for _ in range(n):
    v = rng.standard_normal(q.shape)
    _, jv = _be.jvp(fn, primals, (_be.array(v),) + zeros)
    jv = _host(jv)
    ratios.append(np.sqrt(np.sum(W * jv**2 / dpn)) / np.sqrt(np.sum(W * dps * v**2)))
    mass_err.append(abs(np.sum(W * jv) - np.sum(W * dps * v)) / np.sum(np.abs(W * dps * v)))
  return np.array(ratios), np.array(mass_err)


@needs_ad
@pytest.mark.parametrize("kind", ["active", "plateau"])
def test_tangent_conserves_mass_and_is_non_expansive(sphere, kind):
  # Measured (torch, refined ne = 3): exact max ratio 0.932 / 0.934, surrogate 0.931 / 0.930;
  # mass errors 2e-17 to 3e-17 for both.
  grid, dims = sphere
  exact, _ = _tangent_stats(grid, dims, kind, None)
  ratios, mass_err = _tangent_stats(grid, dims, kind, TAU)
  assert mass_err.max() <= 1e-14, mass_err.max()
  assert ratios.max() <= 1.0, ratios.max()
  assert ratios.max() <= exact.max() * (1.0 + 1e-2), (ratios.max(), exact.max())


@needs_ad
def test_tangent_ulp_stable_on_plateau(sphere):
  # Measured (torch): a 1-ulp change of q moves J.v by 6.3e-7 with the exact switches and
  # 5.1e-11 with the surrogate (O(ulp / tau)).
  grid, dims = sphere
  q, dps, lo, hi, dpn = _inputs(grid, dims, "plateau")
  rng = np.random.default_rng(11)
  tangents = tuple(_be.array(rng.standard_normal(np.shape(a))) for a in (q, lo, hi))
  up = rng.random(q.shape) < 0.5
  q_ulp = np.where(up, np.nextafter(q, np.inf), np.nextafter(q, -np.inf))
  fn = _fn(grid, dims, dps, dpn, TAU)
  base = _host(_be.jvp(fn, (_be.array(q), _be.array(lo), _be.array(hi)), tangents)[1])
  moved = _host(_be.jvp(fn, (_be.array(q_ulp), _be.array(lo), _be.array(hi)), tangents)[1])
  assert np.linalg.norm(moved - base) / np.linalg.norm(base) <= 1e-9
