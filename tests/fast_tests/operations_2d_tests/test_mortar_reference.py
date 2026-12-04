"""
Gate 0 of the mortar AMR plan (``docs/mortar_amr_handoff.md``): the dense NumPy
oracle in ``tests/reference_implementations/mortar_reference.py`` satisfies its
own identities.

These tests are NumPy only and do not touch the active pySEs backend. Later
phases compare pySEs kernels against this oracle, so it must be right first.
"""
import numpy as np
import pytest

from ...reference_implementations import mortar_reference as mr

TOL = 1e-12


def _center(x0, y0, h, lev):
  return (x0, y0) == (1.0, 1.0)


def _l_shape(x0, y0, h, lev):
  return lev == 0 and (x0, y0) in [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0)]


def _two_level(x0, y0, h, lev):
  if lev == 0:
    return 1.0 <= x0 < 3.0 and 1.0 <= y0 < 3.0
  return h == 0.5 and 1.5 <= x0 < 2.5 and 1.5 <= y0 < 2.5


# (label, constructor, expected number of interface DOFs)
MESHES = {
    "conforming": (lambda: mr.Mesh(3, 4, None), 0),
    "one_refined": (lambda: mr.Mesh(3, 4, _center), 12),
    "one_refined_npt5": (lambda: mr.Mesh(3, 5, _center), 16),
    "l_shaped": (lambda: mr.Mesh(4, 4, _l_shape), 24),
    "two_level": (lambda: mr.Mesh(4, 4, _two_level, levels=2), 48),
}
SPHERE_REFINE = (4, 8, 9 + 2, 18 + 6)   # face interior, cube corner, across a cube edge


@pytest.fixture(scope="module", params=list(MESHES))
def mesh_case(request):
  build, n_gamma = MESHES[request.param]
  return request.param, build(), n_gamma


@pytest.fixture(scope="module")
def sphere_mesh():
  return mr.SphereMesh(3, 4, SPHERE_REFINE)


def _interface_dofs(mesh):
  off = mesh.M - np.diag(np.diag(mesh.M))
  return np.where(np.abs(off).sum(axis=1) > 1e-14)[0]


def _projector_errors(mesh, rng):
  """
  Projector identities, relative.

  Returns
  -------
  dict
    Idempotency, W-self-adjointness, ``P 1 = 1`` and mass preservation.
  """
  Wf = mesh.W.flatten()
  P = mesh.P
  x = rng.standard_normal(Wf.size)
  return {
      "idempotent": np.abs(P @ P - P).max(),
      "self_adjoint": np.abs(Wf[:, None] * P - (Wf[:, None] * P).T).max() / Wf.max(),
      "constants": np.abs(P @ np.ones(Wf.size) - 1).max(),
      "mass": abs(Wf @ (P @ x) - Wf @ x) / np.abs(Wf * x).sum(),
  }


def _gd_errors(mesh, rng):
  """
  Discrete divergence theorem (GD_h), relative, with and without the flux correction.

  Returns
  -------
  tuple of float
    ``(uncorrected, corrected, <1, div_c u>)``.
  """
  n = mesh.W.shape
  f = mesh.proj(rng.standard_normal(n))
  u = mesh.proj_vec(rng.standard_normal(n + (2,)))
  scale = np.sqrt(mesh.ip(f, f) * mesh.ipv(u, u)) * mesh.npt**2
  gd0 = abs(mesh.ip(f, mesh.div(u)) + mesh.ipv(u, mesh.grad(f))) / scale
  gd1 = abs(mesh.ip(f, mesh.div(u, True)) + mesh.ipv(u, mesh.grad(f))) / scale
  div_mass = abs(mesh.ip(np.ones(n), mesh.div(u, True))) / scale
  return gd0, gd1, div_mass


def _swe_tendencies(mesh, rng, coriolis=None):
  """
  Rotational shallow-water mass and energy tendencies (section 2.6), relative.

  Parameters
  ----------
  coriolis : np.ndarray, shape (nelem, npt, npt), optional
    Coriolis parameter; zero when omitted.

  Returns
  -------
  tuple of float
    ``(dM/dt, dE/dt with raw products, dE/dt with projected products)``.
  """
  n = mesh.W.shape
  one = np.ones(n)
  h = 2.0 + 0.3 * mesh.proj(rng.standard_normal(n))
  uu = mesh.proj_vec(0.3 * rng.standard_normal(n + (2,)))
  B = 0.5 * np.sum(uu * uu, axis=-1) + h
  hu = h[..., None] * uu
  q = (mesh.vort(uu) + (0.0 if coriolis is None else coriolis)) / h
  E = mesh.ip(one, 0.5 * h * np.sum(uu * uu, axis=-1) + 0.5 * h * h)

  def kx(v):
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)

  def tend(F, G):
    ht = -mesh.proj(mesh.div(F, True))
    ut = -mesh.proj_vec(q[..., None] * kx(F) + mesh.grad(G))
    return abs(mesh.ipv(hu, ut) + mesh.ip(B, ht)) / E, abs(mesh.ip(one, ht)) / mesh.ip(one, h)

  de_raw, _ = tend(hu, B)
  de_proj, dm = tend(mesh.proj_vec(hu), mesh.proj(B))
  return dm, de_raw, de_proj


def _tracer_errors(mesh, rng, trials):
  """
  Bound, mass and ``q = 1`` errors of the flux-corrected tracer assembly (section 2.8).

  Returns
  -------
  dict
    Worst undershoot below 0, overshoot above 1, relative mass error, ``q = 1`` error.
  """
  n = mesh.W.shape
  ta = mr.TracerAssembly(mesh)
  lo, hi = np.zeros(n), np.ones(n)
  out = dict(under=0.0, over=0.0, mass=0.0, one=0.0)
  for _ in range(trials):
    dps = 1.0 + 0.3 * rng.random(n)
    q = (rng.random(n) > 0.6) * rng.random(n)
    qn, _ = ta.assemble(q, dps, lo, hi)
    out["under"] = max(out["under"], -qn.min())
    out["over"] = max(out["over"], qn.max() - 1.0)
    out["mass"] = max(out["mass"], abs(mesh.ip(mesh.proj(dps), qn) - mesh.ip(dps, q)) / mesh.ip(dps, q))
    out["one"] = max(out["one"], np.abs(ta.assemble(np.ones(n), dps, lo, hi)[0] - 1).max())
  return out


def test_interface_dof_count(mesh_case):
  _, mesh, n_gamma = mesh_case
  assert _interface_dofs(mesh).size == n_gamma


def test_projector_identities(mesh_case):
  _, mesh, _ = mesh_case
  errs = _projector_errors(mesh, np.random.default_rng(0))
  assert max(errs.values()) <= TOL, errs


def test_divergence_theorem(mesh_case):
  label, mesh, _ = mesh_case
  gd0, gd1, div_mass = _gd_errors(mesh, np.random.default_rng(1))
  assert gd1 <= TOL
  assert div_mass <= TOL
  if label != "conforming":
    # guards against a vacuous pass: the correction must be doing something
    assert gd0 > 1e-6


def test_shallow_water_conservation(mesh_case):
  label, mesh, _ = mesh_case
  dm, de_raw, de_proj = _swe_tendencies(mesh, np.random.default_rng(2))
  assert dm <= TOL
  assert de_proj <= TOL
  if label != "conforming":
    assert de_raw > 1e-6


def test_tracer_assembly():
  # section K of the reference: one refined element, npt 4 and 5, 200 random trials each
  for npt in (4, 5):
    errs = _tracer_errors(mr.Mesh(3, npt, _center), np.random.default_rng(9 + npt), trials=200)
    assert max(errs.values()) <= TOL, (npt, errs)


def test_sphere_identities(sphere_mesh):
  # section M of the reference: refined cubed sphere with swapped and reversed hanging edges
  m = sphere_mesh
  rng = np.random.default_rng(13)
  assert len(m.type2) == 28
  errs = _projector_errors(m, rng)
  assert max(errs.values()) <= TOL, errs
  gd0, gd1, div_mass = _gd_errors(m, rng)
  assert gd1 <= TOL and div_mass <= TOL and gd0 > 1e-6
  dm, de_raw, de_proj = _swe_tendencies(m, rng, coriolis=2.0 * np.sin(m.lat))
  assert dm <= TOL and de_proj <= TOL and de_raw > 1e-6
  terr = _tracer_errors(m, rng, trials=50)
  assert max(terr.values()) <= TOL, terr
