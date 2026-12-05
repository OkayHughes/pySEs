"""
Gate 4 of the mortar AMR plan: energy-conserving shallow water on a refined
cubed sphere (``docs/mortar_amr_handoff.md`` section 2.6).

A single-layer state is a Williamson TC2 flow plus random constrained
perturbations of the depth, the wind and the topography. With ``rho = 1`` the
layer mass is ``d_mass = g h`` and ``phi = d_mass + phi_surf``, so the energy
is ``E = <1, d_mass |u|^2 / 2 + d_mass^2 / 2 + d_mass phi_surf>_W`` and

``dE/dt = <|u|^2 / 2 + phi, d(d_mass)/dt>_W + <d_mass u, du/dt>_W``.
"""
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.mesh_generation.refinement import init_refined_cubed_sphere
from pyses.dynamical_cores.mass_coordinate import init_vertical_grid
from pyses.dynamical_cores.model_info import models
from pyses.dynamical_cores.physics_config import init_physics_config
from pyses.dynamical_cores.time_stepping import dynamics_tendency
from pyses.analytic_initialization.williamson_init import (init_williamson_steady_state_config,
                                                           init_williamson_steady_state_state)
from pyses.operations_2d.local_assembly import project_scalar
from pyses.dynamical_cores.shallow_water_3d import explicit_terms
from ...context import to_host
from ..ad_tests.probe_utils import probe_forward_reverse, probe_fd_directional

_be = _get_backend()
jnp = _be.np
has_ad = _be.wrapper_type in ("jax", "torch")
requires_ad = pytest.mark.skipif(not has_ad, reason="backend has no AD support")

# face interior, cube corner and cube edge; no hanging edge touches a pole
LEVELS = {4: 1, 8: 1, 20: 1}


def _host(x):
  return np.asarray(to_host(x))


def _setup(levels, seed=0, plane=False):
  """
  Refined ``ne = 3`` sphere (or refined periodic f-plane) and a random constrained single-layer state.

  Returns
  -------
  grid, dims, v_grid, physics_config
  dynamics, static_forcing : dict
      The perturbed state.
  """
  b_coeffs = jnp.linspace(0.0, 1.0, 2)
  if plane:
    # 4 x 4 roots of 500 km on a warped f-plane; radius 1 because the coordinates are metres
    from pyses.mesh_generation.refinement import init_refined_periodic_plane, sinusoidal_warp
    from pyses.dynamical_cores.shallow_water_3d.shallow_water_state import init_model_struct
    length = 2.0e6
    grid, dims = init_refined_periodic_plane(4, 4, 4, levels, length, length,
                                             warp=sinusoidal_warp(length, length, 0.08 * length / 4))
    model = models.shallow_water_f_plane
    v_grid = init_vertical_grid(jnp.zeros_like(b_coeffs), b_coeffs, 0.0, model)
    physics_config = init_physics_config(model, radius_earth=1.0)
    ones = np.ones(dims["shape"] + (1,))
    state = init_model_struct(_be.array(np.zeros(dims["shape"] + (1, 2))), _be.array(9.81 * 5000.0 * ones),
                              _be.array(np.zeros(dims["shape"])), {}, grid, dims, physics_config, model)
  else:
    grid, dims = init_refined_cubed_sphere(3, 4, levels)
    model = models.shallow_water
    v_grid = init_vertical_grid(jnp.zeros_like(b_coeffs), b_coeffs, 0.0, model)
    physics_config = init_physics_config(model)
    physics_config["alpha"] = np.pi / 4
    state = init_williamson_steady_state_state(grid, v_grid, physics_config,
                                               init_williamson_steady_state_config(physics_config), dims, model)
  rng = np.random.default_rng(seed)

  def proj(shape_extra=()):
    return _host(project_scalar(_be.array(rng.standard_normal(dims["shape"])), grid, dims))

  dynamics = dict(state["dynamics"])
  static_forcing = dict(state["static_forcing"])
  d_mass = _host(dynamics["d_mass"])
  scale = d_mass.mean()
  d_mass = d_mass + 0.1 * scale * proj()[..., None]
  wind = _host(dynamics["horizontal_wind"]) + 10.0 * np.stack([proj(), proj()], axis=-1)[..., None, :]
  dynamics["d_mass"] = _be.array(d_mass)
  dynamics["horizontal_wind"] = _be.array(wind)
  static_forcing["phi_surf"] = _be.array(0.05 * scale * proj())
  return grid, dims, v_grid, physics_config, dynamics, static_forcing


def _model(grid):
  # physical coordinates are metres on the plane and radians on the sphere
  return models.shallow_water_f_plane if _host(grid["physical_coords"]).max() > 10.0 else models.shallow_water


def _tendency(dynamics, static_forcing, grid, dims, v_grid, physics_config, model=None):
  model = _model(grid) if model is None else model
  tend, _ = dynamics_tendency(dynamics, static_forcing, grid, v_grid, physics_config, dims, model)
  return tend


def _budgets(grid, dynamics, static_forcing, tend):
  """Relative ``dE/dt`` and ``dM/dt`` (each over the sum of the magnitudes of its terms)."""
  W = _host(grid["mass_matrix"])
  d_mass = _host(dynamics["d_mass"])[..., 0]
  wind = _host(dynamics["horizontal_wind"])[..., 0, :]
  phi_surf = _host(static_forcing["phi_surf"])
  d_mass_tend = _host(tend["d_mass"])[..., 0]
  wind_tend = _host(tend["horizontal_wind"])[..., 0, :]
  bernoulli = 0.5 * np.sum(wind * wind, axis=-1) + d_mass + phi_surf
  t_mass = W * bernoulli * d_mass_tend
  t_wind = W * d_mass * np.sum(wind * wind_tend, axis=-1)
  de_dt = abs(t_mass.sum() + t_wind.sum()) / (np.abs(t_mass).sum() + np.abs(t_wind).sum())
  dm_dt = abs(np.sum(W * d_mass_tend)) / np.sum(np.abs(W * d_mass_tend))
  return de_dt, dm_dt


# the plane pattern is the reference's L-shaped block of roots
PLANE_LEVELS = {5: 1, 6: 1, 9: 1}


@pytest.fixture(scope="module")
def refined():
  return _setup(LEVELS)


@pytest.fixture(scope="module", params=["sphere", "plane"])
def refined_any(request):
  if request.param == "sphere":
    return _setup(LEVELS)
  return _setup(PLANE_LEVELS, plane=True)


def test_instantaneous_budgets(refined_any):
  grid, dims, v_grid, physics_config, dynamics, static_forcing = refined_any
  assert "mortar" in grid
  tend = _tendency(dynamics, static_forcing, grid, dims, v_grid, physics_config)
  de_dt, dm_dt = _budgets(grid, dynamics, static_forcing, tend)
  assert de_dt <= 1e-12
  assert dm_dt <= 1e-13


@pytest.mark.skipif(_be.wrapper_type != "numpy", reason="patches a module function; jit caches would hide it")
def test_raw_products_lose_energy(refined_any, monkeypatch):
  """Non-vacuity: with raw products in place of ``F`` and ``G`` the energy budget fails."""
  from pyses.dynamical_cores.utils_3d import physical_dot_product
  grid, dims, v_grid, physics_config, dynamics, static_forcing = refined_any

  def raw(common_variables, h_grid):
    u = common_variables["horizontal_wind"]
    return {**common_variables,
            "mass_flux": common_variables["d_mass"][..., None] * u,
            "bernoulli": physical_dot_product(u, u) / 2.0 + common_variables["phi"]}

  monkeypatch.setattr(explicit_terms, "init_mortar_variables", raw)
  tend = _tendency(dynamics, static_forcing, grid, dims, v_grid, physics_config)
  de_dt, dm_dt = _budgets(grid, dynamics, static_forcing, tend)
  assert de_dt > 1e-9
  assert dm_dt <= 1e-13


def test_tracer_flux_is_projected_flux(refined):
  grid, dims, v_grid, physics_config, dynamics, static_forcing = refined
  _, tracer_consist = dynamics_tendency(dynamics, static_forcing, grid, v_grid, physics_config, dims,
                                        _model(grid))
  flux = _host(next(iter(tracer_consist.values())))
  d_mass_u = _host(dynamics["d_mass"])[..., None] * _host(dynamics["horizontal_wind"])
  projected = np.stack([_host(project_scalar(_be.array(d_mass_u[..., 0, k]), grid, dims)) for k in range(2)], -1)
  assert np.abs(flux[..., 0, :] - projected).max() <= 1e-13 * np.abs(projected).max()
  assert np.abs(projected - d_mass_u[..., 0, :]).max() > 1e-6 * np.abs(projected).max()


def test_rk4_drift(refined):
  """Mass drift at roundoff; energy drift falls at the time integrator's order."""
  grid, dims, v_grid, physics_config, dynamics, static_forcing = refined
  W = _host(grid["mass_matrix"])
  phi_surf = _host(static_forcing["phi_surf"])
  keys = ("horizontal_wind", "d_mass")

  def axpy(a, x, y):
    return {**y, **{k: y[k] + a * x[k] for k in keys}}

  def rk4(d, dt):
    k1 = _tendency(d, static_forcing, grid, dims, v_grid, physics_config)
    k2 = _tendency(axpy(dt / 2, k1, d), static_forcing, grid, dims, v_grid, physics_config)
    k3 = _tendency(axpy(dt / 2, k2, d), static_forcing, grid, dims, v_grid, physics_config)
    k4 = _tendency(axpy(dt, k3, d), static_forcing, grid, dims, v_grid, physics_config)
    for c, k in ((1, k1), (2, k2), (2, k3), (1, k4)):
      d = axpy(c * dt / 6, k, d)
    return d

  def energy_mass(d):
    d_mass = _host(d["d_mass"])[..., 0]
    wind = _host(d["horizontal_wind"])[..., 0, :]
    energy = np.sum(W * (0.5 * d_mass * np.sum(wind * wind, -1) + 0.5 * d_mass**2 + d_mass * phi_surf))
    return energy, np.sum(W * d_mass)

  e0, m0 = energy_mass(dynamics)
  total = 4 * 3600.0
  e_drift, m_drift = [], []
  for dt in (600.0, 300.0, 150.0):
    d = dynamics
    for _ in range(int(round(total / dt))):
      d = rk4(d, dt)
    e, m = energy_mass(d)
    e_drift.append(abs(e - e0) / e0)
    m_drift.append(abs(m - m0) / m0)
  orders = np.log2(np.array(e_drift[:-1]) / np.array(e_drift[1:]))
  assert max(m_drift) <= 1e-14, m_drift
  # RK4's energy error for a conservative semi-discretization falls as dt^4 or faster
  assert orders.min() >= 4.0, (e_drift, orders)


@requires_ad
def test_tendency_ad_probes(refined):
  grid, dims, v_grid, physics_config, dynamics, static_forcing = refined
  model = _model(grid)   # outside the traced function: it reads the grid on the host

  def fn(d_mass, wind):
    d = {**dynamics, "d_mass": d_mass, "horizontal_wind": wind}
    tend = _tendency(d, static_forcing, grid, dims, v_grid, physics_config, model)
    return tend["d_mass"], tend["horizontal_wind"]

  args = (dynamics["d_mass"], dynamics["horizontal_wind"])
  probe_forward_reverse(fn, args, what="mortar shallow-water tendency", rtol=1e-10)
  probe_fd_directional(fn, args, what="mortar shallow-water tendency")
