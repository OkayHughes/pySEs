"""
Semi-discrete energy budgets of the 3-D models on a refined cubed sphere
(``docs/mortar_amr_handoff.md`` section 2.6, extended to HOMME and CAM-SE).

``dE/dt = sum_x <dE/dx, P_h(tend_x)>_W`` with the energy partials each model's
conforming scheme conserves. On a conforming grid this is roundoff; on a mortar
grid it is roundoff only with the projected products of
``homme/explicit_terms.py:init_mortar_variables`` and
``cam_se/explicit_terms.py:init_mortar_variables`` (and its theta_d
counterpart), the weighted projection of the ``w`` tendency, and a projected
surface geopotential. Before those projections the refined values were 1.9e-4
(HOMME hydrostatic), 6.0e-6 (HOMME non-hydrostatic), 2.0e-4 (CAM-SE, basic
pressure gradient) and 2.9e-4 (CAM-SE theta_d form).
"""
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.mesh_generation.refinement import init_refined_cubed_sphere
from pyses.mesh_generation.element_local_metric import init_quasi_uniform_grid_elem_local
from pyses.dynamical_cores.mass_coordinate import init_vertical_grid
from pyses.dynamical_cores.model_info import models, hydrostatic_models, thermodynamic_variable_names
from pyses.dynamical_cores.physics_config import init_physics_config
from pyses.dynamical_cores.model_state import project_dynamics
from pyses.dynamical_cores.model_config import init_default_config, hypervis_opts
from pyses.dynamical_cores.run_dycore import init_simulator, constrain_initial_state
from pyses.dynamical_cores.homme import explicit_terms as homme_terms
from pyses.dynamical_cores.cam_se import explicit_terms as cam_se_terms
from pyses.dynamical_cores.cam_se import explicit_terms_theta as cam_se_theta_terms
from pyses.dynamical_cores.utils_3d import interface_to_midlevel
from pyses.operations_2d.local_assembly import project_scalar, project_scalar_mortar, project_scalar_weighted_mortar
from pyses.analytic_initialization.moist_baroclinic_wave import (init_baroclinic_wave_config,
                                                               init_baroclinic_wave_state)
from ...context import to_host
from ...test_data.mass_coordinate_grids import cam30

_be = _get_backend()
ROOTS = {4: 1, 8: 1, 20: 1}


def _host(x):
  return np.asarray(to_host(x))


@pytest.fixture(scope="module")
def grids():
  return {"uniform": init_quasi_uniform_grid_elem_local(3, 4),
          "refined": init_refined_cubed_sphere(3, 4, ROOTS)}


def _state(model, grid, dims, rng):
  """A balanced wave with a mountain, perturbed at random, in the constrained space."""
  v_grid = init_vertical_grid(cam30["hybrid_a_i"], cam30["hybrid_b_i"], cam30["p0"], model)
  physics_config = init_physics_config(model, radius_earth=6371e3 / 4.0)
  state = init_baroclinic_wave_state(grid, v_grid, physics_config, init_baroclinic_wave_config(model_config=physics_config),
                                     dims, model, mountain=True)
  state = constrain_initial_state(state, grid, dims, model, physics_config=physics_config)
  dyn = {k: _host(v) for k, v in state["dynamics"].items()}
  dyn["horizontal_wind"] = dyn["horizontal_wind"] + rng.normal(scale=1.0, size=dyn["horizontal_wind"].shape)
  dyn["d_mass"] = dyn["d_mass"] * (1 + 0.01 * rng.normal(size=dyn["d_mass"].shape))
  thermo = thermodynamic_variable_names[model]
  dyn[thermo] = dyn[thermo] * (1 + 0.01 * rng.normal(size=dyn[thermo].shape))
  if model not in hydrostatic_models:
    dyn["w_i"] = dyn["w_i"] + rng.normal(scale=0.1, size=dyn["w_i"].shape)
    pert = rng.normal(scale=10.0, size=dyn["phi_i"].shape)
    pert[..., -1] = 0.0
    dyn["phi_i"] = dyn["phi_i"] + pert
  dyn = project_dynamics({k: _be.array(v) for k, v in dyn.items()}, grid, dims, model)
  return v_grid, physics_config, state, dyn


def _relative(terms, W):
  total = sum(np.sum(W * t) for t in terms)
  return abs(total) / sum(np.sum(W * np.abs(t)) for t in terms)


def _homme_budget(model, grid, dims, seed=0):
  v_grid, pc, state, dyn = _state(model, grid, dims, np.random.default_rng(seed))
  tend, _ = homme_terms.eval_explicit_tendency(dyn, state["static_forcing"], grid, v_grid, pc, model)
  tend = {k: _host(v) for k, v in project_dynamics(tend, grid, dims, model).items()}
  cv = homme_terms.init_common_variables(dyn, state["static_forcing"], grid, v_grid, pc, model)
  W = _host(grid["mass_matrix"])[..., None]
  u, dm = _host(dyn["horizontal_wind"]), _host(dyn["d_mass"])
  terms = [np.sum(dm[..., None] * u * tend["horizontal_wind"], axis=-1),
           (0.5 * np.sum(u**2, axis=-1) + _host(cv["phi"])) * tend["d_mass"],
           _host(pc["cp"]) * _host(cv["exner"]) * tend["theta_v_d_mass"]]
  if model not in hydrostatic_models:
    m_i = _host(homme_terms.interface_mass(cv["d_mass_i"]))
    w = _host(dyn["w_i"])
    terms += [m_i * w * tend["w_i"],
              0.5 * _host(interface_to_midlevel(_be.array(w**2))) * tend["d_mass"],
              m_i * (1 - _host(cv["mu"])) * tend["phi_i"]]
  return _relative(terms, W)


def _cam_se_budget(grid, dims, pgf, seed=0):
  """Dry CAM-SE (temperature form): E = sum d (|u|^2/2 + cp T) + ps phi_s."""
  model = models.cam_se
  v_grid, pc, state, dyn = _state(model, grid, dims, np.random.default_rng(seed))
  moist = {k: 0.0 * v for k, v in state["tracers"]["moisture_species"].items()}
  dry = state["tracers"]["dry_air_species"]
  tend, _ = cam_se_terms.eval_explicit_tendency(dyn, state["static_forcing"], moist, dry, grid, v_grid, pc, model,
                                                pgf_formulation=pgf)
  tend = {k: _host(v) for k, v in project_dynamics(tend, grid, dims, model).items()}
  cv = cam_se_terms.init_common_variables(dyn, state["static_forcing"], moist, dry, grid, v_grid, pc, model)
  W = _host(grid["mass_matrix"])[..., None]
  u, dm, T = (_host(dyn[k]) for k in ("horizontal_wind", "d_mass", "T"))
  cp = _host(cv["cp"]) * np.ones_like(T)
  phi_surf = _host(state["static_forcing"]["phi_surf"])[..., None]
  terms = [np.sum(dm[..., None] * u * tend["horizontal_wind"], axis=-1),
           cp * dm * tend["T"],
           (0.5 * np.sum(u**2, axis=-1) + cp * T + phi_surf) * tend["d_mass"]]
  return _relative(terms, W)


def _cam_se_theta_budget(grid, dims, seed=0):
  """Dry CAM-SE (theta_d form): dE/d(mu theta_d) = cp_d Pi_d, dE/d mu = |u|^2/2 + phi."""
  model = models.cam_se_stable
  v_grid, pc, state, dyn = _state(model, grid, dims, np.random.default_rng(seed))
  moist = {k: 0.0 * v for k, v in state["tracers"]["moisture_species"].items()}
  dry = state["tracers"]["dry_air_species"]
  tend, _ = cam_se_theta_terms.eval_explicit_tendency(dyn, state["static_forcing"], moist, dry, grid, v_grid, pc,
                                                      model)
  tend = {k: _host(v) for k, v in project_dynamics(tend, grid, dims, model).items()}
  cv = cam_se_theta_terms.init_common_variables(dyn, state["static_forcing"], moist, dry, grid, v_grid, pc, model)
  W = _host(grid["mass_matrix"])[..., None]
  u, dm = _host(dyn["horizontal_wind"]), _host(dyn["d_mass"])
  terms = [np.sum(dm[..., None] * u * tend["horizontal_wind"], axis=-1),
           _host(cv["cp_dry"]) * _host(cv["exner_dry"]) * tend[thermodynamic_variable_names[model]],
           (0.5 * np.sum(u**2, axis=-1) + _host(cv["phi"])) * tend["d_mass"]]
  return _relative(terms, W)


@pytest.mark.parametrize("model", [models.homme_hydrostatic, models.homme_nonhydrostatic])
def test_homme_energy(grids, model):
  for kind, (grid, dims) in grids.items():
    assert _homme_budget(model, grid, dims) <= 1e-13, kind


def test_cam_se_energy(grids):
  basic = cam_se_terms.pressure_gradient_options.basic
  for kind, (grid, dims) in grids.items():
    assert _cam_se_budget(grid, dims, basic) <= 1e-13, kind
  # the Exner forms are not exact on a conforming grid either; refinement must not add to that
  corrected = cam_se_terms.pressure_gradient_options.corrected_grad_exner
  uniform = _cam_se_budget(*grids["uniform"], corrected)
  assert _cam_se_budget(*grids["refined"], corrected) <= 1.5 * uniform


def test_cam_se_theta_energy(grids):
  for kind, (grid, dims) in grids.items():
    assert _cam_se_theta_budget(grid, dims) <= 1e-13, kind


def test_weighted_projection(grids):
  grid, dims = grids["refined"]
  rng = np.random.default_rng(1)
  X = _host(grid["physical_coords"])
  weight = project_scalar_mortar(_be.array(1000 + 300 * np.sin(2 * X[..., 1]) * np.cos(X[..., 0])), grid)
  f = _be.array(rng.normal(size=dims["shape"]))
  x = project_scalar_weighted_mortar(f, weight, grid)
  # in the constrained space, and P_h(weight x) = P_h(weight f)
  assert np.abs(_host(project_scalar_mortar(x, grid)) - _host(x)).max() <= 1e-13
  lhs, rhs = _host(project_scalar_mortar(weight * x, grid)), _host(project_scalar_mortar(weight * f, grid))
  assert np.abs(lhs - rhs).max() <= 1e-13 * np.abs(rhs).max()
  # converged: more iterations change nothing
  x20 = project_scalar_weighted_mortar(f, weight, grid, num_iter=20)
  assert np.abs(_host(x20) - _host(x)).max() <= 1e-13 * np.abs(_host(x)).max()


def test_nonhydrostatic_state_stays_constrained(grids):
  """The vertically implicit column solve is pointwise; its output is projected back."""
  grid, dims = grids["refined"]
  model = models.homme_nonhydrostatic
  v_grid = init_vertical_grid(cam30["hybrid_a_i"], cam30["hybrid_b_i"], cam30["p0"], model)
  pc, dc, tc = init_default_config(3, grid, v_grid, dims, model, hypervis_type=hypervis_opts.none)
  state = init_baroclinic_wave_state(grid, v_grid, pc, init_baroclinic_wave_config(model_config=pc), dims, model,
                                     mountain=True)
  simulator = init_simulator(grid, v_grid, pc, dc, tc, dims, model)
  for step, (_, st) in enumerate(simulator(state)):
    if step >= 1:
      break
  for name in ("w_i", "phi_i", "horizontal_wind", "d_mass"):
    field = _host(st["dynamics"][name])
    fields = [field[..., k, c] for k in range(field.shape[3]) for c in range(2)] if field.ndim == 5 else \
             [field[..., k] for k in range(field.shape[-1])]
    worst = max(np.abs(_host(project_scalar(_be.array(f), grid, dims)) - f).max() / max(np.abs(f).max(), 1.0)
                for f in fields)
    assert worst <= 1e-12, name
