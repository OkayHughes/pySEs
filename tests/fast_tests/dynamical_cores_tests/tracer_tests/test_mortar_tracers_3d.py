"""
Gate 5, model level: 3-D dynamics and tracers on a refined cubed sphere
(``docs/mortar_amr_handoff.md``, Phase 5).

A moist baroclinic wave with two extra passive tracers (a constant and a
smooth field) runs a few coupling steps on a refined ``ne = 3`` sphere.
Tracer mass is measured against the remapped layer mass: the yielded state
carries remapped tracers and not-yet-remapped dynamics.
"""
import os
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.mesh_generation.refinement import init_refined_cubed_sphere
from pyses.mesh_generation.element_local_metric import init_quasi_uniform_grid_elem_local
from pyses.dynamical_cores.mass_coordinate import init_vertical_grid
from pyses.dynamical_cores.model_info import models
from pyses.dynamical_cores.model_config import init_default_config, hypervis_opts
from pyses.dynamical_cores.model_state import remap_dynamics
from pyses.dynamical_cores.run_dycore import init_simulator, constrain_initial_state
from pyses.analytic_initialization.moist_baroclinic_wave import (init_baroclinic_wave_config,
                                                               init_baroclinic_wave_state, perturbation_opts)
from pyses.operations_2d.local_assembly import project_scalar
from pyses.tracer_transport import mortar_fct
from ....context import to_host
from ....test_data.mass_coordinate_grids import cam30

_be = _get_backend()
jnp = _be.np
NSTEPS = 2


def _host(x):
  return np.asarray(to_host(x))


@pytest.fixture(autouse=True)
def _release_xla_executables():
  """
  Drop compiled executables after each test on JAX. Each test compiles a full
  coupling step; after a few of them in one process XLA's CPU compiler aborts
  (the pre-existing problem of ``docs/mortar_amr_progress.md``, Backends),
  although every test passes on its own.
  """
  yield
  if os.environ.get("PYSES_BACKEND", "numpy").strip().lower() == "jax":
    import jax
    jax.clear_caches()


def _setup(model, grid, dims, hypervis_type=hypervis_opts.none):
  v_grid = init_vertical_grid(cam30["hybrid_a_i"], cam30["hybrid_b_i"], cam30["p0"], model)
  physics_config, diffusion_config, timestep_config = init_default_config(3, grid, v_grid, dims, model,
                                                                          hypervis_type=hypervis_type)
  state = init_baroclinic_wave_state(grid, v_grid, physics_config, init_baroclinic_wave_config(model_config=physics_config),
                                     dims, model, moist=True, pert_type=perturbation_opts.exponential)
  ones = jnp.ones_like(state["dynamics"]["d_mass"])
  coords = grid["physical_coords"]
  state["tracers"]["tracers"]["constant"] = ones
  state["tracers"]["tracers"]["coscos"] = ones * (jnp.cos(coords[..., 0])**2 * jnp.cos(coords[..., 1])**2)[..., None]
  return v_grid, physics_config, diffusion_config, timestep_config, state


def _masses(state, grid, v_grid, physics_config, model):
  W = _host(grid["mass_matrix"])[..., None]
  out = {"d_mass": np.sum(W * _host(state["dynamics"]["d_mass"]))}
  d_mass = _host(remap_dynamics(state["dynamics"], state["static_forcing"], v_grid, physics_config,
                                len(v_grid["hybrid_b_m"]), model)["d_mass"])
  for group in ("moisture_species", "tracers"):
    for name, q in state["tracers"].get(group, {}).items():
      out[name] = np.sum(W * d_mass * _host(q))
  return out


@pytest.fixture(scope="module")
def refined():
  return init_refined_cubed_sphere(3, 4, {4: 1, 8: 1, 20: 1})


@pytest.mark.parametrize("hypervis_type", [hypervis_opts.none, hypervis_opts.variable_resolution])
@pytest.mark.parametrize("model", [models.homme_hydrostatic, models.cam_se])
def test_mass_and_constant_tracer(refined, model, hypervis_type):
  """With hyperviscosity on, the tracers follow the layer mass's hyperviscosity and sponge."""
  grid, dims = refined
  v_grid, physics_config, diffusion_config, timestep_config, state = _setup(model, grid, dims, hypervis_type)
  stats = {"violation": 0.0, "calls": 0}

  def sink(relaxations, alpha_flux, abs_flux, violation):
    stats["violation"] = max(stats["violation"], float(violation.max()))
    stats["calls"] += 1
  # the sink is read while tracing; only NumPy re-traces every call
  if _be.wrapper_type == "numpy":
    mortar_fct.set_diagnostic_sink(sink)
  try:
    simulator = init_simulator(grid, v_grid, physics_config, diffusion_config, timestep_config, dims, model)
    start = _masses(constrain_initial_state(state, grid, dims, model), grid, v_grid, physics_config, model)
    worst = {k: 0.0 for k in start}
    q_err = 0.0
    for step, (t, st) in enumerate(simulator(state)):
      m = _masses(st, grid, v_grid, physics_config, model)
      for k in start:
        worst[k] = max(worst[k], abs(m[k] - start[k]) / abs(start[k]))
      q_err = max(q_err, float(np.abs(_host(st["tracers"]["tracers"]["constant"]) - 1.0).max()))
      if step + 1 >= NSTEPS:
        break
  finally:
    mortar_fct.set_diagnostic_sink(None)
  assert max(worst.values()) <= 1e-14, worst
  assert q_err <= 1e-12
  if _be.wrapper_type == "numpy":
    assert stats["calls"] > 0
    assert stats["violation"] <= 1e-12


def test_initial_state_is_constrained(refined):
  grid, dims = refined
  model = models.homme_hydrostatic
  _, _, _, _, state = _setup(model, grid, dims)
  out = constrain_initial_state(state, grid, dims, model)
  for field in (out["dynamics"]["horizontal_wind"][..., -1, 0], out["tracers"]["tracers"]["coscos"][..., -1]):
    f = _host(field)
    assert np.abs(_host(project_scalar(_be.array(f), grid, dims)) - f).max() <= 1e-12 * np.abs(f).max()
  # sampled pointwise, the initial state was not in the constrained space
  f = _host(state["dynamics"]["horizontal_wind"][..., -1, 0])   # d_mass is not a test: surface pressure is uniform
  assert np.abs(_host(project_scalar(_be.array(f), grid, dims)) - f).max() > 1e-10 * np.abs(f).max()


def test_conforming_state_untouched():
  grid, dims = init_quasi_uniform_grid_elem_local(3, 4)
  model = models.homme_hydrostatic
  _, _, _, _, state = _setup(model, grid, dims)
  assert constrain_initial_state(state, grid, dims, model) is state
