"""
Gate 6: differentiation on a refined (non-conforming) cubed sphere
(``docs/mortar_amr_handoff.md``, Phase 6).

The cases of ``test_step_gradients.py`` are rebuilt on the 2:1 refined
``ne = 3`` sphere used by the Phase 5 tests, with the initial state moved into
the constrained space. The tolerances are those of the conforming step tests:

* CAM-SE, one coupling step, limiter surrogate: 1e-10;
* HOMME non-hydrostatic, one coupling step: ``STEP_IDENTITY_RTOL`` (1e-4);
* CAM-SE two-step reverse trajectory: 1e-8.

The mortar tables are closed over as constants by every differentiated
function: no production path takes the grid as a differentiated argument.
``test_mortar_tables_receive_no_gradient`` pins that on torch, where a leaked
gradient would show up as ``requires_grad`` or a populated ``.grad``.
"""
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.analytic_initialization.moist_baroclinic_wave import (init_baroclinic_wave_config,
                                                               init_baroclinic_wave_state)
from pyses.analytic_initialization.hydrostatic_solid_body import (init_solid_body_config,
                                                                init_solid_body_state)
from pyses.dynamical_cores.mass_coordinate import init_vertical_grid
from pyses.dynamical_cores.model_config import init_default_config
from pyses.dynamical_cores.physics_config import init_physics_config
from pyses.dynamical_cores.model_info import models
from pyses.dynamical_cores.model_state import wrap_dynamics, wrap_tracers
from pyses.dynamical_cores.physics_dynamics_coupling import coupling_types
from pyses.dynamical_cores.run_dycore import advance_coupling_step, constrain_initial_state
from pyses.dynamical_cores.time_step import time_step_options
from pyses.dynamical_cores.time_stepping import init_timestep_config
from pyses.mesh_generation.refinement import init_refined_cubed_sphere
from pyses.operations_2d.local_assembly import project_scalar
from pyses.tracer_transport.eulerian_spectral import calc_minmax

from ...context import to_host
from ...test_data.mass_coordinate_grids import cam30
from ..dynamical_cores_tests.homme_tests.test_implicit_terms import (PERTURB_AMPLITUDE,
                                                                     PERTURB_HALF_WIDTH_FRAC)
from .probe_utils import probe_forward_reverse, scaled_tangents_like, tree_dot
from .test_step_gradients import LIMITER_TAU, STEP_IDENTITY_RTOL, N_STEPS

_be = _get_backend()
jnp = _be.np

pytestmark = pytest.mark.skipif(_be.wrapper_type not in ("jax", "torch"),
                                reason="backend has no AD support")

NX, NPT = 3, 4
LEVELS = {4: 1, 8: 1, 20: 1}


@pytest.fixture(autouse=True)
def _release_xla_executables():
  """Drop compiled executables after each test on JAX (see ``test_mortar_tracers_3d.py``)."""
  yield
  if _be.wrapper_type == "jax":
    import jax
    jax.clear_caches()


@pytest.fixture(scope="module")
def refined():
  return init_refined_cubed_sphere(NX, NPT, LEVELS, calc_smooth_tensor=True)


@pytest.fixture(scope="module")
def cam_case(refined):
  """The moist CAM-SE case of ``_build_case`` on the refined grid, with the limiter surrogate."""
  h_grid, dims = refined
  model = models.cam_se
  v_grid = init_vertical_grid(cam30["hybrid_a_i"], cam30["hybrid_b_i"], cam30["p0"], model)
  physics_config, diffusion_config, base_tc = init_default_config(NX, h_grid, v_grid, dims, model)
  timestep_config = init_timestep_config(base_tc["physics_dt"], h_grid, physics_config, diffusion_config,
                                         dims, model, dynamics_tstep_type=time_step_options.RK3_5STAGE,
                                         physics_dynamics_coupling=coupling_types.lump_all,
                                         limiter_tau=LIMITER_TAU)
  state = init_baroclinic_wave_state(h_grid, v_grid, physics_config,
                                     init_baroclinic_wave_config(model_config=physics_config),
                                     dims, model, mountain=False, moist=True)
  state = constrain_initial_state(state, h_grid, dims, model, physics_config=physics_config)
  # the constant forcings of _build_case are continuous, so already constrained
  dyn, ts = state["dynamics"], state["tracers"]
  dyn_forcing = wrap_dynamics(1e-4 * jnp.ones_like(dyn["horizontal_wind"]), 1e-3 * jnp.ones_like(dyn["T"]),
                              jnp.zeros(dyn["d_mass"].shape), model)
  moist_forcing = {k: 1e-9 * jnp.ones_like(v) for k, v in ts["moisture_species"].items()}
  zpass = {k: jnp.zeros(v.shape) for k, v in ts["tracers"].items()}
  zdry = {k: jnp.zeros(v.shape) for k, v in ts["dry_air_species"].items()}
  physics_forcing = {"dynamics": dyn_forcing,
                     "tracers": wrap_tracers(moist_forcing, zpass, model, dry_air_species=zdry)}
  return dict(state_in=state, h_grid=h_grid, v_grid=v_grid, physics_config=physics_config,
              diffusion_config=diffusion_config, timestep_config=timestep_config, dims=dims,
              model=model, physics_forcing=physics_forcing)


@pytest.fixture(scope="module")
def homme_case(refined):
  """The acoustic HOMME non-hydrostatic case of ``_build_acoustic_initial_state`` on the refined grid."""
  h_grid, dims = refined
  model = models.homme_nonhydrostatic
  v_grid = init_vertical_grid(cam30["hybrid_a_i"], cam30["hybrid_b_i"], cam30["p0"], model)
  physics_config = init_physics_config(model)
  test_config = init_solid_body_config(model_config=physics_config, lapse=0.0, u_max=0.0)
  state = init_solid_body_state(h_grid, v_grid, physics_config, test_config, dims, model,
                                mountain=False, enforce_hydrostatic=True)
  w_i = np.asarray(to_host(state["dynamics"]["w_i"]))
  n_int = w_i.shape[-1]
  k = np.arange(n_int)
  pert = PERTURB_AMPLITUDE * np.exp(-((k - (n_int - 1) // 2) / max(PERTURB_HALF_WIDTH_FRAC * n_int, 1.0))**2)
  pert[0] = pert[-1] = 0.0
  state["dynamics"]["w_i"] = _be.array(w_i + pert)
  state = constrain_initial_state(state, h_grid, dims, model, physics_config=physics_config)
  _, diffusion_config, base_tc = init_default_config(NX, h_grid, v_grid, dims, model)
  # remap_search_tau: see the homme_case fixture of test_step_gradients.py
  timestep_config = init_timestep_config(base_tc["physics_dt"], h_grid, physics_config, diffusion_config,
                                         dims, model, dynamics_tstep_type=time_step_options.RK3_5STAGE_HEVI,
                                         physics_dynamics_coupling=coupling_types.lump_all,
                                         remap_search_tau=1.0)
  return dict(state_in=state, h_grid=h_grid, v_grid=v_grid, physics_config=physics_config,
              diffusion_config=diffusion_config, timestep_config=timestep_config, dims=dims,
              model=model, physics_forcing=None)


def _soft_bounds_inputs(grid, dims, spread):
  """One tracer, two levels: a continuous random field of width ``spread * LIMITER_TAU`` and a plateau."""
  shape = np.shape(to_host(grid["physical_coords"][..., 0]))
  rng = np.random.default_rng(5)
  rough = 0.3 + spread * LIMITER_TAU * np.asarray(to_host(project_scalar(_be.array(rng.random(shape)), grid, dims)))
  return _be.array(np.stack([rough, np.full(shape, 0.3)], axis=-1)[np.newaxis])


@pytest.mark.parametrize("spread", [1.0, 1e6])
def test_soft_bounds_on_hanging_edges(refined, spread):
  """
  The limiter surrogate's bounds (``calc_minmax`` with ``smooth_tau``) across hanging edges: values
  equal the exact bounds, the derivative is finite and convex (a nonnegative cotangent pulls back to
  a nonnegative one of the same sum), and the forward/reverse identity holds. Before the per-pair
  weights of ``minmax_scalar``, a gap of many ``smooth_tau`` across a hanging edge gave 0 / 0.
  """
  grid, dims = refined
  tracers = _soft_bounds_inputs(grid, dims, spread)
  fn = lambda t: calc_minmax(t, grid, dims, smooth_tau=LIMITER_TAU)
  for exact_b, soft_b in zip(calc_minmax(tracers, grid, dims), fn(tracers)):
    np.testing.assert_array_equal(np.asarray(to_host(soft_b)), np.asarray(to_host(exact_b)))
  out, pull = _be.vjp(fn, tracers)
  rng = np.random.default_rng(7)
  for k in range(2):
    ct = tuple(_be.array(rng.random(np.shape(to_host(o))) if i == k else np.zeros(np.shape(to_host(o))))
               for i, o in enumerate(out))
    back = np.asarray(to_host(pull(ct)[0]))
    assert np.all(np.isfinite(back))
    assert back.min() >= 0.0
    np.testing.assert_allclose(back.sum(), np.asarray(to_host(ct[k])).sum(), rtol=1e-12)
  probe_forward_reverse(fn, (tracers,), what="refined calc_minmax soft bounds", rtol=1e-12)


def _make_step_fn(case, control_keys, output_keys):
  rest = {key: val for key, val in case.items() if key != "state_in"}
  base_state = case["state_in"]

  def fn(*controls):
    state = dict(base_state)
    state["dynamics"] = {**base_state["dynamics"], **dict(zip(control_keys, controls))}
    out = advance_coupling_step(state_in=state, **rest)
    return tuple(out["dynamics"][key] for key in output_keys)
  return fn


def _controls(case, keys):
  return tuple(1.0 * case["state_in"]["dynamics"][key] for key in keys)


def test_cam_se_step_forward_reverse(cam_case):
  fn = _make_step_fn(cam_case, ("T", "horizontal_wind"), ("T", "horizontal_wind", "d_mass"))
  probe_forward_reverse(fn, _controls(cam_case, ("T", "horizontal_wind")),
                        what="refined cam_se coupling step, limiter surrogate", rtol=1e-10)


def test_homme_nh_step_forward_reverse(homme_case):
  fn = _make_step_fn(homme_case, ("w_i", "theta_v_d_mass"), ("w_i", "phi_i", "theta_v_d_mass"))
  probe_forward_reverse(fn, _controls(homme_case, ("w_i", "theta_v_d_mass")),
                        what="refined homme NH coupling step", rtol=STEP_IDENTITY_RTOL)


def _rollout_loss(case, n_steps=N_STEPS):
  rest = {key: val for key, val in case.items() if key != "state_in"}
  base_state = case["state_in"]

  def loss(T0, wind0):
    state = dict(base_state)
    state["dynamics"] = {**base_state["dynamics"], "T": T0, "horizontal_wind": wind0}
    for _ in range(n_steps):
      state = advance_coupling_step(state_in=state, **rest)
    return jnp.sum(state["dynamics"]["T"]**2) + 1e-4 * jnp.sum(state["dynamics"]["horizontal_wind"]**2)
  return loss


def test_cam_se_trajectory_reverse(cam_case):
  primals = _controls(cam_case, ("T", "horizontal_wind"))
  loss = _rollout_loss(cam_case)
  grads = _be.grad(loss, argnums=(0, 1))(*primals)
  for g, name in zip(grads, ("T", "horizontal_wind")):
    assert np.all(np.isfinite(np.asarray(to_host(g)))), f"trajectory grad wrt {name} non-finite"
  tangents = scaled_tangents_like(primals, seed=11)
  _, tangent_out = _be.jvp(loss, primals, tangents)
  np.testing.assert_allclose(float(to_host(tangent_out)), tree_dot(grads, tangents), rtol=1e-8)


def _float_leaves(tree):
  if isinstance(tree, dict):
    return [leaf for key in sorted(tree) for leaf in _float_leaves(tree[key])]
  if isinstance(tree, (tuple, list)):
    return [leaf for item in tree for leaf in _float_leaves(item)]
  dtype = getattr(tree, "dtype", None)
  if dtype is not None and np.issubdtype(np.dtype(str(dtype).replace("torch.", "")), np.floating):
    return [tree]
  return []


@pytest.mark.skipif(_be.wrapper_type != "torch", reason="jax closure constants carry no gradient state")
def test_mortar_tables_receive_no_gradient(cam_case):
  """After a reverse pass through a coupling step, no mortar table holds or requires a gradient."""
  tables = _float_leaves(cam_case["h_grid"]["mortar"])
  assert tables
  fn = _make_step_fn(cam_case, ("T",), ("T",))
  (T0,) = _controls(cam_case, ("T",))
  _be.grad(lambda T: jnp.sum(fn(T)[0]**2))(T0)
  for leaf in tables:
    assert not leaf.requires_grad
    assert leaf.grad is None
