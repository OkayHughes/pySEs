"""Layers 2-3 of the gradient stress harness (strategy §5).

Layer 2 — single-step integration: JVP and VJP of the production
``advance_coupling_step`` with respect to initial-state fields, on two
configurations that between them exercise every audited subsystem:

* the moist CAM-SE baroclinic-wave case from the instrumented-coupling
  test (tracer transport + limiter + minmax DSS, both vertical remaps,
  hyperviscosity, sponge, physics forcing, CAM-SE thermodynamics);
* the HOMME non-hydrostatic acoustic-wave case under the RK3 HEVI
  stepper (NH thermodynamics, w/phi dynamics, the DIRK implicit solve on
  its default differentiate-through-the-solver path).

Probes assert finiteness of both AD modes and the forward/reverse
dot-product identity — exact properties that hold at kinks (full-step
elementwise FD was measured branch-noise-dominated; see the note above
the layer-3 section). When a probe reports non-finite values,
``tests/instrumented_coupling.py``'s per-sub-step flags are the
bisection tool for localizing the leak.

Layer 3 — short trajectories: reverse mode through a multi-step rollout
(driving the jitted step directly, bypassing the host-side NaN asserts
of the ``run_dycore`` generator loop), with the ``checkpoint`` shim
validated as value-preserving exactly and gradient-preserving up to the
model's measured re-linearization sensitivity.
"""
import numpy as np
import pytest

from pyses._config import get_backend as _get_backend
from pyses.dynamical_cores.model_config import init_default_config
from pyses.dynamical_cores.physics_dynamics_coupling import coupling_types
from pyses.dynamical_cores.run_dycore import advance_coupling_step
from pyses.dynamical_cores.time_step import time_step_options
from pyses.dynamical_cores.time_stepping import init_timestep_config

from ...context import to_host
from ..dynamical_cores_tests.homme_tests.test_implicit_terms import (
    _build_acoustic_initial_state)
from ..dynamical_cores_tests.test_instrumented_coupling_step import _build_case
from .probe_utils import (probe_forward_reverse, scaled_tangents_like,
                          tree_dot)

_be = _get_backend()
jnp = _be.np
device_wrapper = _be.array

pytestmark = pytest.mark.skipif(_be.wrapper_type not in ("jax", "torch"),
                                reason="backend has no AD support")


@pytest.fixture(autouse=True)
def _release_xla_executables():
  """
  Drop compiled executables after each test on JAX. After several large compiles in one
  process, XLA's CPU JIT fails with "Failed to materialize symbols", although every test passes
  on its own (``docs/mortar_amr_progress.md``, Backends).
  """
  yield
  if _be.wrapper_type == "jax":
    import jax
    jax.clear_caches()


@pytest.fixture(scope="module")
def cam_case():
  return _build_case()


# Straight-through limiter surrogate (increment 8): value of the exact limiter,
# derivative of a smooth-mask surrogate for the clip/redistribution switches
# and a softmax tie split for the element/DSS bounds. 1e-8 in mixing ratio is
# far above roundoff and far below physical overshoots.
LIMITER_TAU = 1e-8


@pytest.fixture(scope="module")
def cam_case_smooth(cam_case):
  tc = cam_case["timestep_config"]
  case = dict(cam_case)
  case["timestep_config"] = init_timestep_config(
      tc["physics_dt"], cam_case["h_grid"], cam_case["physics_config"],
      cam_case["diffusion_config"], cam_case["dims"], cam_case["model"],
      dynamics_tstep_type=tc["dynamics"]["step_type"],
      physics_dynamics_coupling=tc["physics_dynamics_coupling"],
      limiter_tau=LIMITER_TAU)
  return case


@pytest.fixture(scope="module")
def homme_case():
  state, h_grid, v_grid, dims, physics_config, model = (
      _build_acoustic_initial_state())
  _, diffusion_config, base_tc = init_default_config(3, h_grid, v_grid,
                                                     dims, model)
  # The acoustic background is at rest, so after the dynamics advance the
  # floating interfaces sit within ~1e-11 Pa of the reference interfaces and
  # the remap's frozen cell search flips with round-off: the separately
  # compiled jvp and vjp programs then differentiate different branches
  # (measured forward/reverse residual 1e-2 to 1e-1). The crossing-aware
  # search surrogate makes the derivative continuous there; 1 Pa sits well
  # above the offsets and well below the thinnest layer (~280 Pa).
  timestep_config = init_timestep_config(
      base_tc["physics_dt"], h_grid, physics_config, diffusion_config, dims,
      model, dynamics_tstep_type=time_step_options.RK3_5STAGE_HEVI,
      physics_dynamics_coupling=coupling_types.lump_all,
      remap_search_tau=1.0)
  return dict(state_in=state, h_grid=h_grid, v_grid=v_grid,
              physics_config=physics_config,
              diffusion_config=diffusion_config,
              timestep_config=timestep_config, dims=dims, model=model,
              physics_forcing=None)


def _make_step_fn(case, control_keys, output_keys):
  rest = {key: val for key, val in case.items() if key != "state_in"}
  base_state = case["state_in"]

  def fn(*controls):
    dynamics = dict(base_state["dynamics"])
    for key, val in zip(control_keys, controls):
      dynamics[key] = val
    state = dict(base_state)
    state["dynamics"] = dynamics
    out = advance_coupling_step(state_in=state, **rest)
    return tuple(out["dynamics"][key] for key in output_keys)
  return fn


def _controls(case, keys):
  return tuple(1.0 * case["state_in"]["dynamics"][key] for key in keys)


# ---------------------------------------------------------------------------
# Layer 2 — single coupling step
# ---------------------------------------------------------------------------

# Measured layer-2 baseline (jax eager, 2026-07-19; root-caused
# 2026-07-20): the step's Jacobian is intrinsically eps-unstable — J.v
# moves by up to 4e-6 relative (broadly) under a 1-ulp input
# perturbation, identically on the scanned production step and the
# unrolled instrumented step, while the primal moves only ~5e-14. The
# model's structurally degenerate switches (limiter clips exactly onto
# bounds; fields compared against their own element extrema) flip on eps
# noise and their O(1) local Jacobian jumps mix globally within a step.
# The scanned path's ~2e-5 forward/reverse identity residual is one
# sampling of that floor (jvp- and vjp-of-scan compile two different
# primal programs); the unrolled eager identity of 8e-14 is the
# accidental exception (one bitwise primal shared by both modes). The
# tolerance pins the model-intrinsic consistency level with margin —
# tightening it requires smoothing the limiter switches, not AD changes.
STEP_IDENTITY_RTOL = 1e-4


# Both AD modes work on both backends: torch's scatter-max is a custom
# autograd.Function (_make_scatter_amax in pyses/_config.py) supplying
# the forward-mode rule PyTorch lacks for index_reduce_ and a backward
# that saves inputs rather than the mutation-prone output — the two
# increment-9 torch findings this suite originally pinned as xfails.
def test_cam_se_step_forward_reverse(cam_case_smooth):
  # On the straight-through limiter (LIMITER_TAU), as the trajectory test.
  # Separately compiled jvp and vjp programs then no longer linearize at
  # eps-different points of a degenerate switch: measured 6.0e-15 at 2
  # tracer sub-steps of 4500 s, and within 1e-10 at the tracer-hypervis-
  # limited 6 sub-steps of 1500 s. With the exact limiter the mismatch is
  # branch noise: 5e-6 at 2 sub-steps, 2.7e-4 on CPU at 6 (over
  # STEP_IDENTITY_RTOL), and intermittent failures on GPU.
  fn = _make_step_fn(cam_case_smooth, ("T", "horizontal_wind"),
                     ("T", "horizontal_wind", "d_mass"))
  probe_forward_reverse(fn, _controls(cam_case_smooth, ("T", "horizontal_wind")),
                        what="cam_se coupling step, limiter surrogate", rtol=1e-10)


def test_homme_nh_step_forward_reverse(homme_case):
  fn = _make_step_fn(homme_case, ("w_i", "theta_v_d_mass"),
                     ("w_i", "phi_i", "theta_v_d_mass"))
  probe_forward_reverse(fn,
                        _controls(homme_case, ("w_i", "theta_v_d_mass")),
                        what="homme NH coupling step",
                        rtol=STEP_IDENTITY_RTOL)


def _ulp_perturbed(primals, seed):
  rng = np.random.default_rng(seed)
  out = []
  for p in primals:
    h = np.asarray(to_host(p), dtype=float)
    up = rng.random(h.shape) < 0.5
    out.append(device_wrapper(np.where(up, np.nextafter(h, np.inf),
                                       np.nextafter(h, -np.inf))))
  return tuple(out)


def _flat(tree):
  return np.concatenate([np.asarray(to_host(leaf), dtype=float).ravel()
                         for leaf in tree])


def test_cam_se_step_jv_ulp_stable_with_limiter_surrogate(cam_case_smooth):
  # The headline of increment 8. With the exact limiter, J.v moves by
  # 4e-6..8e-6 relative (98-99% of entries) under a 1-ulp input change: the
  # bounds tie exactly by construction and the clip compares values against
  # them, so the tangent is a roundoff-selected one-sided derivative.
  # Measured with the v2.1 surrogate (jax, GPU): 4e-15.
  keys = ("T", "horizontal_wind")
  fn = _make_step_fn(cam_case_smooth, keys, ("T", "horizontal_wind", "d_mass"))
  primals = _controls(cam_case_smooth, keys)
  tangents = scaled_tangents_like(primals, seed=0)
  _, jv = _be.jvp(fn, primals, tangents)
  base = _flat(jv)
  for seed in (1, 2):
    _, jv_ulp = _be.jvp(fn, _ulp_perturbed(primals, seed), tangents)
    rel = np.linalg.norm(_flat(jv_ulp) - base) / np.linalg.norm(base)
    assert rel < 1e-11, f"J.v moved {rel:.2e} under a 1-ulp input change"


# Note on finite differences at this layer: full-step directional FD was
# measured (jax eager, 2026-07-19) and found branch-noise-dominated — the
# at-rest HEVI background puts the DIRK line-search switch quantities
# exactly at their thresholds, so an h=1e-7 full-step perturbation crosses
# branches freely (9% of dominant w_i tangent entries and 34% of phi_i
# entries deviate beyond 1e-2 from FD, individually up to 4x). Elementwise
# FD is therefore only asserted at layer 1, on branch-interior kernel
# states; at this layer the exact kink-safe properties (finiteness and
# the forward/reverse identity) are the contract.


# ---------------------------------------------------------------------------
# Layer 3 — short trajectory (reverse mode + checkpoint)
# ---------------------------------------------------------------------------

N_STEPS = 2  # enough to compose steps in reverse mode while fitting CI budgets


def _rollout_loss_fn(case, use_checkpoint, n_steps=N_STEPS):
  rest = {key: val for key, val in case.items() if key != "state_in"}
  base_state = case["state_in"]

  def step(state):
    return advance_coupling_step(state_in=state, **rest)

  if use_checkpoint:
    step = _be.checkpoint(step)

  def loss(T0, wind0):
    dynamics = dict(base_state["dynamics"])
    dynamics["T"] = T0
    dynamics["horizontal_wind"] = wind0
    state = dict(base_state)
    state["dynamics"] = dynamics
    for _ in range(n_steps):
      state = step(state)
    return (jnp.sum(state["dynamics"]["T"]**2) +
            1e-4 * jnp.sum(state["dynamics"]["horizontal_wind"]**2))
  return loss


def test_cam_se_trajectory_reverse(cam_case_smooth):
  primals = _controls(cam_case_smooth, ("T", "horizontal_wind"))
  loss = _rollout_loss_fn(cam_case_smooth, use_checkpoint=False)

  grads = _be.grad(loss, argnums=(0, 1))(*primals)
  for g, name in zip(grads, ("T", "horizontal_wind")):
    host = np.asarray(to_host(g))
    assert np.all(np.isfinite(host)), f"trajectory grad wrt {name} non-finite"

  # Forward/reverse consistency on the scalar loss: <grad, v> must equal
  # the directional JVP. With the exact limiter the two passes linearize
  # about primals that differ by round-off, its clip / redistribution
  # switches flip between them, and the mismatch is branch noise: 2.6e-3
  # to 2.8e-3 relative on CPU at 2 steps, 3e-4 to 1.5e-2 run to run on
  # GPU. The straight-through limiter (LIMITER_TAU) removes those flips;
  # measured 1e-11 to 1e-10 on CPU and GPU.
  tangents = scaled_tangents_like(primals, seed=11)
  _, tangent_out = _be.jvp(loss, primals, tangents)
  lhs = float(to_host(tangent_out))
  rhs = tree_dot(grads, tangents)
  np.testing.assert_allclose(lhs, rhs, rtol=1e-8)


def test_cam_se_trajectory_checkpoint_equivalent(cam_case):
  # Rematerialization must be value-preserving exactly, and
  # gradient-preserving up to the model's re-linearization sensitivity:
  # jax remat re-linearizes the checkpointed region in a different op
  # order, and — the same phenomenon as the scan/unroll finding above —
  # that alone shifts this 2-step trajectory gradient by up to 2.6%
  # per entry (measured; norm-wise far smaller). torch degrades to the
  # unmaterialized path under torch.func and matches trivially.
  primals = _controls(cam_case, ("T", "horizontal_wind"))
  loss_plain = _rollout_loss_fn(cam_case, use_checkpoint=False)
  loss_ck = _rollout_loss_fn(cam_case, use_checkpoint=True)
  np.testing.assert_allclose(float(to_host(loss_ck(*primals))),
                             float(to_host(loss_plain(*primals))),
                             rtol=1e-12)
  g_plain = _be.grad(loss_plain)(*primals)
  g_ck = _be.grad(loss_ck)(*primals)
  g_plain_h = np.asarray(to_host(g_plain), dtype=float)
  g_ck_h = np.asarray(to_host(g_ck), dtype=float)
  rel_l2 = (np.linalg.norm(g_ck_h - g_plain_h) /
            np.linalg.norm(g_plain_h))
  assert rel_l2 < 0.05, (
      f"checkpointed trajectory gradient deviates {rel_l2:.3e} in "
      f"relative L2 from the plain gradient")


def test_cam_se_trajectory_with_limiter_surrogate(cam_case_smooth):
  # With the surrogate, the 2-step forward/reverse identity and the
  # checkpointed gradient both reach roundoff (measured 2.5e-11 and 5.7e-12
  # relative L2; flag off: 3.7e-4 and 6.4e-4, up to 140% per entry).
  primals = _controls(cam_case_smooth, ("T", "horizontal_wind"))
  loss_plain = _rollout_loss_fn(cam_case_smooth, use_checkpoint=False)
  loss_ck = _rollout_loss_fn(cam_case_smooth, use_checkpoint=True)
  grads = _be.grad(loss_plain, argnums=(0, 1))(*primals)
  tangents = scaled_tangents_like(primals, seed=11)
  _, tangent_out = _be.jvp(loss_plain, primals, tangents)
  lhs = float(to_host(tangent_out))
  np.testing.assert_allclose(lhs, tree_dot(grads, tangents), rtol=1e-9)
  g_plain = np.asarray(to_host(grads[0]), dtype=float)
  g_ck = np.asarray(to_host(_be.grad(loss_ck)(*primals)), dtype=float)
  assert np.linalg.norm(g_ck - g_plain) / np.linalg.norm(g_plain) < 1e-9


@pytest.mark.parametrize("n_steps", [2, 20])
def test_cam_se_trajectory_gradient_growth_with_limiter_surrogate(cam_case, cam_case_smooth,
                                                                   n_steps):
  # Regression for the v1 surrogate (a swish clip, derivative up to 1.1),
  # whose tangent grew ~1.1x per limiter application and exploded over
  # long windows: the surrogate's trajectory gradient must stay finite and
  # within a factor 2 of the exact one.
  norms = {}
  for name, case in (("exact", cam_case), ("surrogate", cam_case_smooth)):
    loss = _rollout_loss_fn(case, use_checkpoint=True, n_steps=n_steps)
    grads = _be.grad(loss, argnums=(0, 1))(*_controls(case, ("T", "horizontal_wind")))
    flat = np.concatenate([np.asarray(to_host(g), dtype=float).ravel() for g in grads])
    assert np.all(np.isfinite(flat)), f"{name} trajectory gradient non-finite at {n_steps} steps"
    norms[name] = np.linalg.norm(flat)
  ratio = norms["surrogate"] / norms["exact"]
  assert 0.5 <= ratio <= 2.0, f"|grad| surrogate / exact = {ratio:.3e} at {n_steps} steps"
