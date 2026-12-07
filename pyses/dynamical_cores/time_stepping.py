import numpy as np
from .._config import get_backend as _get_backend
from .model_state import project_dynamics, sum_dynamics_series, sum_consistency_struct, project_scalar_3d
from .homme.explicit_terms import eval_explicit_tendency as eval_explicit_tendency_homme
from .cam_se.explicit_terms import eval_explicit_tendency as eval_explicit_tendency_se
from .cam_se.explicit_terms_theta import eval_explicit_tendency as eval_explicit_tendency_se_theta
from .shallow_water_3d.explicit_terms import eval_explicit_tendency as eval_explicit_tendency_sw
from .homme.implicit_terms import calc_implicit_update, advance_buoyancy_explicit
from .homme.explicit_terms import correct_state, project_w_tendency, interface_mass
from .utils_3d import midlevel_to_interface
from ..operations_2d.local_assembly import project_scalar_mortar, project_scalar_weighted_mortar
from .hyperviscosity import eval_hypervis_terms, advance_sponge_layer, scalar_harmonic_3d
from ..operations_2d.horizontal_grid import eval_cfl
from ..mpi.global_communication import global_sum
from .time_step import time_step_options, stability_info
from functools import partial
from frozendict import frozendict
from .physics_dynamics_coupling import coupling_types
from .model_info import cam_se_models, cam_se_stable_models, homme_models, shallow_water_models, hydrostatic_models, spherical_models
_be = _get_backend()
jit = _be.jit
jnp = _be.np
DEBUG = _be.debug


@partial(jit, static_argnames=["dims", "model", "apply_buoyant"])
def dynamics_tendency(dynamics,
                      static_forcing,
                      h_grid,
                      v_grid,
                      physics_config,
                      dims,
                      model,
                      moisture_species=None,
                      dry_air_species=None,
                      apply_buoyant=True):
  """
  Evaluate the explicit adiabatic tendency and apply DSS projection.

  Dispatches to the appropriate model's ``eval_explicit_tendency`` function
  (CAM-SE or HOMME) and then projects the raw discontinuous tendency onto
  the C0-continuous space via :func:`project_dynamics`.

  Parameters
  ----------
  dynamics : dict[str, Array]
      Current dynamics state from :func:`wrap_dynamics`.
  static_forcing : dict[str, Array]
      Time-invariant forcing from :func:`init_static_forcing`.
  h_grid : SpectralElementGrid
      Horizontal grid struct.
  v_grid : dict[str, Array]
      Vertical grid struct from :func:`init_vertical_grid`.
  physics_config : dict
      Physics configuration dict.
  dims : frozendict[str, int]
      Grid dimension tuple; static JIT argument.
  model : model_info.models
      Model identifier; selects HOMME or CAM-SE explicit tendency.
  moisture_species : dict[str, Array] or None, optional
      Moisture mixing-ratio fields (required for CAM-SE models).
  dry_air_species : dict[str, Array] or None, optional
      Dry-air species fields (required for CAM-SE models).

  Returns
  -------
  dynamics_tend_c0 : dict[str, Array]
      DSS-projected dynamics tendency.
  tracer_consist : dict[str, Array]
      Tracer-consistency flux struct from :func:`wrap_tracer_consist_dynamics`.
  """
  # cam_se_stable_models are a subset of cam_se_models, so test them first;
  # they use the skew-symmetric theta_d tendency in explicit_terms_theta.py.
  if model in cam_se_stable_models:
    dynamics_tend, tracer_consist = eval_explicit_tendency_se_theta(dynamics,
                                                                    static_forcing,
                                                                    moisture_species,
                                                                    dry_air_species,
                                                                    h_grid,
                                                                    v_grid,
                                                                    physics_config,
                                                                    model)
  elif model in cam_se_models:
    dynamics_tend, tracer_consist = eval_explicit_tendency_se(dynamics,
                                                              static_forcing,
                                                              moisture_species,
                                                              dry_air_species,
                                                              h_grid,
                                                              v_grid,
                                                              physics_config,
                                                              model)
  elif model in homme_models:
    dynamics_tend, tracer_consist = eval_explicit_tendency_homme(dynamics,
                                                                 static_forcing,
                                                                 h_grid,
                                                                 v_grid,
                                                                 physics_config,
                                                                 model,
                                                                 apply_buoyant=apply_buoyant)
  elif model in shallow_water_models:
    dynamics_tend, tracer_consist = eval_explicit_tendency_sw(dynamics,
                                                              static_forcing,
                                                              h_grid,
                                                              v_grid,
                                                              physics_config,
                                                              model)
  dynamics_tend_c0 = project_dynamics(dynamics_tend, h_grid, dims, model)
  return dynamics_tend_c0, tracer_consist


@partial(jit, static_argnames=["model"])
def enforce_conservation(dynamics,
                         static_forcing,
                         dt,
                         physics_config,
                         model,
                         h_grid=None):
  """
  Apply model-specific energy/mass conservation corrections after a dynamics step.

  For HOMME models this calls :func:`correct_state` to enforce discrete energy
  conservation.  For CAM-SE models no correction is applied and the state is
  returned unchanged.

  Parameters
  ----------
  dynamics : dict[str, Array]
      Dynamics state after an explicit time step.
  static_forcing : dict[str, Array]
      Time-invariant forcing from :func:`init_static_forcing`.
  dt : float
      Timestep size (s) used in the correction.
  physics_config : dict
      Physics configuration dict.
  model : model_info.models
      Model identifier.
  h_grid : SpectralElementGrid, optional
      Horizontal grid. The non-hydrostatic correction is pointwise, so on a
      mortar grid (``"mortar" in h_grid``) its lowest-level wind and surface
      ``w`` leave the constrained space; they go back through the projections
      weighted by their kinetic-energy masses, which can only remove energy.

  Returns
  -------
  dynamics_conserve : dict[str, Array]
      Dynamics state with conservation correction applied.
  """
  if model in cam_se_models:
    dynamics_conserve = dynamics
  else:
    dynamics_conserve = correct_state(dynamics, static_forcing, dt, physics_config, model)
    if model not in hydrostatic_models and h_grid is not None and "mortar" in h_grid:
      dynamics_conserve = _project_lower_boundary(dynamics_conserve, h_grid)
  return dynamics_conserve


def _project_lower_boundary(dynamics, h_grid):
  """
  Put the lowest-level wind and the surface ``w`` of a mortar-grid state back
  in the constrained space, weighted by ``d_mass`` and the interface mass.

  Parameters
  ----------
  dynamics : dict[str, Array]
      Non-hydrostatic dynamics state; only the lowest level is off the space.
  h_grid : SpectralElementGrid
      Non-conforming horizontal grid.

  Returns
  -------
  dynamics_out : dict[str, Array]
  """
  u, w, d_mass = dynamics["horizontal_wind"], dynamics["w_i"], dynamics["d_mass"]
  m_surf = interface_mass(midlevel_to_interface(d_mass))[:, :, :, -1]
  # one vmapped call for the two wind components and w, so the step holds one copy
  fields = jnp.stack((u[:, :, :, -1, 0], u[:, :, :, -1, 1], w[:, :, :, -1]), axis=-1)
  weights = jnp.stack((d_mass[:, :, :, -1], d_mass[:, :, :, -1], m_surf), axis=-1)
  projected = _be.vmap(partial(project_scalar_weighted_mortar, grid=h_grid),
                       in_axes=(-1, -1), out_axes=-1)(fields, weights)
  u_low, w_surf = projected[..., 0:2], projected[..., 2]
  dynamics_out = dict(dynamics)
  dynamics_out["horizontal_wind"] = jnp.concatenate((u[:, :, :, :-1, :], u_low[:, :, :, None, :]), axis=-2)
  dynamics_out["w_i"] = jnp.concatenate((w[:, :, :, :-1], w_surf[:, :, :, None]), axis=-1)
  return dynamics_out


# Fraction of the measured hyperviscosity stability limit used as the
# estimate for tensor hyperviscosity (eval_cfl_3d).
HYPERVIS_SAFETY = 0.8


def eval_tensor_hypervis_eigenvalue(h_grid, physics_config, dims, n_iter=200, seed=0):
  """
  Largest eigenvalue of the unit-coefficient tensor hyperviscosity operator.

  Power iteration on ``B f = P L_V P L f`` -- the operator that
  hyperviscosity applies to scalars, tracers and (component by component, in
  Cartesian coordinates) the wind: ``L`` the weak Laplacian, ``L_V`` its
  tensor form, ``P`` the DSS projection. ``B`` is self-adjoint and positive
  semi-definite in the mass-weighted inner product, whose Rayleigh quotient
  converges to the largest eigenvalue from below. An explicit Euler step of
  ``nu * B`` is stable for ``dt < 2 / (nu * lambda_max)``.

  The closed-form estimate of :func:`eval_cfl` (HOMME's tensorHV formula)
  does not describe this operator: on quasi-uniform cubed spheres (ne8-ne60,
  hypervis_scaling 3.2) it puts the limit 2.7x above the measured one,
  whose eigenvector is grid-scale and sits at the cube corners.

  Parameters
  ----------
  h_grid : SpectralElementGrid
  physics_config : dict
      Must contain ``"radius_earth"``.
  dims : frozendict[str, int]
  n_iter : int, optional
      Power iterations (default 200: converged to 1e-3 at ne8-ne60).
  seed : int, optional

  Returns
  -------
  lambda_max : float
      Largest eigenvalue (1/s per unit nu) of ``B``.
  """
  mass = h_grid["mass_matrix"][..., np.newaxis]
  real = mass > 0.0                     # excludes zero-padded ghost elements

  def apply(f):
    lap = project_scalar_3d(jnp.where(real, scalar_harmonic_3d(f, h_grid, physics_config), 0.0),
                            h_grid, dims)
    bilap = scalar_harmonic_3d(lap, h_grid, physics_config, apply_tensor=True)
    return project_scalar_3d(jnp.where(real, bilap, 0.0), h_grid, dims)

  def norm(f):
    return jnp.sqrt(global_sum(jnp.sum(mass * f * f)))
  rng = np.random.default_rng(seed)
  f = _be.array(rng.standard_normal(tuple(mass.shape)), elem_sharding_axis=0)
  f = project_scalar_3d(jnp.where(real, f, 0.0), h_grid, dims)
  f = f / norm(f)
  lam = 0.0
  for _ in range(n_iter):
    g = apply(f)
    lam = float(global_sum(jnp.sum(mass * f * g)))
    f = g / norm(g)
  return lam


def eval_cfl_3d(h_grid,
                physics_config,
                diffusion_config,
                dims,
                model):
  """
  Compute CFL-based stability time-step estimates for the 3-D dynamical core.

  Wraps :func:`eval_cfl` and appends a sponge-layer stability estimate when
  ``"sponge_layer"`` is present in ``diffusion_config``. For tensor
  hyperviscosity the hyperviscosity estimates are replaced by
  ``HYPERVIS_SAFETY`` times the limit measured on the operator
  (:func:`eval_tensor_hypervis_eigenvalue`); ``"dt_hypervis_tracer"`` is the
  same estimate for the tracer coefficient ``nu_tracer``.

  Parameters
  ----------
  h_grid : SpectralElementGrid
      Horizontal grid struct.
  physics_config : dict
      Physics configuration dict; ``"radius_earth"`` is forwarded to
      :func:`eval_cfl`.
  diffusion_config : dict
      Diffusion/hyperviscosity configuration dict; may contain
      ``"nu_ramp"`` and ``"nu_top"`` for sponge-layer estimates.
  dims : frozendict[str, int]
      Grid dimension tuple.
  model : model_info.models
      Model identifier forwarded to :func:`eval_cfl`.

  Returns
  -------
  cfl_info : dict[str, float]
      Stability time-step estimates including ``"dt_rk2_tracer"``,
      ``"dt_gravity_wave"``, ``"dt_hypervis_scalar"``, ``"dt_hypervis_vort"``,
      ``"dt_hypervis_div"``, ``"dt_hypervis_tracer"`` and ``"dt_sponge_layer"``.
      Each ``dt_hypervis_*`` is to be multiplied by the time stepper's
      stability constant (2 for Euler).
  """
  cfl_info, grid_info = eval_cfl(h_grid, physics_config["radius_earth"], diffusion_config, dims, sphere=model in spherical_models)
  max_norm_jac_inv = grid_info["max_norm_jac_inv"]

  def coeff(key):
    return float(diffusion_config[key]) if key in diffusion_config.keys() else 1.0
  nu, nu_d_mass, nu_div_fact = coeff("nu"), coeff("nu_d_mass"), coeff("nu_div_factor")
  nu_tracer = coeff("nu_tracer") if "nu_tracer" in diffusion_config.keys() else nu_d_mass
  tensor = "tensor_hypervis" in diffusion_config.keys()
  if tensor and "disable_diffusion" not in diffusion_config.keys():
    # Euler limit 2 / (nu lambda_max), so dt_hypervis = HYPERVIS_SAFETY / (nu lambda_max).
    norm_hvis = eval_tensor_hypervis_eigenvalue(h_grid, physics_config, dims) / HYPERVIS_SAFETY
  else:
    # eval_cfl's own operator norm, read off at unit coefficients.
    unit = dict(diffusion_config, nu=1.0, nu_d_mass=1.0, nu_div_factor=1.0)
    unit_info, _ = eval_cfl(h_grid, physics_config["radius_earth"], unit, dims,
                            sphere=model in spherical_models)
    norm_hvis = 1.0 / float(unit_info["dt_hypervis_scalar"])

  def dt_for(c):
    # A zero coefficient (e.g. nu_d_mass under diffusion_config_for_tracer_consist)
    # switches that diffusion off: no limit.
    return float("inf") if c == 0.0 else 1.0 / (c * norm_hvis)
  if tensor and "disable_diffusion" not in diffusion_config.keys():
    cfl_info["dt_hypervis_scalar"] = dt_for(nu_d_mass)
    cfl_info["dt_hypervis_vort"] = dt_for(nu)
    cfl_info["dt_hypervis_div"] = dt_for(nu_div_fact * nu)
  cfl_info["dt_hypervis_tracer"] = dt_for(nu_tracer)

  if "sponge_layer" in diffusion_config.keys():
    nu_top_max = jnp.max(diffusion_config["nu_ramp"]) * diffusion_config["nu_top"]
    sponge_layer_stab = 1.0 / (nu_top_max * ((grid_info["scale_inv"] * max_norm_jac_inv)**2) * grid_info["lambda_vis"])
    cfl_info["dt_sponge_layer"] = sponge_layer_stab
  else:
    cfl_info["dt_sponge_layer"] = 1e6
  return cfl_info


def init_timestep_config(dt_coupling,
                         h_grid,
                         physics_config,
                         diffusion_config,
                         dims,
                         model,
                         tracer_tstep_type=time_step_options.RK2,
                         hypervis_tstep_type=time_step_options.Euler,
                         dynamics_tstep_type=time_step_options.RK3_5STAGE,
                         sponge_tstep_type=time_step_options.Euler,
                         tracer_steps_per_coupling_interval=-1,
                         dyn_steps_per_tracer=-1,
                         hypervis_steps_per_dyn=-1,
                         sponge_steps_per_dyn=-1,
                         physics_dynamics_coupling=coupling_types.none,
                         print_cfl=DEBUG,
                         remap_search_tau=None,
                         cam_se_dynamics_form="T",
                         limiter_tau=None,
                         limiter_tau_A=None):
  """
  Build the time-stepping configuration dict for the 3-D dynamical core.

  Computes subcycle counts for tracer advection, dynamics, hyperviscosity, and
  the sponge layer from CFL stability estimates.  Each subcycle count is the
  maximum of the CFL-derived minimum and any user-supplied floor value.

  Parameters
  ----------
  dt_coupling : float
      Physics–dynamics coupling interval (s); the outer time step.
  h_grid : SpectralElementGrid
      Horizontal grid struct; forwarded to :func:`eval_cfl_3d`.
  physics_config : dict
      Physics configuration dict.
  diffusion_config : dict
      Diffusion/hyperviscosity configuration dict.
  dims : frozendict[str, int]
      Grid dimension tuple.
  model : model_info.models
      Model identifier.
  tracer_tstep_type : time_step_options, optional
      Time-stepping scheme for tracer advection (default: ``RK2``).
  hypervis_tstep_type : time_step_options, optional
      Time-stepping scheme for hyperviscosity (default: ``Euler``).
  dynamics_tstep_type : time_step_options, optional
      Time-stepping scheme for dynamics (default: ``RK3_5STAGE``).
  sponge_tstep_type : time_step_options, optional
      Time-stepping scheme for the sponge layer (default: ``Euler``).
  tracer_steps_per_coupling_interval : int, optional
      Minimum tracer subcycles per coupling interval; ``-1`` means CFL only.
  dyn_steps_per_tracer : int, optional
      Minimum dynamics subcycles per tracer step; ``-1`` means CFL only.
  hypervis_steps_per_dyn : int, optional
      Minimum hyperviscosity subcycles per dynamics step; ``-1`` means CFL only.
  sponge_steps_per_dyn : int, optional
      Minimum sponge-layer subcycles per dynamics step; ``-1`` means CFL only.
  physics_dynamics_coupling : coupling_types, optional
      Physics–dynamics coupling strategy (default: ``coupling_types.none``).
  print_cfl : bool, optional
      Currently unused; reserved for printing CFL diagnostics.
  remap_search_tau : float or None, optional
      Width (Pa) of the straight-through crossing-aware derivative for the
      dynamics remap's cell search (see :func:`zerroukat_remap`).  Opt-in for
      gradient studies; needed when model interfaces sit on reference
      interfaces, e.g. an atmosphere at rest.  ``None`` (default) keeps the
      production remap and omits the key from the returned config.
  limiter_tau : float or None, optional
      Width (mixing-ratio units) of the straight-through surrogate derivative
      for the tracer limiter's clip switches (see
      :func:`~pyses.operations_2d.limiters.clip_and_sum_limiter`). Opt-in for
      gradient studies: the value stays the exact limiter's. ``None``
      (default) keeps the production limiter and omits the key.
  limiter_tau_A : float or None, optional
      Width of the surrogate's redistribution-direction switch, in units of
      mixing ratio times scaled mass; ``None`` derives it from
      ``limiter_tau`` and a typical scaled mass. Ignored unless
      ``limiter_tau`` is set.
  cam_se_dynamics_form : {"T", "theta_d"}, optional
      Which formulation advances T-based CAM-SE dynamics: the temperature form
      of ``cam_se/explicit_terms.py`` (default, key omitted from the config) or
      the theta_d (``_stable``) variant. The theta_d form goes unstable in the
      moist baroclinic wave (uniform ne30 between days 5 and 6); the
      temperature form reaches day 9 at ne15, ne30 and on refined grids.

  Returns
  -------
  timestep_config : frozendict
      Nested frozen dict with sub-dicts ``"tracer_advection"``, ``"dynamics"``,
      ``"hyperviscosity"``, ``"sponge"`` (each containing ``"step_type"`` and
      ``"dt"``), plus integer subcycle counts and ``"physics_dt"``.
  """
  cfl_info = eval_cfl_3d(h_grid, physics_config, diffusion_config, dims, model)
  tracer_S = stability_info[tracer_tstep_type]
  hypervisc_S = stability_info[hypervis_tstep_type]
  dynamics_S = stability_info[dynamics_tstep_type]
  sponge_S = stability_info[sponge_tstep_type]
  # rkssp_euler_stability = cfl_info["dt_rkssp_euler"]
  dt_rk2_tracer = cfl_info["dt_rk2_tracer"]
  dt_gravity_wave = cfl_info["dt_gravity_wave"]
  dt_hypervis_scalar = cfl_info["dt_hypervis_scalar"]
  dt_hypervis_vort = cfl_info["dt_hypervis_vort"]
  dt_hypervis_div = cfl_info["dt_hypervis_div"]
  dt_sponge_layer = cfl_info["dt_sponge_layer"]

  # determine q_split
  max_dt_advect = tracer_S * dt_rk2_tracer
  max_dt_scalar = max_dt_advect
  if "disable_diffusion" not in diffusion_config.keys():
    # The tracer hyperviscosity is one explicit Euler step of the tracer step
    # (advance_tracers_rk2 applies 3 dt / 2 in the last stage, weighted 2 / 3),
    # with no subcycles: the tracer step must also respect its limit. Without
    # this, ne30 at a 1800 s coupling step took 600 s tracer steps, 1.34x the
    # limit; the limiter hid the resulting grid-scale growth at the cube corners.
    max_dt_scalar = min(max_dt_scalar,
                        stability_info[time_step_options.Euler] * cfl_info["dt_hypervis_tracer"])
  # we are assuming remap and tracer advection are done at the
  # same frequency!
  tracer_subcycle = max(int(dt_coupling / max_dt_scalar) + 1, tracer_steps_per_coupling_interval)
  dt_tracer = dt_coupling / tracer_subcycle

  # determine n_split
  max_dt_dynamics = dynamics_S * dt_gravity_wave / 2.0
  dynamics_subcycle = max(int(dt_tracer / max_dt_dynamics) + 1, dyn_steps_per_tracer)
  dt_dynamics = dt_tracer / dynamics_subcycle

  # determine hv_split
  max_dt_hypervis_scalar = hypervisc_S * dt_hypervis_scalar
  max_dt_hypervis_vort = hypervisc_S * dt_hypervis_vort
  max_dt_hypervis_div = hypervisc_S * dt_hypervis_div
  max_dt_hypervis = min([max_dt_hypervis_scalar,
                         max_dt_hypervis_vort,
                         max_dt_hypervis_div])
  hypervisc_subcycle = max(int(dt_dynamics / max_dt_hypervis) + 1, hypervis_steps_per_dyn)
  dt_hypervis = dt_dynamics / hypervisc_subcycle

  # determine sponge_split
  max_dt_sponge = sponge_S * dt_sponge_layer
  sponge_subcycle = max(int(dt_dynamics / max_dt_sponge) + 1, sponge_steps_per_dyn)
  dt_sponge = dt_dynamics / sponge_subcycle
  if print_cfl:
    print("CFL estimates:")
    # print(f"SSP preservation (120m/s) RKSSP euler step dt  < S * {rkssp_euler_stability}s")
    print(f"Stability: advective (120m/s)   dt_tracer = {dt_tracer}s <  {max_dt_advect}s")
    print(f"Stability: tracer hyperviscosity dt_tracer = {dt_tracer}s <  {max_dt_scalar}s")
    print(f"Stability: gravity wave(342m/s)   dt_dyn = {dt_dynamics}s  < {max_dt_dynamics}s")
    #  dt < S  1 / nu * norm_jac_inv_hypervis
    print(f"Stability: nu_d_mass  hyperviscosity dt = {dt_hypervis}s < {max_dt_hypervis_scalar}s")
    print(f"Stability: nu_vor hyperviscosity dt = {dt_hypervis}s < {max_dt_hypervis_vort}s")
    print(f"Stability: nu_div hyperviscosity dt = {dt_hypervis}s < {max_dt_hypervis_div}s")
    print(f"scaled nu_top viscosity CFL: dt = {dt_sponge}s < {max_dt_sponge}s")

  timestep_config = dict(tracer_advection=frozendict(step_type=tracer_tstep_type,
                                                     dt=dt_tracer),
                    dynamics=frozendict(step_type=dynamics_tstep_type,
                                        dt=dt_dynamics,
                                        tracer_consistency_frac=1.0 / tracer_subcycle),
                    hyperviscosity=frozendict(step_type=hypervis_tstep_type,
                                              dt=dt_hypervis,
                                              tracer_consistency_frac=1.0 / (tracer_subcycle * dynamics_subcycle)),
                    sponge=frozendict(step_type=sponge_tstep_type,
                                      dt=dt_sponge),
                    physics_dt=dt_coupling,
                    tracer_subcycle=tracer_subcycle,
                    dynamics_subcycle=dynamics_subcycle,
                    hypervis_subcycle=hypervisc_subcycle,
                    sponge_subcycle=sponge_subcycle,
                    physics_dynamics_coupling=physics_dynamics_coupling)
  if remap_search_tau is not None:
    timestep_config["remap_search_tau"] = float(remap_search_tau)
  if limiter_tau is not None:
    smoothing = {"limiter_tau": float(limiter_tau)}
    if limiter_tau_A is not None:
      smoothing["limiter_tau_A"] = float(limiter_tau_A)
    timestep_config["tracer_advection"] = frozendict(timestep_config["tracer_advection"],
                                                     ad_smoothing=frozendict(smoothing))
  if cam_se_dynamics_form not in ("theta_d", "T"):
    raise ValueError(f"cam_se_dynamics_form must be 'theta_d' or 'T', not {cam_se_dynamics_form!r}")
  if cam_se_dynamics_form != "T":
    timestep_config["cam_se_dynamics_form"] = cam_se_dynamics_form
  return frozendict(timestep_config)


@partial(jit, static_argnames=["dims", "model", "timestep_config"])
def advance_dynamics_euler(dynamics_in,
                           static_forcing,
                           h_grid,
                           v_grid,
                           physics_config,
                           timestep_config,
                           dims,
                           model,
                           moisture_species=None,
                           dry_air_species=None):
  """
  Advance the dynamics state by one forward-Euler step.

  Evaluates the explicit adiabatic tendency via :func:`dynamics_tendency`,
  applies a forward-Euler update, and enforces conservation.  The returned
  tracer-consistency struct is this step's own mass flux, unscaled: the
  coupling step averages it over the dynamics subcycles.

  Parameters
  ----------
  dynamics_in : dict[str, Array]
      Dynamics state at the start of the step.
  static_forcing : dict[str, Array]
      Time-invariant forcing.
  h_grid : SpectralElementGrid
      Horizontal grid struct.
  v_grid : dict[str, Array]
      Vertical grid struct.
  physics_config : dict
      Physics configuration dict.
  timestep_config : frozendict
      Time-stepping configuration from :func:`init_timestep_config`; static
      JIT argument.
  dims : frozendict[str, int]
      Grid dimension tuple; static JIT argument.
  model : model_info.models
      Model identifier; static JIT argument.
  moisture_species : dict[str, Array] or None, optional
      Moisture mixing-ratio fields (CAM-SE models).
  dry_air_species : dict[str, Array] or None, optional
      Dry-air species fields (CAM-SE models).

  Returns
  -------
  dynamics_out : dict[str, Array]
      Updated dynamics state after the Euler step.
  tracer_consist : dict[str, Array]
      Scaled tracer-consistency struct for this dynamics sub-step.
  """
  dt = timestep_config["dynamics"]["dt"]
  dynamics_tend_cont, tracer_consist = dynamics_tendency(dynamics_in,
                                                         static_forcing,
                                                         h_grid,
                                                         v_grid,
                                                         physics_config,
                                                         dims,
                                                         model,
                                                         moisture_species=moisture_species,
                                                         dry_air_species=dry_air_species)
  dynamics_out_discont = sum_dynamics_series([dynamics_in, dynamics_tend_cont],
                                             [1.0, dt],
                                             model)
  dynamics_out_cont = enforce_conservation(dynamics_out_discont,
                                           static_forcing,
                                           dt,
                                           physics_config,
                                           model,
                                           h_grid=h_grid)
  return dynamics_out_cont, tracer_consist


@partial(jit, static_argnames=["dims", "model", "timestep_config"])
def advance_hypervis_euler(dynamics,
                           static_forcing,
                           h_grid,
                           v_grid,
                           physics_config,
                           diffusion_config,
                           timestep_config,
                           dims,
                           model):
  """
  Advance the dynamics state through all hyperviscosity sub-steps.

  Applies ``timestep_config["hypervis_subcycle"]`` forward-Euler steps of
  biharmonic hyperviscosity via :func:`eval_hypervis_terms`, accumulating the
  scaled tracer-consistency struct across sub-steps.

  Parameters
  ----------
  dynamics : dict[str, Array]
      Dynamics state at the start of the hyperviscosity pass.
  static_forcing : dict[str, Array]
      Time-invariant forcing.
  h_grid : SpectralElementGrid
      Horizontal grid struct.
  v_grid : dict[str, Array]
      Vertical grid struct.
  physics_config : dict
      Physics configuration dict.
  diffusion_config : dict
      Hyperviscosity configuration from :func:`init_hypervis_config_const` or
      :func:`init_hypervis_config_tensor`.
  timestep_config : frozendict
      Time-stepping configuration; static JIT argument.
  dims : frozendict[str, int]
      Grid dimension tuple; static JIT argument.
  model : model_info.models
      Model identifier; static JIT argument.

  Returns
  -------
  state_out : dict[str, Array]
      Dynamics state after all hyperviscosity sub-steps.
  tracer_consist_total : dict[str, Array]
      Tracer-consistency struct averaged over the hypervis subcycles.  It is
      not scaled by the dynamics subcycle fraction; the coupling step averages
      over dynamics subcycles.
  """
  tracer_consist_frac = 1.0 / timestep_config["hypervis_subcycle"]
  hypervis_dt = timestep_config["hyperviscosity"]["dt"]

  def _one_subcycle(state_in):
    hypervis_rhs, tracer_consist = eval_hypervis_terms(state_in,
                                                       static_forcing,
                                                       h_grid,
                                                       v_grid,
                                                       dims,
                                                       physics_config,
                                                       diffusion_config,
                                                       model)
    state_next = sum_dynamics_series([state_in, hypervis_rhs], [1.0, hypervis_dt], model)
    return state_next, tracer_consist

  # First sub-cycle seeds the consistency accumulator (net effect: the running
  # total is tracer_consist_frac times the sum of every sub-cycle's struct); the
  # remaining sub-cycles run through ``scan`` so the body compiles once instead
  # of unrolling ``hypervis_subcycle`` copies.  hypervis_subcycle is a static
  # config value, so the ``> 1`` guard (avoiding an empty scan) is resolved at
  # trace time.
  state_out, tracer_consist = _one_subcycle(dynamics)
  tracer_consist_total = sum_consistency_struct(tracer_consist, tracer_consist,
                                                tracer_consist_frac, 0.0)

  if timestep_config["hypervis_subcycle"] > 1:
    def _hv_step(carry, _):
      state_out, tracer_consist_total = carry
      state_out, tracer_consist = _one_subcycle(state_out)
      tracer_consist_total = sum_consistency_struct(tracer_consist_total,
                                                    tracer_consist,
                                                    1.0,
                                                    tracer_consist_frac)
      return (state_out, tracer_consist_total), None

    (state_out, tracer_consist_total), _ = _be.scan(
        _hv_step, (state_out, tracer_consist_total),
        jnp.arange(timestep_config["hypervis_subcycle"] - 1))
  # Todo: figure out lower boundary correction.
  return state_out, tracer_consist_total


@partial(jit, static_argnames=["dims", "model", "timestep_config", "return_d_mass_avg"])
def advance_sponge_euler(dynamics,
                         h_grid,
                         physics_config,
                         diffusion_config,
                         timestep_config,
                         dims,
                         model,
                         return_d_mass_avg=False):
  """
  Advance the dynamics state through all sponge-layer sub-steps.

  Applies ``timestep_config["sponge_subcycle"]`` forward-Euler steps of the
  top-of-model sponge damping via :func:`advance_sponge_layer`.

  Parameters
  ----------
  dynamics : dict[str, Array]
      Dynamics state at the start of the sponge pass.
  h_grid : SpectralElementGrid
      Horizontal grid struct.
  physics_config : dict
      Physics configuration dict.
  diffusion_config : dict
      Diffusion configuration containing sponge-layer parameters.
  timestep_config : frozendict
      Time-stepping configuration; static JIT argument.
  dims : frozendict[str, int]
      Grid dimension tuple; static JIT argument.
  model : model_info.models
      Model identifier; static JIT argument.
  return_d_mass_avg : bool, optional
      Also return the layer mass averaged over the sub-steps (each sub-step's
      input). The sponge's layer-mass change is linear in it, which is what
      tracer consistency needs. Static JIT argument.

  Returns
  -------
  dynamics_out : dict[str, Array]
      Dynamics state after all sponge-layer sub-steps.
  d_mass_avg : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Only if ``return_d_mass_avg``.
  """
  # sponge_subcycle is a static config value; the empty-loop guard is resolved
  # at trace time, and the sub-cycles otherwise run through ``scan`` so the body
  # compiles once instead of unrolling ``sponge_subcycle`` copies.
  if timestep_config["sponge_subcycle"] == 0:
    return (dynamics, 1.0 * dynamics["d_mass"]) if return_d_mass_avg else dynamics

  def _sponge_step(carry, _):
    dynamics_out, d_mass_sum = carry
    d_mass_sum = d_mass_sum + dynamics_out["d_mass"]
    return (advance_sponge_layer(dynamics_out,
                                 timestep_config["sponge"]["dt"],
                                 h_grid,
                                 physics_config,
                                 diffusion_config,
                                 dims,
                                 model), d_mass_sum), None

  (dynamics_out, d_mass_sum), _ = _be.scan(_sponge_step, (dynamics, jnp.zeros_like(dynamics["d_mass"])),
                                           jnp.arange(timestep_config["sponge_subcycle"]))
  if return_d_mass_avg:
    return dynamics_out, d_mass_sum / timestep_config["sponge_subcycle"]
  return dynamics_out


def advance_implicit(dt_implicit,
                      dynamics_before_implicit,
                      static_forcing,
                      v_grid,
                      physics_config,
                      model,
                      alpha_dts=None,
                      dynamics_series=None,
                      h_grid=None):
  """
  Vertically implicit (HEVI) stage of the non-hydrostatic models; identity for hydrostatic ones.

  The column solve is pointwise and nonlinear, so on a non-conforming grid its
  output leaves the constrained space. With ``h_grid`` given and ``"mortar"
  in h_grid``, ``w_i`` goes back through the interface-mass-weighted projection
  (which only removes vertical kinetic energy) and ``phi_i`` through ``P_h``.
  """
  if model not in hydrostatic_models:
    if dynamics_series is not None:
      nh_vars_before_implicit = advance_buoyancy_explicit(
          alpha_dts,
          dynamics_series,
          dynamics_before_implicit["w_i"],
          dynamics_before_implicit["phi_i"],
          static_forcing,
          physics_config,
          v_grid,
          model)
    else:
      nh_vars_before_implicit = {"w_i": dynamics_before_implicit["w_i"],
                                 "phi_i": dynamics_before_implicit["phi_i"]}
    dyn_with_imp = calc_implicit_update(dt_implicit,
                                        nh_vars_before_implicit,
                                        dynamics_before_implicit,
                                        static_forcing,
                                        v_grid,
                                        physics_config,
                                        model)
    if h_grid is not None and "mortar" in h_grid:
      dyn_with_imp = dict(dyn_with_imp)
      dyn_with_imp["w_i"] = project_w_tendency(dyn_with_imp["w_i"], dyn_with_imp["d_mass"], h_grid)
      dyn_with_imp["phi_i"] = _be.vmap(partial(project_scalar_mortar, grid=h_grid),
                                       in_axes=-1, out_axes=-1)(dyn_with_imp["phi_i"])
  else:
    dyn_with_imp = dynamics_before_implicit
  return dyn_with_imp


@partial(jit, static_argnames=["dims", "model", "timestep_config"])
def advance_dynamics_ullrich_5stage(dynamics_in,
                                    static_forcing,
                                    h_grid,
                                    v_grid,
                                    physics_config,
                                    timestep_config,
                                    dims,
                                    model,
                                    moisture_species=None,
                                    dry_air_species=None):
  """
  Advance the dynamics state by one step of the Ullrich 5-stage RK3 scheme.

  Implements the low-storage 5-stage third-order Runge–Kutta method of
  Ullrich et al. with five explicit tendency evaluations and a final
  weighted combination using only two stored states.  The tracer-consistency
  struct is accumulated from stage 1 and stage 5 with weights 1/4 and 3/4.

  Parameters
  ----------
  dynamics_in : dict[str, Array]
      Dynamics state at the start of the step.
  static_forcing : dict[str, Array]
      Time-invariant forcing.
  h_grid : SpectralElementGrid
      Horizontal grid struct.
  v_grid : dict[str, Array]
      Vertical grid struct.
  physics_config : dict
      Physics configuration dict.
  timestep_config : frozendict
      Time-stepping configuration from :func:`init_timestep_config`; static
      JIT argument.
  dims : frozendict[str, int]
      Grid dimension tuple; static JIT argument.
  model : model_info.models
      Model identifier; static JIT argument.
  moisture_species : dict[str, Array] or None, optional
      Moisture mixing-ratio fields (CAM-SE models).
  dry_air_species : dict[str, Array] or None, optional
      Dry-air species fields (CAM-SE models).

  Returns
  -------
  final_state : dict[str, Array]
      Updated dynamics state after the 5-stage step.
  tracer_consist_total : dict[str, Array]
      Tracer-consistency struct for this step: the mass flux of stages 1 and
      5 with the final-stage weights 1/4 and 3/4.  It is not scaled by the
      dynamics subcycle fraction; the coupling step averages over subcycles.
  """
  horiz_exp_vert_imp = timestep_config["dynamics"]["step_type"] == time_step_options.RK3_5STAGE_HEVI
  # When the IMEX scheme is active the buoyancy ``(g w, g (mu - 1))``
  # contributions are handled in ``advance_implicit`` via
  # ``advance_buoyancy_explicit``; the explicit RK3 stages must omit
  # them or the per-stage state would double-count gravity-buoyancy
  # coupling.
  apply_buoyant = not horiz_exp_vert_imp

  dt = timestep_config["dynamics"]["dt"]
  dt_1 = dt / 5.0
  dynamics_tend, tracer_consist_0 = dynamics_tendency(dynamics_in,
                                                      static_forcing,
                                                      h_grid,
                                                      v_grid,
                                                      physics_config,
                                                      dims,
                                                      model,
                                                      moisture_species=moisture_species,
                                                      dry_air_species=dry_air_species,
                                                      apply_buoyant=apply_buoyant)
  dynamics_keep = sum_dynamics_series([dynamics_in, dynamics_tend], [1.0, dt_1], model)
  dynamics_keep = enforce_conservation(dynamics_keep,
                                       static_forcing,
                                       dt_1,
                                       physics_config,
                                       model,
                                       h_grid=h_grid)
  if horiz_exp_vert_imp:
    dynamics_keep = advance_implicit(dt_1,
                                    dynamics_keep,
                                    static_forcing,
                                    v_grid,
                                    physics_config,
                                    model,
                                    h_grid=h_grid)

  dynamics_tend, _ = dynamics_tendency(dynamics_keep,
                                       static_forcing,
                                       h_grid,
                                       v_grid,
                                       physics_config,
                                       dims,
                                       model,
                                       moisture_species=moisture_species,
                                       dry_air_species=dry_air_species,
                                       apply_buoyant=apply_buoyant)
  dt_2 = dt / 5.0
  dynamics_tmp = sum_dynamics_series([dynamics_in, dynamics_tend],
                                     [1.0, dt_2],
                                     model)
  dynamics_tmp = enforce_conservation(dynamics_tmp,
                                      static_forcing,
                                      dt_2,
                                      physics_config,
                                      model,
                                      h_grid=h_grid)
  if horiz_exp_vert_imp:
    dynamics_tmp = advance_implicit(dt_2,
                                    dynamics_tmp,
                                    static_forcing,
                                    v_grid,
                                    physics_config,
                                    model,
                                    h_grid=h_grid)

  dynamics_tend, _ = dynamics_tendency(dynamics_tmp,
                                       static_forcing,
                                       h_grid,
                                       v_grid,
                                       physics_config,
                                       dims,
                                       model,
                                       moisture_species=moisture_species,
                                       dry_air_species=dry_air_species,
                                       apply_buoyant=apply_buoyant)
  dt_3 = dt / 3.0
  dynamics_tmp = sum_dynamics_series([dynamics_in, dynamics_tend],
                                     [1.0, dt_3],
                                     model)
  dynamics_tmp = enforce_conservation(dynamics_tmp,
                                      static_forcing,
                                      dt_3,
                                      physics_config,
                                      model,
                                      h_grid=h_grid)
  if horiz_exp_vert_imp:
    dynamics_tmp = advance_implicit(dt_3,
                                    dynamics_tmp,
                                    static_forcing,
                                    v_grid,
                                    physics_config,
                                    model,
                                    h_grid=h_grid)

  dynamics_tend, _ = dynamics_tendency(dynamics_tmp,
                                       static_forcing,
                                       h_grid,
                                       v_grid,
                                       physics_config,
                                       dims,
                                       model,
                                       moisture_species=moisture_species,
                                       dry_air_species=dry_air_species,
                                       apply_buoyant=apply_buoyant)
  dt_4 = 2.0 * dt / 3.0
  dynamics_tmp = sum_dynamics_series([dynamics_in, dynamics_tend],
                                     [1.0, dt_4],
                                     model)
  dynamics_tmp = enforce_conservation(dynamics_tmp,
                                      static_forcing,
                                      dt_4,
                                      physics_config,
                                      model,
                                      h_grid=h_grid)
  if horiz_exp_vert_imp:
    dynamics_tmp = advance_implicit(dt_4,
                                    dynamics_tmp,
                                    static_forcing,
                                    v_grid,
                                    physics_config,
                                    model,
                                    h_grid=h_grid)

  dynamics_tend, tracer_consist_1 = dynamics_tendency(dynamics_tmp,
                                                      static_forcing,
                                                      h_grid,
                                                      v_grid,
                                                      physics_config,
                                                      dims,
                                                      model,
                                                      moisture_species=moisture_species,
                                                      dry_air_species=dry_air_species,
                                                      apply_buoyant=apply_buoyant)

  # Final stage of the Kinnmark--Gray / Ullrich RK(5,3):
  #
  #   u^{n+1} = u^n + (dt/4) F(u^n) + (3 dt/4) F(u^{(4)})
  #
  # in the low-storage two-register form (using dt F(u^n) = 5 (u1 - u^n)):
  #
  #   u^{n+1} = (5 u1 - u^n)/4 + (3 dt/4) F(u^{(4)})
  #           = (5/4) [u1 + (3 dt/5) F(u^{(4)})] - (1/4) u^n
  #
  # The weights on u^n and u1 sum to 1 (-1/4 + 5/4), so a steady state
  # (F == 0, hence u1 == u^n) is preserved exactly.
  dynamics_last = sum_dynamics_series([dynamics_keep,
                                       dynamics_tend],
                                       [1.0,
                                        3.0 * dt / 5.0],
                                        model)

  dynamics_last = enforce_conservation(dynamics_last,
                                       static_forcing,
                                       3.0 * dt / 5.0,
                                       physics_config,
                                       model,
                                       h_grid=h_grid)

  final_state = sum_dynamics_series([dynamics_in,
                                     dynamics_last],
                                    [-1.0 / 4.0,
                                     5.0 / 4.0],
                                     model)
  if horiz_exp_vert_imp:
    final_state = advance_implicit(8.0 * dt / 18.0,
                                  final_state,
                                  static_forcing,
                                  v_grid,
                                  physics_config,
                                  model,
                                  alpha_dts=[5.0 * dt / 18.0,
                                              dt / 36.0],
                                  dynamics_series=[dynamics_in,
                                                   dynamics_keep],
                                  h_grid=h_grid)

  # The weights match the final stage, u^{n+1} = u^n + (dt/4) F(u^n) +
  # (3 dt/4) F(u^{(4)}), so the flux reproduces this step's mass update.
  # Averaging over dynamics subcycles happens once, in the coupling step.
  tracer_consist_total = sum_consistency_struct(tracer_consist_0,
                                                tracer_consist_1,
                                                1.0 / 4.0,
                                                3.0 / 4.0)
  return final_state, tracer_consist_total