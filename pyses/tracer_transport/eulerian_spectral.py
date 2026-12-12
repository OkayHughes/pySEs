from .._config import get_backend as _get_backend
import numpy as np
from ..operations_2d.local_assembly import minmax_scalar, project_scalar
from ..dynamical_cores.operators_3d import horizontal_divergence_3d
from ..dynamical_cores.hyperviscosity import scalar_harmonic_3d
from ..operations_2d.limiters import full_limiter, clip_and_sum_limiter
from . import mortar_fct
from .mortar_fct import assemble_tracer_fct
from functools import partial
_be = _get_backend()
jnp = _be.np
jit = _be.jit


@partial(jit, static_argnames=["dims", "max", "smooth_tau"])
def minmax_scalar_3d(scalar,
                     h_grid,
                     dims,
                     max=True,
                     smooth_tau=None):
  """
  Compute the element-local min or max of a 3-D scalar field via DSS.

  Applies ``minmax_scalar`` level-by-level, gathering the global minimum
  (or maximum) at each GLL node over all elements sharing that node.

  Parameters
  ----------
  scalar : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      3-D scalar field on the GLL grid.
  h_grid : SpectralElementGrid
      Horizontal spectral element grid.
  dims : frozendict[str, int]
      Grid dimension parameters.
  max : bool, optional
      If True compute the maximum; if False compute the minimum
      (default: True).
  smooth_tau : float or None, optional
      Straight-through tie split of :func:`minmax_scalar` (default: exact).

  Returns
  -------
  result : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Field with each node replaced by the DSS-global min or max.
  """
  sph_op = partial(minmax_scalar, grid=h_grid, max=max, dims=dims, smooth_tau=smooth_tau)
  return _be.vmap(sph_op, in_axes=-1, out_axes=-1)(scalar)


@partial(jit, static_argnames=["dims"])
def project_tracer_3d(scalar,
                      h_grid,
                      dims):
  """
  Project a 3-D scalar tracer onto the continuous spectral element space (DSS).

  Applies ``project_scalar`` level-by-level via ``vmap_1d_apply``.

  Parameters
  ----------
  scalar : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      3-D discontinuous tracer field.
  h_grid : SpectralElementGrid
      Horizontal spectral element grid.
  dims : frozendict[str, int]
      Grid dimension parameters.

  Returns
  -------
  scalar_cont : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Globally continuous (C0) tracer field.
  """
  sph_op = partial(project_scalar, grid=h_grid, dims=dims)
  return _be.vmap(sph_op, in_axes=-1, out_axes=-1)(scalar)


@partial(jit, static_argnames=["dims", "smooth_tau"])
def calc_minmax(tracers, grid, dims, smooth_tau=None):
  """
  Compute DSS-global element-wise min and max for a batch of 3-D tracers.

  Parameters
  ----------
  tracers : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Stacked tracer fields (mixing ratios).
  grid : SpectralElementGrid
      Horizontal spectral element grid.
  dims : frozendict[str, int]
      Grid dimension parameters.
  smooth_tau : float or None, optional
      Opt-in straight-through tie split (mixing-ratio units) for all three
      reductions — element min/max, the DSS min/max over shared nodes, and
      the final min/max over the element's nodes. Values are exact; the
      derivative is a softmax-weighted mean over values within ~``smooth_tau``
      of the extremum. The bounds tie exactly by construction (an extremum
      on a shared node is the same value in both elements; interior nodes
      hold the element's own extremum), and the exact derivative splits
      over whichever set is tied, which a 1-ulp change reshuffles.
      ``None`` (default): exact reductions.

  Returns
  -------
  tracer_elem_lev_mins : Array[tuple[n_tracers, elem_idx, lev_idx], Float]
      Element-level global minimum for each tracer.
  tracer_elem_lev_maxs : Array[tuple[n_tracers, elem_idx, lev_idx], Float]
      Element-level global maximum for each tracer.
  """
  if smooth_tau is None:
    reduce_min = jnp.min
    reduce_max = jnp.max
  else:
    from ..smoothing import soft_reduce_max, soft_reduce_min

    def reduce_min(x, axis):
      return soft_reduce_min(x, axis, smooth_tau)

    def reduce_max(x, axis):
      return soft_reduce_max(x, axis, smooth_tau)
  minvals = reduce_min(tracers, axis=(2, 3))
  maxvals = reduce_max(tracers, axis=(2, 3))
  # vmap over the leading tracer axis instead of a Python loop: one batched DSS
  # min/max exchange rather than n_tracers skinny ones (the DSS indices are
  # unbatched, only the payload is batched).  node_shape broadcasts the
  # per-(elem, lev) extremum back over the (npt, npt) block minmax_scalar_3d
  # expects.
  node_shape = tracers.shape[1:]

  def per_tracer_min(minv):
    field = jnp.broadcast_to(minv[:, np.newaxis, np.newaxis, :], node_shape)
    return reduce_min(minmax_scalar_3d(field, grid, dims, max=False, smooth_tau=smooth_tau),
                      axis=(1, 2))

  def per_tracer_max(maxv):
    field = jnp.broadcast_to(maxv[:, np.newaxis, np.newaxis, :], node_shape)
    return reduce_max(minmax_scalar_3d(field, grid, dims, max=True, smooth_tau=smooth_tau),
                      axis=(1, 2))

  tracer_elem_lev_mins = _be.vmap(per_tracer_min)(minvals)
  tracer_elem_lev_maxs = _be.vmap(per_tracer_max)(maxvals)
  return tracer_elem_lev_mins, tracer_elem_lev_maxs


@partial(jit, static_argnames=["dims", "limiter_tau", "limiter_tau_A"])
def tracer_euler_step(tracer_mass_stacked,
                      dt,
                      u_d_mass_avg,
                      interim_d_mass,
                      d_mass_for_limiter,
                      hypervis_tracer_tend,
                      physics_config,
                      grid,
                      dims,
                      limiter_tau=None,
                      limiter_tau_A=None):
  """
  Advance a batch of tracer-mass fields by one Euler substep with flux-form advection and limiting.

  Parameters
  ----------
  tracer_mass_stacked : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Stacked tracer-mass fields (mixing ratio * layer thickness).
  dt : float
      Substep size in seconds.
  u_d_mass_avg : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx, 2], Float]
      Time-averaged thickness-weighted wind ``h * u``.
  interim_d_mass : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Estimated layer thickness at the interim time level (used to compute velocity).
  d_mass_for_limiter : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer thickness used as the denominator in the flux limiter.
  hypervis_tracer_tend : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Hyperviscosity tendency to add (set to zeros if not used).
  physics_config : dict[str, Any]
      Physical constants (e.g. ``radius_earth``).
  grid : SpectralElementGrid
      Horizontal spectral element grid.
  dims : frozendict[str, int]
      Grid dimension parameters.
  limiter_tau, limiter_tau_A : float or None, optional
      Straight-through surrogate widths for the limiter's derivative (static;
      ``None``: the exact limiter's derivative): ``limiter_tau`` for the clip
      switches (:func:`~pyses.operations_2d.limiters.clip_and_sum_limiter`)
      and the bound ties (:func:`calc_minmax`), ``limiter_tau_A`` for the
      redistribution direction.

  Returns
  -------
  tracer_mass_out : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Updated stacked tracer-mass fields after one Euler substep.
  """
  interim_velocity = u_d_mass_avg / interim_d_mass[:, :, :, :, np.newaxis]
  tracer_mins, tracer_maxs = calc_minmax(tracer_mass_stacked / interim_d_mass, grid, dims,
                                         smooth_tau=limiter_tau)
  mortar = "mortar" in grid
  report = mortar and mortar_fct.diagnostics_enabled()
  if mortar:
    # the continuous mass the next stage divides by (handoff section 2.8)
    d_mass_new = project_tracer_3d(d_mass_for_limiter, grid, dims)

  # vmap the per-tracer advect/limit/project over the leading tracer axis
  # (tracer_mass, hypervis tendency, and the two limiter bounds are all batched
  # at axis 0; the wind, grid and limiter thickness are shared).
  def per_tracer(tracer_mass, hypervis_tend, tracer_min, tracer_max):
    tracer_tend = -horizontal_divergence_3d(tracer_mass[:, :, :, :, np.newaxis] * interim_velocity,
                                            grid,
                                            physics_config)
    tracer_out = tracer_mass + dt * tracer_tend + hypervis_tend
    tracer_out = clip_and_sum_limiter(tracer_out, grid["mass_matrix"],
                                      tracer_min, tracer_max, d_mass_for_limiter,
                                      smooth_tau=limiter_tau, smooth_tau_A=limiter_tau_A)
    if not mortar:
      return project_tracer_3d(tracer_out, grid, dims)
    # bound-preserving assembly in place of P_h; the bounds are the ones the
    # limited values satisfy (the limiter relaxes a bound to an out-of-bound element mean)
    q_star = tracer_out / d_mass_for_limiter
    if limiter_tau is None:
      lo = jnp.minimum(tracer_min, jnp.min(q_star, axis=(1, 2)))
      hi = jnp.maximum(tracer_max, jnp.max(q_star, axis=(1, 2)))
    else:
      # a clipped node sits exactly on its bound, so these tie by construction:
      # exact values, soft tie split for the derivative
      from ..smoothing import soft_reduce_max, soft_reduce_min
      n_elem, n_i, n_j, n_lev = q_star.shape
      nodes = q_star.reshape((n_elem, n_i * n_j, n_lev))
      lo = soft_reduce_min(jnp.concatenate([tracer_min[:, None, :], nodes], axis=1), 1, limiter_tau)
      hi = soft_reduce_max(jnp.concatenate([tracer_max[:, None, :], nodes], axis=1), 1, limiter_tau)
    if not report:
      return assemble_tracer_fct(q_star, d_mass_for_limiter, lo, hi, d_mass_new, grid, dims,
                                 smooth_tau=limiter_tau)
    mass, alpha_flux, abs_flux, violation = assemble_tracer_fct(q_star, d_mass_for_limiter, lo, hi, d_mass_new,
                                                                grid, dims, diagnostics="sums",
                                                                smooth_tau=limiter_tau)
    tol = 1e-13
    relaxations = jnp.sum(lo < tracer_min - tol) + jnp.sum(hi > tracer_max + tol)
    return mass, relaxations, alpha_flux, abs_flux, violation

  if not report:
    return _be.vmap(per_tracer)(tracer_mass_stacked, hypervis_tracer_tend, tracer_mins, tracer_maxs)
  mass, relaxations, alpha_flux, abs_flux, violation = _be.vmap(per_tracer)(
      tracer_mass_stacked, hypervis_tracer_tend, tracer_mins, tracer_maxs)
  mortar_fct.emit_diagnostics(relaxations, alpha_flux, abs_flux, violation)
  return mass


@partial(jit, static_argnames=["dims"])
def calc_hypervis_tend_tracer(tracer_mass, d_mass, d_mass_scale, grid, dims, dt, physics_config, diffusion_config):
  """
  Compute the fourth-order hyperviscosity tendency for a batch of tracer-mass fields.

  As in HOMME's ``euler_step``, the operand is the mixing ratio times a layer
  mass scale, ``q * d_mass_scale``, so a constant mixing ratio is diffused
  exactly like ``d_mass_scale``. The operator matches the one the dynamics
  applies to the layer mass (plain Laplacian, projection, then the tensor
  Laplacian, as in HOMME), so for ``q = 1`` the tendency is the dynamics'
  layer-mass hyperviscosity, unprojected. The second return value is that ``q = 1``
  tendency, for the limiter's layer mass.

  Parameters
  ----------
  tracer_mass : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Stacked tracer-mass fields.
  d_mass : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer mass that ``tracer_mass`` is relative to; ``q = tracer_mass / d_mass``.
  d_mass_scale : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer mass scale multiplying ``q`` in the operand.
  grid : SpectralElementGrid
      Horizontal spectral element grid.
  dims : frozendict[str, int]
      Grid dimension parameters.
  dt : float
      Timestep (seconds) used to scale the tendency.
  physics_config : dict[str, Any]
      Physical constants (e.g. ``radius_earth``).
  diffusion_config : dict[str, Any]
      Hyperviscosity config; must contain ``"nu_tracer"``.

  Returns
  -------
  tracer_mass_tend : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Hyperviscosity tendency for each tracer-mass field.
  d_mass_tend : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      The tendency of a tracer with ``q = 1``.
  """
  apply_tensor = "tensor_hypervis" in diffusion_config.keys()

  def biharmonic(operand):
    harmonic = scalar_harmonic_3d(operand, grid, physics_config)
    harmonic = project_tracer_3d(harmonic, grid, dims)
    return -diffusion_config["nu_tracer"] * dt * scalar_harmonic_3d(harmonic, grid, physics_config,
                                                                     apply_tensor=apply_tensor)

  # vmap over the leading tracer axis (d_mass_scale, grid and coefficients are shared)
  tracer_tend = _be.vmap(lambda m: biharmonic(m / d_mass * d_mass_scale))(tracer_mass)
  return tracer_tend, biharmonic(d_mass_scale)


@jit
def calc_sponge_tend_tracer(tracer_mass, d_mass, d_mass_scale, grid, dt, physics_config, diffusion_config):
  """
  Tracer counterpart of the sponge layer's layer-mass diffusion.

  The sponge (:func:`~pyses.dynamical_cores.hyperviscosity.advance_sponge_layer`)
  adds ``nu_top * nu_ramp * lap(d_mass)`` on its top levels. Applying the same
  operator to ``q * d_mass_scale`` gives, for ``q = 1``, exactly that change
  (unprojected), so a constant mixing ratio stays constant.

  Parameters
  ----------
  tracer_mass : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Stacked tracer-mass fields.
  d_mass : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer mass that ``tracer_mass`` is relative to.
  d_mass_scale : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer mass averaged over the sponge sub-steps.
  grid : SpectralElementGrid
      Horizontal spectral element grid.
  dt : float
      Timestep (seconds) used to scale the tendency.
  physics_config : dict[str, Any]
      Physical constants.
  diffusion_config : dict[str, Any]
      Must contain ``"nu_top"`` and ``"nu_ramp"``.

  Returns
  -------
  tracer_mass_tend : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Sponge tendency of each tracer mass (zero below the sponge).
  d_mass_tend : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      The tendency of a tracer with ``q = 1``.
  """
  nu_ramp = diffusion_config["nu_top"] * diffusion_config["nu_ramp"]
  n_sponge = int(np.prod(nu_ramp.shape))

  def laplacian(operand):
    top = dt * nu_ramp * scalar_harmonic_3d(operand[..., :n_sponge], grid, physics_config)
    return jnp.concatenate((top, jnp.zeros_like(operand[..., n_sponge:])), axis=-1)

  tracer_tend = _be.vmap(lambda m: laplacian(m / d_mass * d_mass_scale))(tracer_mass)
  return tracer_tend, laplacian(d_mass_scale)


@jit
def intermediate_d_mass_dynamics(d_mass_init, d_mass_tend_avg_cont, dt_total, step):
  """
  Estimate the layer thickness at an intermediate RK2 stage.

  Parameters
  ----------
  d_mass_init : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer thickness at the start of the timestep.
  d_mass_tend_avg_cont : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Projected (C0) layer-thickness tendency from the dynamics step.
  dt_total : float
      Full dynamics timestep in seconds.
  step : int
      RK substep index (0, 1, or 2).

  Returns
  -------
  d_mass_intermediate : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Estimated layer thickness at stage ``step``.
  """
  return d_mass_init + step * dt_total / 2.0 * d_mass_tend_avg_cont


@jit
def limiter_d_mass(d_mass_init, d_mass_tend_avg, d_mass_tend_avg_cont, dt_total, step):
  """
  Compute the layer thickness used as the denominator in the flux limiter.

  Parameters
  ----------
  d_mass_init : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer thickness at the start of the timestep.
  d_mass_tend_avg : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Discontinuous layer-thickness tendency from the dynamics step.
  d_mass_tend_avg_cont : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Projected (C0) layer-thickness tendency.
  dt_total : float
      Full dynamics timestep in seconds.
  step : int
      RK substep index (0, 1, or 2).

  Returns
  -------
  d_mass_limiter : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer thickness for use in the limiter denominator at stage ``step``.
  """
  return d_mass_init + dt_total / 2.0 * (step * d_mass_tend_avg_cont + d_mass_tend_avg)


@partial(jit, static_argnames=["dims", "timestep_config"])
def advance_tracers_rk2(tracer_mass_in,
                        d_mass_init,
                        u_d_mass_avg,
                        d_mass_tend_dyn,
                        grid,
                        physics_config,
                        diffusion_config,
                        timestep_config,
                        dims,
                        d_mass_hypervis_tend=None,
                        d_mass_hypervis_avg=None,
                        d_mass_sponge_avg=None):
  """
  Advance a batch of tracer-mass fields by one tracer timestep using a 3-stage RK2 scheme.

  The scheme uses three equal substeps of size ``dt / 2``, with a final
  averaging step to give second-order accuracy.  Hyperviscosity is applied
  only in the last substep.

  Parameters
  ----------
  tracer_mass_in : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Stacked tracer-mass fields at the start of the tracer timestep.
  d_mass_init : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer thickness at the start of the tracer timestep.
  u_d_mass_avg : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx, 2], Float]
      Time-averaged thickness-weighted wind from the dynamics step.
  d_mass_tend_dyn : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Layer-thickness tendency from the dynamics step.
  grid : SpectralElementGrid
      Horizontal spectral element grid.
  physics_config : dict[str, Any]
      Physical constants (e.g. ``radius_earth``).
  diffusion_config : dict[str, Any]
      Hyperviscosity configuration.
  timestep_config : frozendict
      Time-step config; must contain ``"tracer_advection"`` with ``"dt"``.
  dims : frozendict[str, int]
      Grid dimension parameters.
  d_mass_hypervis_tend : Array or None, optional
      Hyperviscosity layer-thickness tendency for tracer consistency.
  d_mass_hypervis_avg : Array or None, optional
      Average layer thickness from the hyperviscosity step, used to scale
      tracer hyperviscosity.
  d_mass_sponge_avg : Array or None, optional
      Layer mass averaged over the sponge sub-steps. When given, the tracers
      get the sponge's Laplacian of ``q * d_mass_sponge_avg`` on the sponge
      levels, so they follow the sponge's layer-mass change.

  Returns
  -------
  tracer_mass_out : Array[tuple[n_tracers, elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Updated stacked tracer-mass fields after one tracer timestep.
  """
  d_mass_tend_dyn_cont = project_tracer_3d(d_mass_tend_dyn, grid, dims)
  dt = timestep_config["tracer_advection"]["dt"]
  # Opt-in straight-through limiter derivative (absent: the exact limiter).
  smoothing = timestep_config["tracer_advection"].get("ad_smoothing", {})
  limiter = dict(limiter_tau=smoothing.get("limiter_tau"),
                 limiter_tau_A=smoothing.get("limiter_tau_A"))
  num_rk_stages = 3
  if d_mass_hypervis_avg is not None:
    hypervis_d_mass_scale = d_mass_hypervis_avg
  else:
    hypervis_d_mass_scale = jnp.ones_like(tracer_mass_in[0, :, :, :, :])
    if "disable_diffusion" not in diffusion_config.keys():
      hypervis_d_mass_scale *= diffusion_config["d_mass_tracer"][np.newaxis, np.newaxis, np.newaxis, :]
  intermediate_d_mass = intermediate_d_mass_dynamics(d_mass_init, d_mass_tend_dyn_cont, dt, 0)
  d_mass_limiter = limiter_d_mass(d_mass_init, d_mass_tend_dyn, d_mass_tend_dyn_cont, dt, 0)
  tracer_mass_out = tracer_euler_step(tracer_mass_in,
                                      dt / 2.0,
                                      u_d_mass_avg,
                                      intermediate_d_mass,
                                      d_mass_limiter,
                                      jnp.zeros_like(tracer_mass_in),
                                      physics_config,
                                      grid,
                                      dims,
                                      **limiter)
  intermediate_d_mass = intermediate_d_mass_dynamics(d_mass_init, d_mass_tend_dyn_cont, dt, 1)
  d_mass_limiter = limiter_d_mass(d_mass_init, d_mass_tend_dyn, d_mass_tend_dyn_cont, dt, 1)

  tracer_mass_out = tracer_euler_step(tracer_mass_out,
                                      dt / 2.0,
                                      u_d_mass_avg,
                                      intermediate_d_mass,
                                      d_mass_limiter,
                                      jnp.zeros_like(tracer_mass_in),
                                      physics_config,
                                      grid,
                                      dims,
                                      **limiter)
  intermediate_d_mass = intermediate_d_mass_dynamics(d_mass_init, d_mass_tend_dyn_cont, dt, 2)
  d_mass_limiter = limiter_d_mass(d_mass_init, d_mass_tend_dyn, d_mass_tend_dyn_cont, dt, 2)

  if d_mass_hypervis_tend is not None and "disable_diffusion" not in diffusion_config.keys():
    # Hyperviscosity changes the layer mass, so the limiter's layer mass must
    # change with it for a uniform mixing ratio to stay within its bounds. The limiter's layer mass takes the q = 1 tendency of the same operator,
    # unprojected: it equals the dynamics' projected d_mass hyperviscosity after
    # projection, and matches the tracer update element by element.
    hypervis_tend, d_mass_hypervis = calc_hypervis_tend_tracer(tracer_mass_out,
                                                               intermediate_d_mass,
                                                               hypervis_d_mass_scale,
                                                               grid,
                                                               dims,
                                                               3.0 * dt / 2.0,
                                                               physics_config,
                                                               diffusion_config)
    d_mass_limiter += d_mass_hypervis
    if d_mass_sponge_avg is not None and "sponge_layer" in diffusion_config.keys():
      sponge_tend, d_mass_sponge = calc_sponge_tend_tracer(tracer_mass_out, intermediate_d_mass, d_mass_sponge_avg,
                                                           grid, 3.0 * dt / 2.0, physics_config, diffusion_config)
      hypervis_tend = hypervis_tend + sponge_tend
      d_mass_limiter += d_mass_sponge
  else:
    hypervis_tend = jnp.zeros_like(tracer_mass_in)
  tracer_mass_out = tracer_euler_step(tracer_mass_out,
                                      dt / 2.0,
                                      u_d_mass_avg,
                                      intermediate_d_mass,
                                      d_mass_limiter,
                                      hypervis_tend,
                                      physics_config,
                                      grid,
                                      dims,
                                      **limiter)
  tracer_mass_out = (tracer_mass_in + (num_rk_stages - 1.0) * tracer_mass_out) / num_rk_stages
  return tracer_mass_out
