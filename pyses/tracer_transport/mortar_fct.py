"""
Bound-preserving tracer assembly on non-conforming (mortar) grids.

Replaces the projector ``P_h`` for tracers, only on grids with ``"mortar" in grid``.
It is finite-element flux-corrected transport applied to the assembly step;
see ``docs/mortar_amr_handoff.md`` section 2.8.

On every master edge the ``npt - 2`` interior nodal unknowns are replaced by
Bernstein coefficients. The edge endpoints stay nodal. Every local value is then a convex
combination of unknowns (``S+ >= 0``, rows sum to one). The pieces are:

* low order: ``b_L = S+^T (w q*) / S+^T w``, which is bound preserving;
* high order: the ``w``-weighted projection, ``K`` defect-correction steps in
  the nodal basis, converted edge by edge to Bernstein coefficients;
* a Zalesak limiter on the antisymmetric pair fluxes between the two.

All interface work is done on Gamma vectors (one entry per interface DOF);
everything off the interface is the ordinary lumped DSS.
"""
from functools import partial
import numpy as np
from .._config import get_backend as _get_backend
from ..operations_2d.limiters import _softplus
from ..smoothing import soft_reduce_min

_be = _get_backend()
jnp = _be.np
jit = _be.jit


def _scatter_min(arr, idx, vals):
  return -_be.index_max(-arr, idx, -vals)


def _safe_div(num, den):
  ok = den != 0.0
  return jnp.where(ok, num / jnp.where(ok, den, 1.0), 0.0)


def _straight_through_exact(exact, surrogate):
  """
  Value of ``exact``, bitwise; derivative of ``surrogate``.

  ``stop_gradient(exact) + (surrogate - stop_gradient(surrogate))``: the second term is exactly zero
  in value, unlike ``smoothing.straight_through``, whose value is ``exact`` up to one rounding.
  """
  return _be.stop_gradient(exact) + (surrogate - _be.stop_gradient(surrogate))


def _soft_scatter_max(exact, contributions, tau):
  """
  Surrogate for a scatter-max whose exact result is ``exact``: a softmax-weighted mean of the
  contributions each target receives, ``exact + sum(w (x - exact)) / sum(w)`` with
  ``w = exp((x - exact) / tau)`` held constant, so the derivative is a convex combination
  (``soft_reduce_max`` for a scatter). One contribution attains the maximum, so ``sum(w) >= 1``.

  Parameters
  ----------
  exact : Array[tuple[n_gamma], Float]
      The exact scatter-max (a constant here).
  contributions : list of (tuple, Array, Array or None)
      ``(target index, values, mask)``; masked-out values do not contribute.
  tau : float
      Tie width, in the units of the values.

  Returns
  -------
  surrogate : Array[tuple[n_gamma], Float]
  """
  ref = _be.stop_gradient(exact)
  num = jnp.zeros_like(exact)
  den = jnp.zeros_like(exact)
  for idx, vals, mask in contributions:
    delta = vals - _be.index_get(ref, idx)
    weight = jnp.exp(delta / tau)
    if mask is not None:
      delta = jnp.where(mask, delta, 0.0)
      weight = jnp.where(mask, weight, 0.0)
    weight = _be.stop_gradient(weight)
    num = _be.index_add(num, idx, weight * delta)
    den = _be.index_add(den, idx, weight)
  return ref + num / den


def _soft_clip_unit(x, tau):
  """clip(x, 0, 1) as ``sp(x) - sp(x - 1)``: monotone, slope ``sigma(x/tau) - sigma((x-1)/tau)`` in [0, 1)."""
  return _softplus(x, tau) - _softplus(x - 1.0, tau)


def _assemble_level(q_star, d_mass_star, lo_e, hi_e, d_mass_new, grid, num_iter, diagnostics=False,
                    smooth_tau=None):
  """
  One level of :func:`assemble_tracer_fct`.

  Parameters
  ----------
  q_star : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Element-local limited mixing ratio.
  d_mass_star : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Element-local layer mass the limiter used.
  lo_e, hi_e : Array[tuple[elem_idx], Float]
      Bounds that ``q_star`` satisfies in each element.
  d_mass_new : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      ``P_h(d_mass_star)``.
  grid : SpectralElementGrid
      Non-conforming grid.
  num_iter : int
      Defect-correction steps for the high-order target.
  diagnostics : bool
      Also return the flux-weighted sum of ``alpha`` and the sum of ``|F|``.
  smooth_tau : float or None
      Straight-through width for the limiter's switches (see :func:`assemble_tracer_fct`).

  Returns
  -------
  tracer_mass : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      ``q_new * d_mass_new``.
  """
  mortar = grid["mortar"]
  (_, rows, cols) = grid["assembly_triple"]
  dep = tuple(mortar["ta_node_idx"])
  dep_elem = mortar["ta_node_idx"][0]
  weights = mortar["ta_weights"]
  restrict_weights = mortar["ta_restrict_weights"]
  dep_mask = mortar["ta_dependent_mask"]
  edge_gamma = mortar["ta_edge_gamma"]
  edge_nodes = tuple(mortar["fc_master_idx"])
  slave_idx = tuple(mortar["slave_idx"])
  master_idx = tuple(mortar["master_idx"])
  interp = mortar["interp_weights"]
  gamma_idx = tuple(mortar["gamma_idx"])
  copy_idx = tuple(mortar["gamma_copy_idx"])
  copy_dof = mortar["gamma_copy_dof"]

  omega = grid["mass_matrix"] * d_mass_star
  # derived from a mapped input so that scatters into it batch under vmap (torch)
  zeros_gamma = jnp.zeros_like(_be.index_get(q_star, gamma_idx))

  def restrict_plus(v):
    # S+^T v, then the ordinary sum over coincident unconstrained copies
    r = v * (1.0 - dep_mask)
    r = _be.index_add(r, edge_nodes, jnp.einsum("kdj,kd->kj", restrict_weights, _be.index_get(v, dep)))
    return _be.index_add(r, (rows[0], rows[1], rows[2]), _be.index_get(r, (cols[0], cols[1], cols[2])))

  def restrict_nodal_gamma(v):
    # (S^T v) restricted to the interface DOFs, nodal basis
    r = _be.index_add(v, master_idx, interp * _be.index_get(v, slave_idx)[:, None])
    r = r * (1.0 - mortar["slave_mask"])
    return _be.index_add(zeros_gamma, (copy_dof,), _be.index_get(r, copy_idx))

  def prolong_nodal_gamma(x):
    # S restricted to the interface columns: local values from interface DOFs only
    y = _be.index_add(jnp.zeros_like(q_star), copy_idx, _be.index_get(x, (copy_dof,)))
    return _be.index_add(y, slave_idx, jnp.sum(interp * _be.index_get(y, master_idx), axis=-1))

  # ---- low order: lumped, a convex average of q_star
  lumped = restrict_plus(omega)
  b_low = _safe_div(restrict_plus(omega * q_star), lumped)
  lumped_gamma = _be.index_get(lumped, gamma_idx)
  b_low_gamma = _be.index_get(b_low, gamma_idx)

  # ---- high order: w-weighted projection by defect correction in the nodal basis
  lumped_nodal = restrict_nodal_gamma(omega)
  rhs_nodal = restrict_nodal_gamma(omega * q_star)
  x = _safe_div(rhs_nodal, lumped_nodal)
  def iteration(x, _):
    return x + _safe_div(rhs_nodal - restrict_nodal_gamma(omega * prolong_nodal_gamma(x)), lumped_nodal), None

  # scanned, not unrolled: the unrolled loop is inlined in every tracer stage and its derivatives
  x, _ = _be.scan(iteration, x, jnp.arange(num_iter))
  x_edge = _be.index_get(x, (edge_gamma,))
  bern_edge = jnp.einsum("jl,kl->kj", mortar["ta_bern_from_nodal"], x_edge)
  # interior slots belong to one edge each; endpoints are unchanged by R^-1
  b_high = _be.index_add(x, (edge_gamma[:, 1:-1],), (bern_edge - x_edge)[:, 1:-1])

  # ---- pair fluxes, one npt x npt block per master edge
  omega_dep = _be.index_get(omega, dep)
  mass_edge = jnp.einsum("kd,kdj,kdl->kjl", omega_dep, weights, weights)
  b_high_edge = _be.index_get(b_high, (edge_gamma,))
  flux = mass_edge * (b_high_edge[:, :, None] - b_high_edge[:, None, :])

  # ---- bounds: every element with a node in the unknown's stencil
  in_stencil = weights > 0.0
  lo_dep = jnp.broadcast_to(_be.index_get(lo_e, (dep_elem,))[:, :, None], weights.shape)
  hi_dep = jnp.broadcast_to(_be.index_get(hi_e, (dep_elem,))[:, :, None], weights.shape)
  gamma_of = jnp.broadcast_to(edge_gamma[:, None, :], weights.shape)
  b_min = _scatter_min(zeros_gamma + jnp.inf, (copy_dof,),
                       _be.index_get(lo_e, (copy_idx[0],)))
  b_min = _scatter_min(b_min, (gamma_of,), jnp.where(in_stencil, lo_dep, jnp.inf))
  b_max = _be.index_max(zeros_gamma - jnp.inf, (copy_dof,),
                        _be.index_get(hi_e, (copy_idx[0],)))
  b_max = _be.index_max(b_max, (gamma_of,), jnp.where(in_stencil, hi_dep, -jnp.inf))

  # ---- Zalesak
  p_plus = _be.index_add(zeros_gamma, (edge_gamma,), jnp.sum(jnp.maximum(flux, 0.0), axis=-1))
  p_minus = _be.index_add(zeros_gamma, (edge_gamma,), jnp.sum(jnp.minimum(flux, 0.0), axis=-1))
  q_plus = lumped_gamma * (b_max - b_low_gamma)
  q_minus = lumped_gamma * (b_min - b_low_gamma)
  # clamped to [0, 1]: with valid bounds Q+ >= 0 >= Q- and the clamp is inactive; with bounds that
  # exclude b_L it stops a roundoff-sized P from turning into an O(1) correction
  r_plus = jnp.where(p_plus > 0.0, jnp.clip(q_plus / jnp.where(p_plus > 0.0, p_plus, 1.0), 0.0, 1.0), 1.0)
  r_minus = jnp.where(p_minus < 0.0, jnp.clip(q_minus / jnp.where(p_minus < 0.0, p_minus, -1.0), 0.0, 1.0), 1.0)
  rp = _be.index_get(r_plus, (edge_gamma,))
  rm = _be.index_get(r_minus, (edge_gamma,))
  alpha = jnp.where(flux > 0.0,
                    jnp.minimum(rp[:, :, None], rm[:, None, :]),
                    jnp.minimum(rm[:, :, None], rp[:, None, :]))
  correction = _be.index_add(zeros_gamma, (edge_gamma,), jnp.sum(alpha * flux, axis=-1))
  b_gamma = b_low_gamma + _safe_div(correction, lumped_gamma)
  if smooth_tau is not None:
    b_gamma = _straight_through_exact(b_gamma, _zalesak_surrogate(
        flux, lumped_gamma, b_low_gamma, b_min, b_max, zeros_gamma, edge_gamma,
        [((copy_dof,), _be.index_get(lo_e, (copy_idx[0],)), None), ((gamma_of,), lo_dep, in_stencil)],
        [((copy_dof,), _be.index_get(hi_e, (copy_idx[0],)), None), ((gamma_of,), hi_dep, in_stencil)],
        smooth_tau))

  # ---- local values: lumped off the interface, b on interface copies, convex
  # combinations on every dependent node
  copy_mask = _be.index_add(jnp.zeros_like(q_star), copy_idx, jnp.ones_like(copy_dof, dtype=q_star.dtype))
  q_new = b_low * (1.0 - copy_mask) + _be.index_add(jnp.zeros_like(q_star), copy_idx,
                                                    _be.index_get(b_gamma, (copy_dof,)))
  dep_values = jnp.einsum("kdj,kj->kd", restrict_weights, _be.index_get(b_gamma, (edge_gamma,)))
  q_new = q_new * (1.0 - dep_mask) + _be.index_add(jnp.zeros_like(q_star), dep, dep_values)
  if diagnostics:
    abs_flux = jnp.abs(flux)
    violation = _stencil_bound_violation(q_new, lo_e, hi_e, b_min, b_max, copy_mask, grid)
    return q_new * d_mass_new, jnp.sum(alpha * abs_flux), jnp.sum(abs_flux), violation
  return q_new * d_mass_new


def _zalesak_surrogate(flux, lumped_gamma, b_low_gamma, b_min, b_max, zeros_gamma, edge_gamma,
                       lo_contributions, hi_contributions, tau):
  """
  Smooth surrogate of the interface unknowns ``b`` after the Zalesak limiter; only its derivative is used.

  Each exact switch is replaced by a monotone primitive with slope in [0, 1], and every averaging
  weight is held constant, so the tangent is non-expansive wherever the exact one is
  (``docs/limiter_surrogate.md`` section 5):

  * bounds ``b_min``, ``b_max`` (tied by construction across elements): convex softmax tie split;
  * pair fluxes: ``F = F+ - F-`` with ``F+- = sp(+-F)`` replaces the sign switch, exactly
    (``sp(x) - sp(-x) = x``); the antisymmetry ``F_lj = -F_jl`` maps ``F+`` to ``F-``, so the
    correction still sums to zero over each pair and the tangent conserves mass;
  * ``P+- = sum(+-F+-)`` with the softplus parts: floored at ``tau_F ln 2`` per pair, so
    ``Q / P`` stays finite where the exact ``P`` is roundoff;
  * ``R = clip(Q / P, 0, 1)``: ``sp(x) - sp(x - 1)``;
  * ``alpha = min(R+_j, R-_l)`` for ``F > 0`` and ``min(R-_j, R+_l)`` for ``F < 0``: each channel
    takes its own soft minimum (convex weights) and multiplies its own flux part.

  Widths: ``tau`` for mixing ratios and for ``R``; ``tau_F = tau * mean(lumped mass)`` for fluxes,
  held constant.

  Parameters
  ----------
  flux : Array[tuple[n_edge, npt, npt], Float]
      Antisymmetric pair fluxes ``m_jl (b_H,j - b_H,l)``.
  lumped_gamma, b_low_gamma, b_min, b_max : Array[tuple[n_gamma], Float]
      Lumped mass, low-order values, and exact bounds of the interface unknowns.
  zeros_gamma : Array[tuple[n_gamma], Float]
  edge_gamma : Array[tuple[n_edge, npt], Int]
  lo_contributions, hi_contributions : list
      The scatters that built ``b_min``, ``b_max`` (see :func:`_soft_scatter_max`).
  tau : float

  Returns
  -------
  b_surrogate : Array[tuple[n_gamma], Float]
  """
  neg = [(idx, -vals, mask) for idx, vals, mask in lo_contributions]
  b_min_s = -_soft_scatter_max(-b_min, neg, tau)
  b_max_s = _soft_scatter_max(b_max, hi_contributions, tau)
  tau_f = tau * _be.stop_gradient(jnp.mean(lumped_gamma))
  f_plus = _softplus(flux, tau_f)
  f_minus = _softplus(-flux, tau_f)
  p_plus = _be.index_add(zeros_gamma, (edge_gamma,), jnp.sum(f_plus, axis=-1))
  p_minus = -_be.index_add(zeros_gamma, (edge_gamma,), jnp.sum(f_minus, axis=-1))
  q_plus = lumped_gamma * (b_max_s - b_low_gamma)
  q_minus = lumped_gamma * (b_min_s - b_low_gamma)
  # the softplus floor makes P+- nonzero on every unknown with a pair; the guard is static in practice
  r_plus = jnp.where(p_plus > 0.0, _soft_clip_unit(q_plus / jnp.where(p_plus > 0.0, p_plus, 1.0), tau), 1.0)
  r_minus = jnp.where(p_minus < 0.0, _soft_clip_unit(q_minus / jnp.where(p_minus < 0.0, p_minus, -1.0), tau), 1.0)
  rp = _be.index_get(r_plus, (edge_gamma,))
  rm = _be.index_get(r_minus, (edge_gamma,))
  shape = flux.shape

  def soft_min_pair(a, b):
    return soft_reduce_min(jnp.stack([jnp.broadcast_to(a, shape), jnp.broadcast_to(b, shape)], axis=-1), -1, tau)
  alpha_plus = soft_min_pair(rp[:, :, None], rm[:, None, :])
  alpha_minus = soft_min_pair(rm[:, :, None], rp[:, None, :])
  correction = _be.index_add(zeros_gamma, (edge_gamma,), jnp.sum(alpha_plus * f_plus - alpha_minus * f_minus, axis=-1))
  return b_low_gamma + _safe_div(correction, lumped_gamma)


def _stencil_bound_violation(q_new, lo_e, hi_e, b_min, b_max, copy_mask, grid):
  """
  Largest amount by which a node leaves the bounds its value is guaranteed to satisfy.

  A node off the interface takes the lumped average over its coincident copies,
  so its bound is the union of those elements' bounds. An interface copy takes
  its unknown, bounded by ``b_min``/``b_max``. A dependent node is a convex
  combination of its master edge's unknowns, so its bound is the union of theirs.
  """
  mortar = grid["mortar"]
  (_, rows, cols) = grid["assembly_triple"]
  dep = tuple(mortar["ta_node_idx"])
  edge_gamma = mortar["ta_edge_gamma"]
  in_stencil = mortar["ta_weights"] > 0.0
  copy_idx = tuple(mortar["gamma_copy_idx"])
  copy_dof = mortar["gamma_copy_dof"]
  dep_mask = mortar["ta_dependent_mask"]
  rows_t, cols_t = (rows[0], rows[1], rows[2]), (cols[0], cols[1], cols[2])

  def node_bounds(elem_bound, gamma_bound, sign):
    # sign = +1 for upper bounds (max), -1 for lower bounds (min, via max of the negative)
    plain = sign * jnp.broadcast_to(elem_bound[:, None, None], q_new.shape)
    plain = _be.index_max(plain, rows_t, _be.index_get(plain, cols_t))
    on_gamma = _be.index_add(jnp.zeros_like(q_new), copy_idx, _be.index_get(sign * gamma_bound, (copy_dof,)))
    edge_b = jnp.where(in_stencil, sign * _be.index_get(gamma_bound, (edge_gamma,))[:, None, :], -jnp.inf)
    on_dep = _be.index_max(jnp.zeros_like(q_new) - jnp.inf, dep, jnp.max(edge_b, axis=-1))
    out = jnp.where(copy_mask > 0.0, on_gamma, plain)
    return sign * jnp.where(dep_mask > 0.0, on_dep, out)

  lo = node_bounds(lo_e, b_min, -1.0)
  hi = node_bounds(hi_e, b_max, 1.0)
  return jnp.maximum(jnp.maximum(jnp.max(lo - q_new), jnp.max(q_new - hi)), 0.0)


def assemble_tracer_fct(q_star, d_mass_star, lo_e, hi_e, d_mass_new, grid, dims, num_iter=8,
                        diagnostics=False, smooth_tau=None):
  """
  Assemble a limited, element-local mixing ratio into the constrained space.

  The result stays within bounds, conserves mass exactly and keeps ``q = 1``
  exactly. See ``docs/mortar_amr_handoff.md`` section 2.8.

  Parameters
  ----------
  q_star : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Element-local mixing ratio after the element limiter.
  d_mass_star : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      Element-local layer mass the limiter used; ``w = W * d_mass_star``.
  lo_e, hi_e : Array[tuple[elem_idx, lev_idx], Float]
      Per-element bounds that ``q_star`` satisfies. Pass the limiter bounds
      relaxed by the element min and max of ``q_star``.
  d_mass_new : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      ``P_h(d_mass_star)``: the continuous mass the next stage divides by.
      Mass is exact only for this choice.
  grid : SpectralElementGrid
      Non-conforming grid (``"mortar" in grid``).
  dims : frozendict[str, int]
      Grid dimensions.
  num_iter : int, default=8
      Defect-correction steps (``K``) for the high-order target. Every
      iterate conserves mass and keeps ``q = 1``, so ``K`` affects accuracy only.
  diagnostics : bool or "sums", default=False
      Also return the ``|F|``-weighted mean of ``alpha`` over all levels
      (1 when nothing was limited). ``"sums"`` returns the numerator and
      denominator of that mean instead, for accumulation across calls, and
      the largest amount by which any node leaves the bounds its value is
      guaranteed to satisfy (those of the unknowns it combines).

  smooth_tau : float or None, default=None
      Straight-through width (mixing-ratio units, static) for the limiter's switches: the
      value is the exact assembly's, bitwise; the derivative is that of
      :func:`_zalesak_surrogate`. ``None``: the exact derivative.

  Returns
  -------
  tracer_mass : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      ``q_new * d_mass_new``, with ``q_new`` continuous in the constrained
      space and within the bounds at every node.
  alpha_mean : Array[tuple[], Float]
      Only when ``diagnostics`` is true.
  """
  level = partial(_assemble_level, grid=grid, num_iter=num_iter, diagnostics=diagnostics,
                  smooth_tau=smooth_tau)
  out = _be.vmap(level, in_axes=(-1, -1, -1, -1, -1), out_axes=-1)(q_star, d_mass_star, lo_e, hi_e, d_mass_new)
  if not diagnostics:
    return out
  mass, alpha_flux, abs_flux, violation = out
  if diagnostics == "sums":
    return mass, jnp.sum(alpha_flux), jnp.sum(abs_flux), jnp.max(violation)
  total = jnp.sum(abs_flux)
  return mass, jnp.where(total > 0.0, jnp.sum(alpha_flux) / jnp.where(total > 0.0, total, 1.0), 1.0)


# eager on torch: Inductor's CPU backend miscompiles these scatters (see _config.py)
assemble_tracer_fct = _be.jit_eager_on_torch(assemble_tracer_fct,
                                             static_argnames=["dims", "num_iter", "diagnostics", "smooth_tau"])


# ---- runtime diagnostics (off unless a driver installs a sink before compiling)

_SINK = {"fn": None}


def set_diagnostic_sink(fn):
  """
  Install (or with ``None`` remove) a host function that receives tracer
  assembly diagnostics from every tracer stage on a mortar grid.

  ``fn(relaxations, alpha_flux, abs_flux, violation)`` gets NumPy values per
  tracer: the number of element bounds the limiter relaxed, the
  ``|F|``-weighted sum of ``alpha`` and the sum of ``|F|``, and the largest
  amount by which any node left the bounds of its element neighbourhood.
  The choice is read while tracing: install the sink before the first step
  is compiled.
  """
  _SINK["fn"] = fn


def diagnostics_enabled():
  return _SINK["fn"] is not None


def emit_diagnostics(*arrays):
  """Send arrays to the installed sink, from inside or outside a jit."""
  fn = _SINK["fn"]

  def host_call(*vals):
    fn(*(np.asarray(v) for v in vals))
  if _be.wrapper_type == "jax":
    import jax
    jax.debug.callback(host_call, *arrays)
  else:
    host_call(*(_be.unwrap(a) if hasattr(_be, "unwrap") else a for a in arrays))

