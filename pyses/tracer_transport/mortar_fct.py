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

_be = _get_backend()
jnp = _be.np
jit = _be.jit


def _scatter_min(arr, idx, vals):
  return -_be.index_max(-arr, idx, -vals)


def _safe_div(num, den):
  ok = den != 0.0
  return jnp.where(ok, num / jnp.where(ok, den, 1.0), 0.0)


def _assemble_level(q_star, d_mass_star, lo_e, hi_e, d_mass_new, grid, num_iter, diagnostics=False):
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
  for _ in range(num_iter):
    x = x + _safe_div(rhs_nodal - restrict_nodal_gamma(omega * prolong_nodal_gamma(x)), lumped_nodal)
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
                        diagnostics=False):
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

  Returns
  -------
  tracer_mass : Array[tuple[elem_idx, gll_idx, gll_idx, lev_idx], Float]
      ``q_new * d_mass_new``, with ``q_new`` continuous in the constrained
      space and within the bounds at every node.
  alpha_mean : Array[tuple[], Float]
      Only when ``diagnostics`` is true.
  """
  level = partial(_assemble_level, grid=grid, num_iter=num_iter, diagnostics=diagnostics)
  out = _be.vmap(level, in_axes=(-1, -1, -1, -1, -1), out_axes=-1)(q_star, d_mass_star, lo_e, hi_e, d_mass_new)
  if not diagnostics:
    return out
  mass, alpha_flux, abs_flux, violation = out
  if diagnostics == "sums":
    return mass, jnp.sum(alpha_flux), jnp.sum(abs_flux), jnp.max(violation)
  total = jnp.sum(abs_flux)
  return mass, jnp.where(total > 0.0, jnp.sum(alpha_flux) / jnp.where(total > 0.0, total, 1.0), 1.0)


# eager on torch: Inductor's CPU backend miscompiles these scatters (see _config.py)
assemble_tracer_fct = _be.jit_eager_on_torch(assemble_tracer_fct, static_argnames=["dims", "num_iter", "diagnostics"])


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

