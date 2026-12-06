"""
Gate 5: the planar transport test of ``docs/mortar_amr_handoff.md`` section 2.8, in pySEs.

A tracer and a consistent mass field are advected by the constant wind
``(1, 0.5)`` across a doubly periodic, warped 6 x 6 plane, through a
2 x 2-element refined block, for ``T = 4`` with SSP-RK3 (``dt = 0.01``,
400 steps). Each Euler stage is: the flux-corrected divergence; the model's
clip-and-sum limiter, with bounds gathered over ``minmax_triple``; and then one of

* ``projector``: ``Q = P_h(q* dp*)`` (what ``project_tracer_3d`` does);
* ``fct``: ``Q = assemble_tracer_fct(q*, dp*, ...) `` (the Phase 5 path).

The reference's numbers come from ``mortar_reference.py --transport``.

Run::

    python -m tests.slow_tests.mortar_tracer_transport
"""
import time
import numpy as np

NB = 6
BLOCK = {m * NB + l: 1 for m in (2, 3) for l in (2, 3)}      # logical [2, 4)^2
SHAPES = {"cosine bell, radius 2.0": ("bell", 2.0),
          "cosine bell, radius 1.2": ("bell", 1.2),
          "cylinder, radius 0.9": ("cyl", 0.9)}


def shape(kind, radius, px, py, t):
  dx = (px - 0.6 - t + NB / 2) % NB - NB / 2
  dy = (py - 2.4 - 0.5 * t + NB / 2) % NB - NB / 2
  r = np.hypot(dx, dy)
  if kind == "bell":
    return np.where(r < radius, 0.5 * (1 + np.cos(np.pi * r / radius)), 0.0)
  return (r < radius).astype(float)


def transport(kind, radius, scheme, refine, T=4.0, dt=0.01):
  """
  Returns
  -------
  dict with ``min``, ``over`` (max q - 1), ``mass`` drift, relative ``l2`` error,
  ``relax`` (limiter bound relaxations) and mean ``alpha`` (fct only).
  """
  from pyses._config import get_backend
  from pyses.mesh_generation.refinement import init_refined_periodic_plane, sinusoidal_warp
  from pyses.operations_2d.operators import horizontal_divergence
  from pyses.operations_2d.local_assembly import project_scalar
  from pyses.operations_2d.limiters import clip_and_sum_limiter
  from pyses.tracer_transport.eulerian_spectral import calc_minmax
  from pyses.tracer_transport.mortar_fct import assemble_tracer_fct
  be = get_backend()
  jnp = be.np

  def host(x):
    return np.asarray(be.unwrap(x)) if hasattr(be, "unwrap") else np.asarray(x)

  grid, dims = init_refined_periodic_plane(NB, NB, 4, BLOCK if refine else {}, float(NB), float(NB),
                                           origin=(0.0, 0.0), warp=sinusoidal_warp(NB, NB, 0.08))
  mortar = "mortar" in grid
  X = host(grid["physical_coords"])
  px, py = X[..., 0], X[..., 1]
  W = host(grid["mass_matrix"])
  wind = jnp.asarray(np.broadcast_to(np.array([1.0, 0.5]), dims["shape"] + (2,)))
  st = {"min": np.inf, "max": -np.inf, "relax": 0, "alpha_flux": 0.0, "abs_flux": 0.0}

  def proj(f):
    return project_scalar(f, grid, dims)

  def euler(dp, qdp):
    q = qdp / dp
    lo, hi = calc_minmax(q[None, ..., None], grid, dims)
    lo, hi = lo[0], hi[0]
    dps = dp - dt * horizontal_divergence(dp[..., None] * wind, grid)
    qdps = qdp - dt * horizontal_divergence(qdp[..., None] * wind, grid)
    limited = clip_and_sum_limiter(qdps[..., None], grid["mass_matrix"], lo, hi, dps[..., None])[..., 0]
    q_star = limited / dps
    lo_r = jnp.minimum(lo[:, 0], jnp.min(q_star, axis=(1, 2)))
    hi_r = jnp.maximum(hi[:, 0], jnp.max(q_star, axis=(1, 2)))
    st["relax"] += int(np.sum(host(lo_r) < host(lo[:, 0]) - 1e-13) + np.sum(host(hi_r) > host(hi[:, 0]) + 1e-13))
    dpn = proj(dps)
    if scheme == "projector" or not mortar:
      return dpn, proj(limited)
    mass, af, f, viol = assemble_tracer_fct(q_star[..., None], dps[..., None], lo_r[:, None], hi_r[:, None],
                                      dpn[..., None], grid, dims, diagnostics="sums")
    st["alpha_flux"] += float(host(af))
    st["abs_flux"] += float(host(f))
    return dpn, mass[..., 0]

  dp = jnp.ones(dims["shape"])
  q0 = shape(kind, radius, px, py, 0.0)
  if mortar and scheme == "fct":
    # initial data in the constrained space (handoff section 2.8); bounds: [0, 1]
    zeros = jnp.zeros((dims["num_elem"], 1))
    qdp = assemble_tracer_fct(jnp.asarray(q0)[..., None], dp[..., None], zeros, zeros + 1.0,
                              dp[..., None], grid, dims)[..., 0]
  else:
    qdp = jnp.asarray(q0)
  m0 = np.sum(W * host(qdp))
  for _ in range(int(round(T / dt))):
    d1, q1 = euler(dp, qdp)
    d2, q2 = euler(d1, q1)
    d2, q2 = 0.75 * dp + 0.25 * d2, 0.75 * qdp + 0.25 * q2
    d3, q3 = euler(d2, q2)
    dp, qdp = dp / 3 + 2 * d3 / 3, qdp / 3 + 2 * q3 / 3
    q = host(qdp / dp)
    st["min"], st["max"] = min(st["min"], q.min()), max(st["max"], q.max())
  err = host(qdp / dp) - shape(kind, radius, px, py, T)
  exact = shape(kind, radius, px, py, T)
  return dict(min=st["min"], over=max(st["max"] - 1.0, 0.0), mass=abs(np.sum(W * host(qdp)) - m0) / m0,
              l2=float(np.sqrt(np.sum(W * err**2) / np.sum(W * exact**2))), relax=st["relax"],
              alpha=st["alpha_flux"] / st["abs_flux"] if st["abs_flux"] > 0 else 1.0)


RUNS = (("no refinement", "projector", False),
        ("refined, P_h", "projector", True),
        ("refined, flux-corrected", "fct", True))


def run_all():
  results = {}
  for name, (kind, radius) in SHAPES.items():
    print(name, flush=True)
    for label, scheme, refine in RUNS:
      t0 = time.time()
      r = transport(kind, radius, scheme, refine)
      results[(name, label)] = r
      print(f"  {label:24s} min q {r['min']:+.1e}  max over 1 {r['over']:.1e}  mass drift {r['mass']:.0e}"
            f"  L2 {r['l2']:.3f}  mean alpha {r['alpha']:.2f}  relaxations {r['relax']}"
            f"  ({time.time() - t0:.0f} s)", flush=True)
  return results


def test_planar_transport():
  results = run_all()
  for name in SHAPES:
    unrefined = results[(name, "no refinement")]
    projector = results[(name, "refined, P_h")]
    fct = results[(name, "refined, flux-corrected")]
    assert fct["min"] >= -1e-12
    assert fct["mass"] <= 1e-14
    assert projector["l2"] <= fct["l2"] <= unrefined["l2"], (name, projector["l2"], fct["l2"], unrefined["l2"])


if __name__ == "__main__":
  run_all()
