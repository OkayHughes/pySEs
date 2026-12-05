"""
Gate 4 model runs of the mortar AMR plan: shallow water on refined cubed spheres.

Each run integrates one test case on one grid and saves the nodal state at
whole days, with mass and energy, to an ``.npz`` file. ``analyse`` compares
runs and plots the fields. Run on a compute node, e.g.::

    PYSES_BACKEND=jax python -m tests.slow_tests.mortar_shallow_water run tc2 refined 10 5 out/
    python -m tests.slow_tests.mortar_shallow_water analyse out/

Cases
-----
tc2
    Williamson TC2 with ``alpha = pi / 4``, hyperviscosity off. The refined
    patch is every root within 35 degrees of ``(lon, lat) = (0, 0)``, which
    the flow crosses obliquely.
tc5
    Williamson TC5, tensor hyperviscosity. The patch is every root within 40
    degrees of the mountain.
galewsky
    Galewsky barotropic instability, tensor hyperviscosity. The patch is
    every root whose centre lies between 25 and 70 degrees north.

Grids are ``coarse`` (``ne``), ``fine`` (``2 ne``) and ``refined`` (``ne``
plus one level on the patch).
"""
import os
import sys
import time

import numpy as np

CASES = ("tc2", "tc5", "galewsky")
GRIDS = ("coarse", "fine", "refined")


def _great_circle(lat0, lon0, lat1, lon1):
  return np.arccos(np.clip(np.sin(lat0) * np.sin(lat1) +
                           np.cos(lat0) * np.cos(lat1) * np.cos(lon1 - lon0), -1.0, 1.0))


def refined_roots(case, ne, npt=4):
  """
  Root elements refined for a case.

  Returns
  -------
  levels : dict[int, int]
      Root id -> 1 for every root in the case's patch.
  """
  from pyses.mesh_generation.refinement import _sphere_root_corners
  corners = _sphere_root_corners(ne, npt)
  centre = corners.mean(axis=1)
  centre /= np.linalg.norm(centre, axis=1, keepdims=True)
  lat = np.arcsin(centre[:, 2])
  lon = np.arctan2(centre[:, 1], centre[:, 0])
  if case == "tc2":
    keep = _great_circle(lat, lon, 0.0, 0.0) < np.deg2rad(35.0)
  elif case == "tc5":
    keep = _great_circle(lat, lon, np.pi / 6, 3 * np.pi / 2) < np.deg2rad(40.0)
  else:
    keep = (lat > np.deg2rad(25.0)) & (lat < np.deg2rad(70.0))
  return {int(r): 1 for r in np.flatnonzero(keep)}


def build(case, grid_kind, ne, npt=4):
  """
  Grid, configs and initial state for one run.

  Returns
  -------
  h_grid, dims, v_grid, physics_config, diffusion_config, timestep_config, state, model
  """
  from pyses._config import get_backend
  from pyses.mesh_generation.element_local_metric import init_quasi_uniform_grid_elem_local
  from pyses.mesh_generation.refinement import init_refined_cubed_sphere
  from pyses.dynamical_cores.mass_coordinate import init_vertical_grid
  from pyses.dynamical_cores.model_info import models
  from pyses.dynamical_cores.model_config import init_default_config, hypervis_opts
  from pyses.dynamical_cores.physics_config import init_physics_config
  from pyses.analytic_initialization import williamson_init as wi
  from pyses.analytic_initialization.galewsky_init import init_galewsky_config, init_galewsky_state
  jnp = get_backend().np
  if grid_kind == "coarse":
    h_grid, dims = init_quasi_uniform_grid_elem_local(ne, npt, calc_smooth_tensor=True)
  elif grid_kind == "fine":
    h_grid, dims = init_quasi_uniform_grid_elem_local(2 * ne, npt, calc_smooth_tensor=True)
  else:
    h_grid, dims = init_refined_cubed_sphere(ne, npt, refined_roots(case, ne, npt), calc_smooth_tensor=True)
  model = models.shallow_water
  b_coeffs = jnp.linspace(0.0, 1.0, 2)
  v_grid = init_vertical_grid(jnp.zeros_like(b_coeffs), b_coeffs, 0.0, model)
  physics_config = init_physics_config(model)
  physics_config["alpha"] = np.pi / 4 if case == "tc2" else 0.0
  hypervis = hypervis_opts.none if case == "tc2" else hypervis_opts.variable_resolution
  # the coupling interval follows the coarse ne; the dynamics substeps follow the grid's CFL
  physics_config, diffusion_config, timestep_config = init_default_config(ne, h_grid, v_grid, dims, model,
                                                                          hypervis_type=hypervis,
                                                                          physics_config=physics_config)
  if case == "tc2":
    state = wi.init_williamson_steady_state_state(h_grid, v_grid, physics_config,
                                                  wi.init_williamson_steady_state_config(physics_config), dims, model)
  elif case == "tc5":
    state = wi.init_williamson_tc5_state(h_grid, v_grid, physics_config,
                                         wi.init_williamson_tc5_config(physics_config), dims, model)
  else:
    state = init_galewsky_state(h_grid, v_grid, physics_config, init_galewsky_config(physics_config), dims, model)
  return h_grid, dims, v_grid, physics_config, diffusion_config, timestep_config, state, model


def run(case, grid_kind, ne, days, outdir):
  """Integrate one case and save daily snapshots to ``outdir/{case}_{grid}_ne{ne}.npz``."""
  from pyses._config import get_backend
  from pyses.dynamical_cores.run_dycore import init_simulator
  from pyses.operations_2d.operators import horizontal_vorticity
  be = get_backend()

  def host(x):
    return np.asarray(be.unwrap(x)) if hasattr(be, "unwrap") else np.asarray(x)

  h_grid, dims, v_grid, physics_config, diffusion_config, timestep_config, state, model = build(case, grid_kind, ne)
  simulator = init_simulator(h_grid, v_grid, physics_config, diffusion_config, timestep_config, dims, model)
  W = host(h_grid["mass_matrix"])
  phi_surf = host(state["static_forcing"]["phi_surf"])
  coords = host(h_grid["physical_coords"])
  radius = physics_config["radius_earth"]

  def diagnostics(st):
    d_mass = host(st["dynamics"]["d_mass"])[..., 0]
    wind = host(st["dynamics"]["horizontal_wind"])[..., 0, :]
    energy = np.sum(W * (0.5 * d_mass * np.sum(wind * wind, -1) + 0.5 * d_mass**2 + d_mass * phi_surf))
    vort = host(horizontal_vorticity(st["dynamics"]["horizontal_wind"][..., 0, :], h_grid, a=radius))
    return d_mass, wind, vort, np.sum(W * d_mass), energy

  out = {"t": [], "d_mass": [], "wind": [], "vort": [], "mass": [], "energy": [], "finite": []}

  def record(t, st):
    d_mass, wind, vort, mass, energy = diagnostics(st)
    for key, val in zip(("t", "d_mass", "wind", "vort", "mass", "energy"), (t, d_mass, wind, vort, mass, energy)):
      out[key].append(val)
    out["finite"].append(bool(np.all(np.isfinite(d_mass)) and np.all(np.isfinite(wind))))
    print(f"{case} {grid_kind} ne{ne} day {t / 86400:5.2f}  mass {mass:.15e}  energy {energy:.15e}  "
          f"finite {out['finite'][-1]}", flush=True)

  print(f"{case} {grid_kind} ne{ne}: {dims['num_elem']} elements, dt_dyn {timestep_config['dynamics']['dt']}, "
        f"mortar {'mortar' in h_grid}", flush=True)
  record(0.0, state)
  start = time.time()
  next_day = 1
  for t, state in simulator(state):
    if t >= next_day * 86400.0 - 1e-6:
      record(t, state)
      if not out["finite"][-1]:
        break
      next_day += 1
    if t >= days * 86400.0 - 1e-6:
      break
  wall = time.time() - start
  os.makedirs(outdir, exist_ok=True)
  levels = refined_roots(case, ne) if grid_kind == "refined" else {}
  np.savez(os.path.join(outdir, f"{case}_{grid_kind}_ne{ne}.npz"),
           coords=coords, W=W, phi_surf=phi_surf, refined_roots=np.array(sorted(levels)), wall=wall,
           dt_dyn=timestep_config["dynamics"]["dt"], **{k: np.array(v) for k, v in out.items()})
  print(f"wall {wall:.0f} s", flush=True)


def _latlon_grid(deg=1.0):
  lat = np.deg2rad(np.arange(-90 + deg / 2, 90, deg))
  lon = np.deg2rad(np.arange(0, 360, deg))
  return np.meshgrid(lon, lat)


def _to_latlon(run_data, field, deg=1.0):
  """Nearest-node sample of a nodal field on a regular lat-lon grid (for differences and plots)."""
  from scipy.spatial import cKDTree
  coords = run_data["coords"].reshape(-1, 2)
  lat, lon = coords[:, 0], coords[:, 1]
  xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
  glon, glat = _latlon_grid(deg)
  q = np.stack([np.cos(glat) * np.cos(glon), np.cos(glat) * np.sin(glon), np.sin(glat)], -1).reshape(-1, 3)
  _, idx = cKDTree(xyz).query(q)
  return field.reshape(-1)[idx].reshape(glat.shape), glat


def analyse(outdir, gravity=9.81):
  """Print the Gate 4 comparisons and write plots to ``outdir``."""
  import glob
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  runs = {os.path.basename(p)[:-4]: dict(np.load(p)) for p in sorted(glob.glob(os.path.join(outdir, "*.npz")))}
  for name, r in runs.items():
    m, e = r["mass"], r["energy"]
    print(f"{name}: days {r['t'][-1] / 86400:.2f}, finite {bool(r['finite'].all())}, dt_dyn {float(r['dt_dyn']):.1f}, "
          f"mass drift {abs(m[-1] - m[0]) / m[0]:.2e}, energy drift {abs(e[-1] - e[0]) / e[0]:.2e}, "
          f"wall {float(r['wall']):.0f} s")
  # TC2: Williamson normalized errors of h against the initial (steady) state
  for name, r in runs.items():
    if not name.startswith("tc2"):
      continue
    W = r["W"]
    h0, h1 = r["d_mass"][0] / gravity, r["d_mass"][-1] / gravity
    err = h1 - h0
    l1 = np.sum(W * np.abs(err)) / np.sum(W * np.abs(h0))
    l2 = np.sqrt(np.sum(W * err**2) / np.sum(W * h0**2))
    linf = np.abs(err).max() / np.abs(h0).max()
    print(f"{name}: TC2 h errors at day {r['t'][-1] / 86400:.1f}: l1 {l1:.3e}  l2 {l2:.3e}  linf {linf:.3e}")
    _plot(r, err, f"{name}: h error (m), day {r['t'][-1] / 86400:.0f}", os.path.join(outdir, f"{name}_herr.png"), plt)
  # TC5 and Galewsky: differences from the fine run on a 1-degree grid
  for case, field, label in (("tc5", "d_mass", "h (m)"), ("galewsky", "vort", "vorticity (1/s)")):
    fine = [k for k in runs if k.startswith(f"{case}_fine")]
    if not fine:
      continue
    ref = runs[fine[0]]
    scale = 1.0 / gravity if field == "d_mass" else 1.0
    ref_ll, glat = _to_latlon(ref, ref[field][-1] * scale)
    wlat = np.cos(glat)
    for name, r in runs.items():
      if not name.startswith(case):
        continue
      vals = r[field][-1] * scale
      if name not in fine:
        ll, _ = _to_latlon(r, vals)
        diff = ll - ref_ll
        l2 = np.sqrt(np.sum(wlat * diff**2) / np.sum(wlat * ref_ll**2))
        print(f"{name}: day {r['t'][-1] / 86400:.1f} {field} vs fine: rel l2 {l2:.3e}, max {np.abs(diff).max():.3e}")
        _plot(r, vals - _sample_at(ref, ref[field][-1] * scale, r["coords"]),
              f"{name} minus fine: {label}, day {r['t'][-1] / 86400:.0f}", os.path.join(outdir, f"{name}_diff.png"), plt)
      _plot(r, vals, f"{name}: {label}, day {r['t'][-1] / 86400:.0f}", os.path.join(outdir, f"{name}_{field}.png"), plt)


def _sample_at(run_data, field, coords):
  """Nearest-node sample of a nodal field at other nodes."""
  from scipy.spatial import cKDTree

  def xyz(c):
    lat, lon = c[..., 0].reshape(-1), c[..., 1].reshape(-1)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
  _, idx = cKDTree(xyz(run_data["coords"])).query(xyz(coords))
  return field.reshape(-1)[idx].reshape(coords.shape[:-1])


def _plot(run_data, field, title, path, plt, deg=0.5):
  """Lat-lon image of a nodal field (nearest node), with the refined elements outlined."""
  img, _ = _to_latlon(run_data, field, deg)
  fig, ax = plt.subplots(figsize=(11, 5))
  vmax = np.abs(field).max()
  vmin = -vmax if field.min() < 0 else field.min()
  im = ax.imshow(img, origin="lower", extent=(0, 360, -90, 90), cmap="RdBu_r", vmin=vmin, vmax=vmax,
                 interpolation="nearest", aspect="auto")
  fig.colorbar(im, ax=ax, shrink=0.8)
  # outline the children: elements whose area is under 0.6 of the largest
  coords = run_data["coords"]
  area = run_data["W"].sum(axis=(1, 2))
  lat, lon = np.rad2deg(coords[..., 0]), np.rad2deg(np.mod(coords[..., 1], 2 * np.pi))
  n = coords.shape[1] - 1
  for e in np.flatnonzero(area < 0.6 * area.max()):
    ring = [(0, 0), (n, 0), (n, n), (0, n), (0, 0)]
    x = np.array([lon[e, i, j] for i, j in ring])
    y = np.array([lat[e, i, j] for i, j in ring])
    if x.max() - x.min() > 180:
      x = np.where(x > 180, x - 360, x)
      ax.plot(x + 360, y, color="k", lw=0.3)
    ax.plot(x, y, color="k", lw=0.3)
  ax.set_xlim(0, 360)
  ax.set_ylim(-90, 90)
  ax.set_title(title)
  fig.savefig(path, dpi=130, bbox_inches="tight")
  plt.close(fig)


if __name__ == "__main__":
  if sys.argv[1] == "run":
    case, grid_kind, ne, days, outdir = sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
    assert case in CASES and grid_kind in GRIDS
    run(case, grid_kind, ne, days, outdir)
  elif sys.argv[1] == "analyse":
    analyse(sys.argv[2])
