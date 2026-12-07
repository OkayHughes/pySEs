"""
Gate 5 model runs: moist baroclinic wave on uniform coarse, uniform fine and refined cubed spheres.

    python -m tests.slow_tests.mortar_baroclinic_wave run MODEL GRID NE DAYS OUTDIR
    python -m tests.slow_tests.mortar_baroclinic_wave analyse OUTDIR

``GRID`` is ``coarse`` (``ne``), ``fine`` (``2 ne``) or ``refined`` (``ne`` with
every root centred between 25N and 70N refined once). The coupling interval
follows ``NE`` for all three; the dynamics substeps follow each grid's CFL.

Each run carries two extra passive tracers, ``constant`` (1) and ``coscos``.
It records, after every coupling step, dry mass and tracer masses (against the
remapped layer mass) and ``max |constant - 1|``. On refined grids it also records
the tracer assembly diagnostics: bound relaxations, the ``|F|``-weighted mean
``alpha`` and the worst per-node bound violation. Daily snapshots hold surface
pressure and relative vorticity on the model level nearest 850 hPa.
"""
import sys
import os
import time
import numpy as np


def refined_roots(ne, npt=4):
  from pyses.mesh_generation.element_local_metric import init_quasi_uniform_grid_elem_local
  grid, _ = init_quasi_uniform_grid_elem_local(ne, npt)
  lat = np.asarray(grid["physical_coords"])[..., 0].mean(axis=(1, 2))
  return {int(r): 1 for r in np.flatnonzero((lat > np.deg2rad(25.0)) & (lat < np.deg2rad(70.0)))}


def run(model_name, grid_kind, ne, days, outdir, npt=4):
  from pyses._config import get_backend
  from pyses.mesh_generation.element_local_metric import init_quasi_uniform_grid_elem_local
  from pyses.mesh_generation.refinement import init_refined_cubed_sphere
  from pyses.dynamical_cores.mass_coordinate import init_vertical_grid
  from pyses.dynamical_cores.model_info import models
  from pyses.dynamical_cores.model_config import init_default_config, hypervis_opts
  from pyses.dynamical_cores.model_state import remap_dynamics
  from pyses.dynamical_cores.run_dycore import init_simulator
  from pyses.analytic_initialization.moist_baroclinic_wave import (init_baroclinic_wave_config,
                                                                 init_baroclinic_wave_state, perturbation_opts)
  from pyses.operations_2d.operators import horizontal_vorticity
  from pyses.tracer_transport import mortar_fct
  from tests.test_data.mass_coordinate_grids import cam30
  be = get_backend()
  jnp = be.np

  def host(x):
    return np.asarray(be.unwrap(x)) if hasattr(be, "unwrap") else np.asarray(x)

  model = getattr(models, model_name)
  if grid_kind == "coarse":
    grid, dims = init_quasi_uniform_grid_elem_local(ne, npt, calc_smooth_tensor=True)
  elif grid_kind == "fine":
    grid, dims = init_quasi_uniform_grid_elem_local(2 * ne, npt, calc_smooth_tensor=True)
  else:
    grid, dims = init_refined_cubed_sphere(ne, npt, refined_roots(ne, npt), calc_smooth_tensor=True)
  v_grid = init_vertical_grid(cam30["hybrid_a_i"], cam30["hybrid_b_i"], cam30["p0"], model)
  physics_config, diffusion_config, timestep_config = init_default_config(
      ne if grid_kind != "fine" else 2 * ne, grid, v_grid, dims, model,
      hypervis_type=hypervis_opts.variable_resolution)
  form = os.environ.get("CAM_SE_DYNAMICS_FORM")
  if form:   # "theta_d" or "T": which formulation advances CAM-SE
    timestep_config = type(timestep_config)({**timestep_config, "cam_se_dynamics_form": form})
  state = init_baroclinic_wave_state(grid, v_grid, physics_config, init_baroclinic_wave_config(model_config=physics_config),
                                     dims, model, moist=True, pert_type=perturbation_opts.exponential)
  ones = jnp.ones_like(state["dynamics"]["d_mass"])
  coords = grid["physical_coords"]
  state["tracers"]["tracers"]["constant"] = ones
  state["tracers"]["tracers"]["coscos"] = ones * (jnp.cos(coords[..., 0])**2 * jnp.cos(coords[..., 1])**2)[..., None]

  diag = {"relax": 0, "relax_per_tracer": None, "alpha_flux": 0.0, "abs_flux": 0.0, "violation": 0.0, "stages": 0}

  def sink(relaxations, alpha_flux, abs_flux, violation):
    diag["relax"] += int(relaxations.sum())
    per = np.asarray(relaxations).reshape(-1)
    diag["relax_per_tracer"] = per if diag["relax_per_tracer"] is None else diag["relax_per_tracer"] + per
    diag["alpha_flux"] += float(alpha_flux.sum())
    diag["abs_flux"] += float(abs_flux.sum())
    diag["violation"] = max(diag["violation"], float(violation.max()))
    diag["stages"] += 1
  mortar_fct.set_diagnostic_sink(sink)

  W = host(grid["mass_matrix"])[..., None]
  radius = physics_config["radius_earth"]
  p_ref = np.asarray(cam30["hybrid_a_i"])
  ref_mid = 0.5 * (np.asarray(cam30["hybrid_a_i"])[1:] + np.asarray(cam30["hybrid_b_i"])[1:] +
                   np.asarray(cam30["hybrid_a_i"])[:-1] + np.asarray(cam30["hybrid_b_i"])[:-1])
  lev850 = int(np.argmin(np.abs(ref_mid - 0.85)))
  del p_ref
  p_top = float(np.asarray(cam30["hybrid_a_i"])[0]) * cam30["p0"]

  def masses(st):
    d = host(st["dynamics"]["d_mass"])
    out = {"d_mass": float(np.sum(W * d))}
    d = host(remap_dynamics(st["dynamics"], st["static_forcing"], v_grid, physics_config,
                            len(v_grid["hybrid_b_m"]), model)["d_mass"])
    for group in ("moisture_species", "tracers"):
      for name, q in st["tracers"].get(group, {}).items():
        out[name] = float(np.sum(W * d * host(q)))
    return out

  def snapshot(st):
    ps = host(st["dynamics"]["d_mass"]).sum(axis=-1) + p_top
    wind = st["dynamics"]["horizontal_wind"][..., lev850, :]
    vort = host(horizontal_vorticity(wind, grid, a=radius))
    return ps, vort

  steps_per_day = int(round(86400.0 / timestep_config["physics_dt"]))
  nsteps = days * steps_per_day
  simulator = init_simulator(grid, v_grid, physics_config, diffusion_config, timestep_config, dims, model)
  history = {"mass": [], "q_err": [], "relax": [], "violation": []}
  snaps = {"ps": [], "vort": []}
  ps0, vort0 = snapshot(state)
  snaps["ps"].append(ps0)
  snaps["vort"].append(vort0)
  t0 = time.time()
  name = f"{model_name}_{grid_kind}_ne{ne}"
  for step, (t, st) in enumerate(simulator(state)):
    history["mass"].append(masses(st))
    history["q_err"].append(float(np.abs(host(st["tracers"]["tracers"]["constant"]) - 1.0).max()))
    history["relax"].append(diag["relax"])
    history["violation"].append(diag["violation"])
    if (step + 1) % steps_per_day == 0:
      ps, vort = snapshot(st)
      snaps["ps"].append(ps)
      snaps["vort"].append(vort)
      finite = bool(np.isfinite(ps).all())
      m = history["mass"][-1]
      print(f"{name} day {(step + 1) / steps_per_day:5.2f} min ps {ps.min():.1f} finite {finite} "
            f"stages {diag['stages']} relax {diag['relax']} viol {diag['violation']:.1e} "
            f"wall {time.time() - t0:.0f} s", flush=True)
      if diag["relax_per_tracer"] is not None:
        print(f"    relaxations per tracer {diag['relax_per_tracer'].tolist()}  "
              f"max|constant-1| {max(history['q_err']):.2e}", flush=True)
      if not finite:
        break
    if step + 1 >= nsteps:
      break
  keys = list(history["mass"][0])
  np.savez(os.path.join(outdir, name + ".npz"),
           mass_keys=np.array(keys), mass=np.array([[m[k] for k in keys] for m in history["mass"]]),
           q_err=np.array(history["q_err"]), relax=np.array(history["relax"]),
           violation=np.array(history["violation"]),
           relax_per_tracer=(diag["relax_per_tracer"] if diag["relax_per_tracer"] is not None else np.zeros(0)),
           tracer_names=np.array(list(st["tracers"].get("moisture_species", {})) + list(st["tracers"].get("tracers", {})) +
                                 list(st["tracers"].get("dry_air_species", {}))),
           alpha_mean=diag["alpha_flux"] / diag["abs_flux"] if diag["abs_flux"] > 0 else 1.0,
           stages=diag["stages"], ps=np.array(snaps["ps"]), vort=np.array(snaps["vort"]),
           coords=host(grid["physical_coords"]), W=W[..., 0],
           physics_dt=timestep_config["physics_dt"], dt_dyn=timestep_config["dynamics"]["dt"],
           lev850=lev850, wall=time.time() - t0)
  print(f"wall {time.time() - t0:.0f} s", flush=True)


def _regrid(coords, field, res=1.0):
  """Nearest-node values on a ``res``-degree lat/lon grid."""
  from scipy.spatial import cKDTree
  lat, lon = coords[..., 0].ravel(), coords[..., 1].ravel()
  xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
  glat = np.deg2rad(np.arange(-90 + res / 2, 90, res))
  glon = np.deg2rad(np.arange(res / 2, 360, res))
  LA, LO = np.meshgrid(glat, glon, indexing="ij")
  g = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1).reshape(-1, 3)
  _, idx = cKDTree(xyz).query(g)
  return field.ravel()[idx].reshape(LA.shape), LA


def _plot(path, field, title, coords=None, W=None, cmap="RdBu_r", sym=True):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig, ax = plt.subplots(figsize=(10, 4.5))
  vmax = np.abs(field).max() if sym else None
  im = ax.imshow(field, origin="lower", extent=(0, 360, -90, 90), cmap=cmap,
                 vmin=-vmax if sym else None, vmax=vmax)
  if coords is not None:
    area = W.sum(axis=(1, 2))
    for e in np.flatnonzero(area < 0.6 * area.max()):
      c = np.rad2deg(coords[e])
      ring = np.concatenate([c[0, :], c[:, -1], c[-1, ::-1], c[::-1, 0]])
      lon = np.mod(ring[:, 1], 360)
      if np.ptp(lon) < 180:
        ax.plot(lon, ring[:, 0], "k-", lw=0.2)
  ax.set_ylim(0, 90)
  ax.set_title(title)
  fig.colorbar(im, ax=ax, shrink=0.8)
  fig.savefig(path, dpi=130, bbox_inches="tight")
  plt.close(fig)


def analyse(outdir):
  import glob
  runs = {}
  for f in sorted(glob.glob(os.path.join(outdir, "*.npz"))):
    d = dict(np.load(f))
    name = os.path.basename(f)[:-4]
    runs[name] = d
    keys = list(d["mass_keys"])
    mass = d["mass"]
    n100 = min(100, len(mass))
    drift100 = np.abs(mass[:n100] - mass[0]).max(axis=0) / np.abs(mass[0])
    drift_all = np.abs(mass - mass[0]).max(axis=0) / np.abs(mass[0])
    print(f"{name}: steps {len(mass)}, snapshots {len(d['ps'])}, dt_dyn {float(d['dt_dyn']):.1f}, "
          f"wall {float(d['wall']):.0f} s")
    for k, a, b in zip(keys, drift100, drift_all):
      print(f"  {k:16s} drift over first {n100} steps {a:.2e}   whole run {b:.2e}")
    print(f"  max|constant - 1| {d['q_err'].max():.2e}  relaxations {int(d['relax'][-1])}  "
          f"worst bound violation {d['violation'].max():.2e}  mean alpha {float(d['alpha_mean']):.4f}  "
          f"assembly stages {int(d['stages'])}")
    if d["relax_per_tracer"].size:
      print("  relaxations per tracer: " + ", ".join(f"{n} {int(r)}" for n, r in zip(d["tracer_names"], d["relax_per_tracer"])))
  by_model = {}
  for name in runs:
    model, kind, ne = name.rsplit("_", 2)
    ne = ne[2:]
    by_model.setdefault((model, ne), {})[kind] = runs[name]
  for (model, ne), group in by_model.items():
    if "fine" not in group:
      continue
    fine = group["fine"]
    day = min(len(g["ps"]) for g in group.values()) - 1
    ref_ps, LA = _regrid(fine["coords"], fine["ps"][day])
    ref_vort, _ = _regrid(fine["coords"], fine["vort"][day])
    wt = np.cos(LA)
    nh = LA > 0
    for kind in ("coarse", "refined"):
      if kind not in group:
        continue
      g = group[kind]
      ps, _ = _regrid(g["coords"], g["ps"][day])
      vort, _ = _regrid(g["coords"], g["vort"][day])
      for label, a, b in (("ps", ps, ref_ps), ("vort850", vort, ref_vort)):
        diff = a - b
        l2 = np.sqrt(np.sum(wt * diff**2) / np.sum(wt * b**2))
        l2_nh = np.sqrt(np.sum((wt * diff**2)[nh]) / np.sum((wt * b**2)[nh]))
        print(f"{model} {kind} ne{ne} day {day}: {label} vs fine  rel l2 {l2:.3e} (NH {l2_nh:.3e})  "
              f"max {np.abs(diff).max():.3e}")
      outline = (g["coords"], g["W"]) if kind == "refined" else (None, None)
      _plot(os.path.join(outdir, f"{model}_{kind}_ne{ne}_ps_diff.png"), ps - ref_ps,
            f"{model} {kind} minus fine: surface pressure (Pa), day {day}", *outline)
      _plot(os.path.join(outdir, f"{model}_{kind}_ne{ne}_vort_diff.png"), vort - ref_vort,
            f"{model} {kind} minus fine: vorticity near 850 hPa (1/s), day {day}", *outline)
    for kind, g in group.items():
      ps, _ = _regrid(g["coords"], g["ps"][day])
      vort, _ = _regrid(g["coords"], g["vort"][day])
      outline = (g["coords"], g["W"]) if kind == "refined" else (None, None)
      _plot(os.path.join(outdir, f"{model}_{kind}_ne{ne}_vort.png"), vort,
            f"{model} {kind}: vorticity near 850 hPa (1/s), day {day}", *outline)
      _plot(os.path.join(outdir, f"{model}_{kind}_ne{ne}_ps.png"), ps - 1e5,
            f"{model} {kind}: surface pressure - 1000 hPa (Pa), day {day}", *outline)


if __name__ == "__main__":
  if sys.argv[1] == "run":
    run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
  else:
    analyse(sys.argv[2])
