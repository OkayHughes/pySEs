# Mortar AMR progress

Plan: `docs/mortar_amr_handoff.md`. Branch `mortar-amr`, from `ad-hardening` at `29e10cc`.
All numbers are relative unless stated, and were measured on the commit named in each phase.

## Phase 0: land the oracle

Commit `c934181`. Files: `tests/reference_implementations/mortar_reference.py` (verbatim),
`tests/fast_tests/operations_2d_tests/test_mortar_reference.py`, `docs/mortar_amr_handoff.md`.

`python mortar_reference.py` reproduces §9 and §2.9 of the plan (15 s here). The uncorrected
(GD_h) values differ from the §9 table by up to one order (for example 1.8e-4 against 2.1e-3 for one
refined element); they depend on the random draw, as §9 says. Every corrected or projected
quantity is at roundoff.

| Gate 0 criterion | Tolerance | Measured (worst over meshes) |
|---|---|---|
| Projector identities (idempotent, W-self-adjoint, `P 1 = 1`, mass), five plane meshes | ≤ 1e-12 | 6.7e-16 |
| Corrected (GD_h) | ≤ 1e-12 | 5.5e-17 |
| `⟨1, div_c u⟩` | ≤ 1e-12 | 4.5e-17 |
| `dM/dt` | ≤ 1e-12 | 2.6e-16 |
| `dE/dt`, projected products | ≤ 1e-12 | 4.5e-16 |
| Tracer assembly, `npt` 4 and 5, 200 trials: undershoot, overshoot, mass, `q = 1` | ≤ 1e-12 | 5.6e-17, 0, 4.1e-16, 2.2e-16 |
| Uncorrected (GD_h), refined meshes (non-vacuity) | > 1e-6 | ≥ 4.2e-4 |
| Raw-product `dE/dt`, refined meshes (non-vacuity, added) | > 1e-6 | ≥ 1.1e-4 |
| Section M sphere (added): projector, (GD_h), `dM/dt`, projected `dE/dt`, tracer | ≤ 1e-12 | 1.8e-15, 1.6e-17, 5.3e-17, 9.7e-17, 1.3e-15 |

`n_Γ` on the five meshes: 0, 12, 16, 24, 48.

## Phase 1: refined meshes

Commit `b7143a2`. New: `pyses/mesh_generation/refinement.py` (leaves, isoparametric child maps,
`init_refined_cubed_sphere`, `init_refined_periodic_plane`, `sinusoidal_warp`),
`pyses/mesh_generation/mortar_tables.py` (topology and every §4 table),
`eval_metric_terms_elem_local_cart`. Tests: `tests/fast_tests/mesh_generation_tests/test_refinement.py`,
helpers in `tests/fast_tests/mortar_utils.py`.

| Gate 1 criterion | Tolerance | Measured |
|---|---|---|
| Plane `Σ mass_matrix` = area, unwarped, five patterns | ≤ 1e-13 | 2.2e-16 |
| Slave node position = master map at `τ`, plane (warped, five patterns) | ≤ 1e-12 of element size | 1.0e-15 |
| Same, refined cubed sphere (`ne = 3`, face interior, cube corner, cube edge) | ≤ 1e-12 | 1.0e-15 |
| Coincident unconstrained nodes agree, plane / sphere | ≤ 1e-12 | 2.1e-16 / 1.4e-15 |
| Edge-balance violation raises | raises | `ValueError` |
| Hanging edge on a pole raises | raises | `ValueError` (`nx = 2`, element at the pole refined) |
| `n_Γ` matches the reference | 12, 16, 24, 48 | 12, 16, 24, 48 (conforming pattern: no `"mortar"` entry) |
| Added: node positions equal `mortar_reference.Mesh`, five patterns | ≤ 1e-12 | 8.9e-16 |
| Added: constraint rows equal the reference's (as functionals of global DOFs) | ≤ 1e-13 | passes |
| Added: unrefined sphere equals `init_quasi_uniform_grid_elem_local` | bitwise metric | bitwise |
| Added: sharding, MPI and stub assembly refuse mortar grids | raises | `NotImplementedError` |

Informational: the warped plane's `Σ W` differs from the area by 1.9e-7 to 1.4e-4, because GLL
quadrature of a non-polynomial `J` is not exact. The area criterion is therefore checked unwarped.

The conforming grid arrays (sphere `nx` 3 and 4, plane 3×3; 39 arrays) were compared against an
`ad-hardening` worktree: all bit-identical.

## Phase 2: mortar assembly

Commit `41d9fd4`. `project_scalar_mortar`, `init_mortar_projection_matrix` (sparse `P_h`, tests
only), `minmax_scalar` over `minmax_triple`, all in `pyses/operations_2d/local_assembly.py`.
Tests: `tests/fast_tests/operations_2d_tests/test_mortar_projection.py`.

| Gate 2 criterion (warped plane, five patterns) | Tolerance | NumPy | JAX | torch |
|---|---|---|---|---|
| `project_scalar` = reference dense `P` | ≤ 1e-12 | 1.3e-15 | 1.3e-15 | 1.2e-15 |
| Idempotent | ≤ 1e-12 | 3.1e-16 | 3.1e-16 | 2.3e-16 |
| W-self-adjoint | ≤ 1e-12 | 1.4e-17 | 1.4e-17 | 9.7e-18 |
| `P 1 = 1` | ≤ 1e-12 | 6.7e-16 | 6.7e-16 | 7.8e-16 |
| Mass preserving | ≤ 1e-12 | 3.6e-17 | 3.6e-17 | 3.6e-17 |
| Refined sphere: worst identity (added) | ≤ 1e-12 | 6.7e-16 | 6.7e-16 | 6.7e-16 |
| Conforming `project_scalar`, `minmax_scalar`, `project_scalar_3d` bit-identical to `ad-hardening` (sphere `nx=4`, plane 3×3) | bitwise | yes | yes | yes |
| `probe_forward_reverse` (rtol 1e-12) and `probe_fd_directional` | pass | n/a | pass | pass |
| Added: sparse `P_h` = reference `P` | ≤ 1e-12 | pass | pass | pass |
| Added: `minmax_scalar` on element-constant data = brute-force neighbour max | exact | pass | pass | pass |

The mortar branch also traces under `jax.jit` (jitted output equals eager output exactly).

## Phase 3: flux correction

Commit `2ae67e5`. `mortar_flux_correction` in `pyses/operations_2d/operators.py`, added by
`horizontal_divergence` behind the static check. Tests:
`tests/fast_tests/operations_2d_tests/test_mortar_divergence.py`.

| Gate 3 criterion | Tolerance | NumPy | JAX | torch |
|---|---|---|---|---|
| (GD_h), `f` and `u` projected, five patterns | ≤ 1e-12 | 1.2e-17 | 1.2e-17 | 9.0e-18 |
| (GD_h), `u` a raw nodal product | ≤ 1e-12 | 9.5e-18 | 9.5e-18 | 1.5e-17 |
| `⟨1, div u⟩_W` | ≤ 1e-13 | 6.5e-18 | 6.5e-18 | 6.5e-18 |
| Divergence = reference `div(u, correct=True)` | ≤ 1e-11 | 1.2e-15 | 1.2e-15 | 1.2e-15 |
| Sphere, section M pattern (28 slave edges, as in `SphereMesh`): (GD_h) | ≤ 1e-11 | 8.3e-18 | 8.3e-18 | 6.5e-18 |
| Sphere: `⟨1, div u⟩_W` | ≤ 1e-11 | 4.5e-18 | 5.4e-18 | 4.0e-18 |
| Sphere: agreement with `SphereMesh` | ≤ 1e-10 | 1.3e-15 | 1.3e-15 | 1.3e-15 |
| Smooth field, order at hanging-edge nodes, `nx` 8 → 32 | ≥ 2 | 2.05 | (same test) | (same test) |
| Smooth field, order elsewhere vs uniform mesh | conforming rate | 3.21 vs 3.19 | | |
| AD probes on the corrected divergence | pass | n/a | pass | pass |
| Conforming divergence, vorticity, gradient, weak Laplacian bit-identical to `ad-hardening` (added) | bitwise | yes | yes | yes |

Smooth-field max errors of `P_h div u` (warped unit square, refined block `[0.25, 0.5]²`, `npt = 4`):

| `nx` | Interface DOFs | Elsewhere | Uniform mesh |
|---|---|---|---|
| 8 | 3.39e-1 | 1.24e-1 | 1.24e-1 |
| 16 | 8.40e-2 | 1.14e-2 | 1.18e-2 |
| 32 | 1.97e-2 | 1.45e-3 | 1.50e-3 |

Pairwise orders at the interface are 2.01 to 2.13, as §2.5 predicts (`d − 1`); elsewhere the
error equals the uniform mesh's.

## Phase 4: shallow water

Committed together with this section, after `467ff54`.

Code:

- `pyses/dynamical_cores/shallow_water_3d/explicit_terms.py`. Behind the static `"mortar" in h_grid`
  check, `init_mortar_variables` adds `mass_flux = P_h(d_mass u)` and `bernoulli = P_h(|u|²/2 + phi)`,
  both projected per level.
- The mass divergence and the tracer-consistency flux use `mass_flux`. The gradient term is `-grad(bernoulli)`.
  The vorticity term is `((f + ζ)/d_mass) k×F`.
- `pyses/analytic_initialization/williamson_init.py` gains TC5 (`init_williamson_tc5_config`,
  `init_williamson_tc5_state`).

Tests: `tests/fast_tests/dynamical_cores_tests/test_mortar_shallow_water.py`, plus the GPU driver
`tests/slow_tests/mortar_shallow_water.py` (`run` / `analyse`).

| Gate 4 criterion | Tolerance | NumPy | JAX | torch |
|---|---|---|---|---|
| Sphere (`ne = 3`, 3 refined roots, TC2 α = π/4 + random constrained perturbation): relative `dE/dt` | ≤ 1e-12 | 2.5e-18 | 1.2e-17 | 3.4e-17 |
| Sphere: relative `dM/dt` | ≤ 1e-13 | 2.8e-18 | 9.3e-18 | 1.1e-17 |
| Warped periodic f-plane (4×4 roots, L-shaped block): `dE/dt` | ≤ 1e-12 | 1.5e-16 | 1.4e-18 | 3.1e-17 |
| f-plane: `dM/dt` | ≤ 1e-13 | 5.3e-17 | 4.9e-17 | 3.6e-17 |
| Non-vacuity (added): raw products in place of `F`, `G` give sphere / plane `dE/dt` | > 1e-9 | 1.4e-7 / 2.4e-2 | n/a | n/a |
| Tracer-consistency flux equals `P_h(d_mass u)` | ≤ 1e-13 rel | pass | pass | pass |
| RK4, 4 h, dt 600/300/150 s: mass drift | ≤ 1e-14 | ≤ 2e-16 | pass | pass |
| RK4 energy drift (5.24e-7, 1.67e-8, 5.25e-10): order | ≥ 4 | 4.97, 4.99 | pass | pass |
| AD probes on the tendency (forward vs reverse, FD directional) | pass | n/a | pass | pass |
| Conforming shallow-water tendency bit-identical to `ad-hardening` (added) | bitwise | yes | yes | not comparable, see below |

The RK4 drifts are larger than the reference's (7e-11, 2e-12, 5e-14) because the state carries a
10 m/s random wind and a 10 % random depth perturbation. The ratio per halving is about 31, the
same dt⁵ behaviour.

Torch on `ad-hardening` is not bitwise reproducible from run to run: two runs of the same
conforming tendency differ by up to 2.8e-17, even with `OMP_NUM_THREADS=1` and `PYTHONHASHSEED=0`.
This branch and `ad-hardening` differ by at most 1.4e-17, inside that spread.

Model runs used the `pyses_gate4` job on one Derecho A100 with JAX. Each run takes its
`dt_dyn` from `eval_cfl_3d`, so a refined grid automatically gets the fine-mesh limit. "Fine" is
uniform `2·ne`. The npz names carry the coarse `ne`.

| Run | Elements | `dt_dyn` (s) | Days | Finite | Mass drift | Energy drift | Wall (s) |
|---|---|---|---|---|---|---|---|
| TC2 ne10 coarse | 600 | 450 | 5 | yes | 4.0e-16 | 5.5e-12 | 6 |
| TC2 ne20 fine | 2400 | 300 | 5 | yes | 0 | 4.9e-14 | 6 |
| TC2 ne10 refined (roots within 35° of (0°, 0°)) | 756 | 300 | 5 | yes | 0 | 2.2e-12 | 17 |
| TC5 ne15 coarse | 1350 | 225 | 6 | yes | 1.7e-16 | 5.9e-6 | 13 |
| TC5 ne30 fine | 5400 | 150 | 6 | yes | 1.7e-16 | 6.2e-7 | 18 |
| TC5 ne15 refined (roots within 40° of the mountain) | 1827 | 163.6 | 6 | yes | 1.7e-16 | 3.3e-6 | 36 |
| Galewsky ne30 coarse | 5400 | 150 | 6 | yes | 1.9e-16 | 3.7e-5 | 12 |
| Galewsky ne60 fine | 21600 | 90 | 6 | yes | 3.8e-16 | 4.2e-6 | 25 |
| Galewsky ne30 refined (roots centred 25°N to 70°N) | 9744 | 75 | 6 | yes | 1.9e-16 | 4.7e-6 | 58 |

TC2 has hyperviscosity off. TC5 and Galewsky use `hypervis_opts.variable_resolution`. Energy drift in
those two runs is hyperviscous dissipation.

TC2 depth error against the analytic steady state at day 5, normalised as in Williamson et al.:

| | l1 | l2 | linf |
|---|---|---|---|
| ne10 coarse | 4.60e-6 | 6.25e-6 | 3.57e-5 |
| ne20 fine | 2.53e-7 | 3.40e-7 | 1.93e-6 |
| ne10 refined | 4.95e-6 | 6.66e-6 | 5.21e-5 |
| refined / coarse (≤ 1.5) | 1.08 | 1.07 | 1.46 |

- **TC2 error field.** The refined error field (`tc2_refined_ne10_herr.png`) shows the same element-imprint pattern as the
  coarse run. Inside the patch it is smaller.
- **TC2 interface features.** No stripe follows the patch boundary. The largest refined-run errors are isolated nodes. Two of
  them lie near the patch's southern corner (about 350°E, 35–45°S), which is where the linf ratio
  of 1.46 comes from. That is within the bound, but it is the closest criterion to its limit.

Against the uniform fine run, on a 1° nearest-node grid, at day 6:

| | TC5 depth, rel l2 | TC5 max (m) | Galewsky vorticity, rel l2 | Galewsky max (1/s) |
|---|---|---|---|---|
| coarse | 2.54e-3 | 174 | 1.08 | 2.6e-4 |
| refined | 1.47e-3 | 145 | 0.101 | 5.5e-5 |

- **TC5.** The refined-minus-fine depth difference is close to zero inside the refined cap. All of
  its structure is in the coarse region, with no signal at the interface.
- **Galewsky.**
  - Coarse ne30 is out of phase with ne60 by day 6, whereas the refined run tracks the fine one.
  - The remaining differences are small filaments inside the band, a few points at the north pole
    (coarse region), and faint ripples where a filament leaves the band near 280°E, 20°N.
  - No noise is aligned with the hanging edges.

Plots and npz files are in the session scratchpad, not the repository. To regenerate them, run
`python -m tests.slow_tests.mortar_shallow_water run|analyse`.

Backends: the fast tests pass on all three backends. NumPy: 6 passed, 1 skipped (the AD probes).
JAX and torch: 5 passed, 2 skipped (the AD probes run; the monkeypatched non-vacuity test is
NumPy only, because JIT caches would hide the patch). The model runs were on JAX (GPU) only.

## Backends

Mortar tests (Phases 0–3) were run on NumPy, JAX and torch as listed above.
Full `run_test_matrix.py numpy jax torch --exclude-slow` on `2ae67e5` (JAX on CPU):

| Backend | Result |
|---|---|
| NumPy | PASS: 352 passed, 83 skipped |
| torch | PASS: 430 passed, 5 skipped |
| JAX | Not clean, for a reason that is also on `ad-hardening`; see below |

The JAX config does not complete in one process, on this branch or on `ad-hardening` (`29e10cc`).
XLA aborts (`Fatal Python error: Aborted` in `backend_compile_and_load`) while compiling the
CAM-SE trajectory tests in `tests/fast_tests/ad_tests/test_step_gradients.py`. The failures:

- On the login node, and on a full Derecho node, `test_cam_se_trajectory_checkpoint_equivalent`
  aborts. Run alone it passes on both commits (≈ 20 min, 25 GB).
- With that test deselected, `ad-hardening` aborts inside `test_cam_se_trajectory_reverse`.
  `2ae67e5` fails `test_cam_se_trajectory_reverse` (the message is lost to the abort that
  follows) and aborts in the next test. Run alone, `test_cam_se_trajectory_reverse` passes on
  `2ae67e5`.
- With all of `test_step_gradients.py` ignored, `2ae67e5`: 415 passed, 5 skipped, 7 failed.
  All 7 failures are in `tests/fast_tests/test_state_cache.py`, with the XLA CPU JIT error
  `INTERNAL: Failed to materialize symbols`. The file alone passes (8 passed). It uses no mortar
  code. I did not rerun this ignored-file configuration on `ad-hardening`.

None of the failing tests build a mortar grid, and the abort reproduces on `ad-hardening`, so I
read this as a pre-existing XLA CPU problem with many compilations in one process, not a mortar
regression. Every mortar test passes on JAX.

## Deviations from the plan

1. **Hanging edges are found geometrically, not by integer intervals mapped through
   `face_connectivity`.** Leaf corners and edge midpoints are evaluated from the root maps and
   clustered with a KD-tree (periodic on the plane); edges are then matched by vertex ids. A
   bilinear map restricted to a shared root edge is linear interpolation between the shared
   corners, so these points coincide to roundoff across root boundaries, and no direction-flag
   convention is relied on. Edge balance is asserted: any edge that is neither conforming nor half
   of a master raises.
2. **Module split.** Topology and tables are in `mortar_tables.py`, not `refinement.py`, because
   `horizontal_grid` builds the tables and `refinement` imports `mesh`, which imports
   `horizontal_grid`. `init_quadtree_leaves(levels, num_roots)` takes no geometry; the
   constructors evaluate maps.
3. **Tables are built in `init_spectral_element_grid`** (new `mortar_topology` argument, passed
   through both `metric_terms_to_grid`), from the grid's own `mass_matrix`, so `W` in the tables is
   bitwise the `W` the operators use. The plan put the denominator in `metric_terms_to_grid`.
4. **Edge parameters.** The hanging-edge list stores `σ0, σ1 ∈ [0, 1]` (master edge parameter,
   increasing with node index) instead of `τ ∈ [-1, 1]`. Outward signs are derived from the SBP
   matrix: pySEs stores GLL points in descending order, so the outward sign is **+1 on the
   low-index side**, the reverse of the plan's §2.1 wording.
5. **Extra table** `slave_mask` (1 on constrained nodes) in `grid["mortar"]`, used to zero slave
   residuals.
6. **`eval_metric_terms_elem_local` now calls `eval_metric_terms_elem_local_cart`** instead of
   staying textually unchanged; the arithmetic is the same and the outputs are bit-identical.
7. **Refined plane numbering.** Roots are numbered `m * nx + l` from the lower-left; logical domain
   `origin + [0, Lx) × [0, Ly)`, with the origin defaulting to `init_uniform_grid`'s centred
   square. The vector convention and metric pre-swap follow `init_uniform_grid`.
8. **"Hanging-edge nodes" in the convergence criterion** means every coincident copy of a node on
   a master or slave edge. A refined block's corner, seen from its diagonal neighbour, is an
   interface DOF with the interface's second-order error; counting it as "elsewhere" makes the
   conforming-rate criterion appear to fail.
9. **Phase 4 test cases.** TC5 was not in `pyses/analytic_initialization/`, so I added it. The
   refined-plane budget test runs `models.shallow_water_f_plane` with `radius_earth = 1` on a
   warped, refined periodic plane; it does not use a Williamson or Galewsky state. The
   tracer-consistency term returns the projected flux whenever `common_variables` contains
   `"mass_flux"`. That key exists only on mortar grids, so the conforming path is unchanged.
