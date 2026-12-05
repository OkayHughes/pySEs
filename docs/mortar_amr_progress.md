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
