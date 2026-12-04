# Mortar-method non-conforming refinement in pySEs — implementation handoff

Status: plan, not started. Written 2026-12-04 against `ad-hardening` at `29e10cc`.
Branch: create `mortar-amr` from `ad-hardening`.
Companion file: `mortar_reference.py` (dense NumPy oracle; every formula below is implemented and checked there, on a warped plane and on a refined cubed sphere; about 10 s; `--transport` and `--sphere` add slower runs).

## 0. What this is

Add 2:1 non-conforming h-refinement to pySEs so that a quadtree-refined mesh keeps the
conservation properties of the conforming CAM-SE/HOMME discretization. Static refinement first;
run-time adaptivity is the last phase and is design-only in this document.

Three mathematical ingredients, all verified in `mortar_reference.py`:

1. **Isoparametric children.** A child element's map is its parent's map restricted to a
   sub-square. Nothing else gives matching geometry on the two sides of a hanging edge.
2. **W-orthogonal mortar projector** `P_h = S (SᵀWS)⁻¹ SᵀW`, replacing unit-weight DSS.
3. **Edge flux correction** in the strong-form divergence, replacing the GLL boundary flux on
   each hanging edge with the exact integral of the *coarse side's* flux polynomial, on both sides.

Two further results came out of checking the math numerically. Both change what has to be built:

4. **Energy conservation needs projected products.** On a mortar mesh a nodal product of two
   constrained fields is not in the constrained space. The shallow-water energy identity holds to
   roundoff only if the mass flux and Bernoulli function are projected with `P_h` before they are
   differentiated (§2.6). Without that, energy is conserved only to spatial truncation.
5. **`P_h` is not monotone, so tracers get their own assembly.** `P_h` can turn a non-negative
   field negative at hanging edges (−0.17 for `q = P_h(q dp)/P_h(dp)` with `q` in [0, 1]).
   Conforming DSS cannot. No linear assembly can be both bound-preserving and high-order at a
   hanging edge, so tracers are assembled with a flux-corrected Bernstein mass matrix (§2.8):
   exact bounds, exact mass, exact `q = 1`, and identical to the high-order result where no bound
   is active. The dynamics keep `P_h`.

## 1. Ground rules

These bind every phase.

- **Conforming meshes stay bit-for-bit.** `docs/ad_hardening_strategy.md` requires that the default
  forward model remain bitwise unchanged. Every mortar code path sits behind a *static* Python
  check, `if "mortar" in grid:` (a dict key, so it is resolved at trace time). Do not use
  zero-length arrays to make one path serve both cases.
- **Three backends.** Run `uv run python run_test_matrix.py numpy jax torch --exclude-slow`
  before declaring a phase done. Array code goes through `_be` (`pyses/_config.py`): `_be.np`,
  `_be.index_get`, `_be.index_add`, `_be.index_max`, `_be.vmap`, `_be.stop_gradient`. No JAX-only calls.
- **Host-side setup is NumPy.** Mesh generation and all mortar tables are built in NumPy at
  initialization, then wrapped with `device_wrapper`, as `init_spectral_element_grid` does now.
- **No while loops, no data-dependent shapes** inside jitted code (repo convention; reverse-mode AD).
- **No new dependencies.** NumPy and SciPy are already present.
- **Style.** Two-space indentation, numpydoc docstrings with array shapes, functions not
  subroutines, tests and docs with every change (`docs/source/contributing.rst`).
- **Out of scope until the end:** JAX sharding and MPI. Any mortar grid combined with
  `do_sharding` or `do_mpi_communication` must raise `NotImplementedError` with a clear message
  (in `shard_grid`, `make_grid_mpi_ready`, `project_scalar_global`).
- **Stop at gates.** Each phase ends in a gate. If a gate fails, stop and report; do not loosen a
  tolerance or move on. Report format is in §8.

## 2. Mathematics

Notation: element reference coordinates `(ξ¹, ξ²) ∈ [-1, 1]²` (pySEs `alpha`, `beta`; array axes
`i`, `j`). `npt = d + 1` GLL nodes with weights `w`. Element map Jacobian matrix `A = ∂x/∂ξ`
(`contra_to_physical`), `J = det A` (`metric_determinant`). Local, unassembled mass
`W = J · w_i · w_j` (`grid["mass_matrix"]`). `⟨f, g⟩_W = Σ_elements Σ_ij W f g`.

### 2.1 Local identity that never changes

With `F^a = J · (A⁻¹u)^a` (what `horizontal_divergence` differentiates), each element satisfies

```
⟨u, grad f⟩_e + ⟨f, div u⟩_e = Σ_edges  s · Σ_k w_k f_k F_k            (LD)
```

where on each edge `F` is the component normal to that edge, `s = ±1` is +1 on the high-index
edge and −1 on the low-index edge, and `k` runs over the edge's nodes. This is summation by parts
for GLL collocation. It is element-local and unaffected by refinement.

`F` has a geometric meaning used below: `F = det[u, t]`, with `t = ∂x/∂ξ_tangent` the edge tangent.
`s·F dξ_tangent` is the physical outward flux through a piece of edge. It depends only on `u` and
on how the edge is parametrized.

### 2.2 Refinement must be isoparametric

A leaf with logical position `(root, level, ix, iy)` uses the root's map composed with an affine
map onto the sub-square. Then on a hanging edge the coarse side and the fine side see the same
curve with affinely related parametrizations, and `F_fine = ½ F_coarse` at every point.

**What this buys is consistency, not conservation.** Every conservation identity below is
algebraic: it holds for any positive nodal weights and any child metric (§2.9). With children
rebuilt from their own corners on the sphere, mass and energy stayed at roundoff, but the
divergence of a smooth field was wrong by 0.16–0.36 at the interface, against 0.01–0.06 with
children restricted from the parent. The fine side receives a flux computed for a different geometry.

Enforce **edge 2:1 balance**: two leaves sharing an edge differ by at most one level. With edge
balance, the nodes of a master edge are never themselves hanging, so no constraint chains.
Assert this; do not implement transitive closure.

### 2.3 Constrained space

Per hanging edge: **master** = the coarse element's edge; **slaves** = the two fine edges.
Every node on a slave edge is *constrained*: its value is the master edge polynomial evaluated at
that point,

```
f_slave(q) = Σ_k ℓ_k(τ_q) f_master(k)
```

`ℓ_k` is the Lagrange basis on the master's `npt` edge nodes and `τ_q` the slave node's position
in the master's edge coordinate (`τ = (η − 1)/2` or `(η + 1)/2`, reversed if orientations differ).
Slave endpoints that coincide with master endpoints get unit rows automatically. The mid-edge
hanging node (two copies) is constrained. For odd `npt` it coincides with a master node.

`S` maps global unconstrained DOFs to local nodes: a single 1 for an unconstrained node, the row
above for a constrained node. `V¹_h = range(S)`.

### 2.4 Projector

```
P_h = S (SᵀWS)⁻¹ SᵀW
```

Properties, all at roundoff in the reference: idempotent; W-self-adjoint; `P_h 1 = 1`; hence
`⟨1, P_h f⟩_W = ⟨1, f⟩_W`. On a conforming mesh it is exactly today's `project_scalar`.

`M = SᵀWS` is diagonal except on the **interface set Γ** = all master-edge DOFs. On Γ it is a
sparse, well-conditioned block (diagonally scaled condition number 1.2 in the reference) whose
inverse is dense along each closed interface loop. Γ has `npt − 1` DOFs per master edge on a
closed loop.

**Lumping `M` to its row sums is a real alternative, not used here.** The lumped operator
`P_L = S diag(SᵀW1)⁻¹ SᵀW` is diagonal, W-self-adjoint and conserves both mass and (with §2.6)
energy to roundoff in the reference. But it is not a projection: it changes a field that is
already continuous. For a smooth field on the reference mesh the change is 1.1e-2 at `npt=4`,
8.6e-5 at `npt=8`, 6.7e-6 at `npt=10` (spectral, with a large constant); for rough fields it is
about 3e-2 regardless. Build the exact projector. Keep `P_L` in mind as the fallback for risk R4,
since it needs no global solve.

### 2.5 Flux correction

Summing (LD) over elements, conforming edges cancel node by node. On a hanging edge the coarse
side uses one GLL rule and the fine side two, on a degree-`2d` integrand; they do not cancel.

Define the outward nodal fluxes `Fout_m = s_m F` on the master edge and `Fout_s = s_s F` on a
slave edge (each in its own element's reference coordinates). Precompute

```
A1[j, k] = ∫₋₁¹ ℓ_j ℓ_k dη                                   exact 1-D mass matrix
C[j, k]  = |dτ/dη| ∫₋₁¹ ℓ_j(η) ℓ_k(τ(η)) dη                  mixed mass, one per slave edge; |dτ/dη| = ½
```

with `npt + 1` Gauss–Legendre points (exact). Then add to the strong-form divergence
`δ = (Wδ) / W`, where

```
master edge nodes:  Wδ += A1 · Fout_m − w ∘ Fout_m
slave edge nodes:   Wδ += −C · Fout_m − w ∘ Fout_s
```

`Fout_m` in the slave line is the **master's** nodal flux. Using the slave's own flux polynomial
there is the natural mistake: the metric is not polynomial, so the two sides would integrate
different approximations of the same flux. The reference shows it: with each side's own
polynomial, (GD_h) is exact on straight edges (3e-17) and fails on curved ones (7.5e-5).
**A test on an un-warped plane cannot catch this.** Corner nodes lie on two edges; contributions add.

Result, at roundoff in the reference for random data:

```
⟨f, div_c u⟩_W + ⟨u, grad f⟩_W = 0     for all f ∈ V¹_h and all u single-valued at coincident nodes   (GD_h)
```

Note what (GD_h) does *not* need: `u` need not be in the constrained space. `f` must be.

Useful identity for testing: `A1 − diag(w) = −c (w∘P_d)(w∘P_d)ᵀ` with `c = d(d+1)/(2(2d+1))` and
`P_d` the Legendre polynomial at the nodes. The master-side correction only sees the top Legendre
mode of the edge flux. Its row sums are zero.

**Pointwise accuracy drops by one order at hanging-edge nodes.** By the identity above, `Wδ` is
proportional to the top Legendre coefficient of the edge flux, `O(h^(d+1))` in reference units;
dividing by `W ∝ h²` leaves `δ = O(h^(d−1))`: second order for cubics, where the element's own
divergence error is third order. Measured on the sphere (max error, smooth field):

| `ne` | Unrefined | Refined, corrected | Refined, uncorrected |
|---|---|---|---|
| 3 | 1.5e-2 | 6.2e-2 | 1.8e-2 |
| 5 | 3.3e-3 | 2.0e-2 | 3.8e-3 |
| 7 | 1.2e-3 | 9.7e-3 | 1.4e-3 |

Tested against a smooth function the correction is a quadrature error of order `2d`, so it is
small in the weak sense, and the solution did not notice in a short run: steady shallow-water
flow (Williamson 2) to T = 0.3 gave max height errors of 2.96e-3, 3.02e-4, 4.07e-5 on the refined
conservative scheme against 2.82e-3, 2.93e-4, 3.32e-5 unrefined. Long runs are untested.

**Weak-form operators need no correction.** `horizontal_weak_divergence`,
`horizontal_weak_laplacian` and the vector Laplacian never evaluate a boundary term. With mortar
assembly the weak Laplacian is symmetric, negative semi-definite and mass-conserving as it stands.
The existing `lap_unscaled /= grid["mass_matrix"]` followed by projection equals
`S M⁻¹ Sᵀ residual` exactly.

### 2.6 Energy: project products before differentiating

For rotational shallow water with `E = ⟨1, ½h|u|² + ½gh²⟩_W`:

```
F = P_h(h u)                 (componentwise)
G = P_h(½|u|² + g h)
q = (ζ + f) / h              (nodal)
∂h/∂t = −P_h div_c(F)
∂u/∂t = −P_h[ q k×F + grad G ]
```

gives `dE/dt = 0` to roundoff. Proof sketch: self-adjointness moves `P_h` onto `hu` and `B`,
producing `F` and `G`; `F·(k×F) = 0` pointwise; (GD_h) with `f = G` kills the rest.
All three uses are needed. From the reference, random constrained state, relative `dE/dt`:

| Variant | dE/dt |
|---|---|
| raw `hu`, raw `B` | 1.4e-4 |
| projected `F`, raw `B` | 1.3e-4 |
| raw `hu`, projected `G` | 2.6e-6 |
| `F` projected in div only | 3.8e-5 |
| `F` in div and Coriolis, `G` projected | 2.9e-16 |

For smooth, well-resolved states the raw-product error is spectrally small (3.6e-7 at `npt=4`,
1.7e-12 at `npt=10` in the reference), which is why it is easy to miss. On a conforming mesh
`P_h(hu) = hu`, so the extra projections are the identity there — but they must still sit behind
the static `"mortar" in grid` check to keep the conforming graph unchanged.

Mass conservation needs only §2.4 and §2.5.

### 2.7 Vectors

pySEs stores and projects vectors as physical components, one scalar projection each. Keep that:
constrain each component as a scalar. (GD_h) does not require more. Lat/lon components are
singular at the poles, so interpolating them along a hanging edge that touches a pole node is
inaccurate. Phase 1 must refuse a refinement pattern with a hanging edge that has a node within
1e-8 of a pole. Lifting that restriction means constraining Cartesian components via
`grid["physical_to_cartesian"]`; not in scope.

### 2.8 Tracer assembly: Bernstein unknowns and a flux-corrected mass matrix

Used only for tracers, only on mortar grids, in place of `project_tracer_3d`. This is
finite-element flux-corrected transport applied to the assembly step (Zalesak 1979; Lohmann,
Kuzmin, Shadid & Mabuza, J. Comput. Phys. 2017, doi:10.1016/j.jcp.2017.04.059).

**Why a new operator.** The negative weights come from evaluating a cubic between its nodes. A
linear operator with non-negative weights can reproduce at most linear functions, so the fix has
to be nonlinear: a bound-preserving low-order assembly, a high-order one, and a limiter between.

**Inputs per tracer stage.** Element-local limited mixing ratio `q*`; the element-local mass
`dp*` the limiter used (`d_mass_for_limiter`); weights `ω = W · dp*`; per-element bounds; and
`dp_new = P_h(dp*)`, the continuous mass the dynamics will carry.

**Unknowns.** Same constrained space `V¹_h`, different coordinates. On every master edge the
`d − 1` interior nodal values are replaced by Bernstein coefficients; the two endpoints stay
nodal. With `β_j(s) = C(d, j) s^j (1 − s)^(d−j)` and `s = (τ + 1)/2`, the value at any point of
the edge is `Σ_j β_j(s) b_j`. Since `β_j ≥ 0` and `Σ_j β_j = 1`, every local value — master
interior nodes and all slave nodes — is a convex combination of unknowns. Call the resulting
local-from-unknown matrix `S⁺` (`S⁺ = S R`, `R` invertible, `S⁺ ≥ 0`, rows sum to 1).

**Low order (bound-preserving).** `D = S⁺ᵀ ω` (positive), `b_L = S⁺ᵀ(ω q*) / D`. Each `b_L` is a
convex average of the `q*` in its stencil.

**High-order target.** The `ω`-weighted projection onto `V¹_h`: solve `(SᵀΩS) x = SᵀΩ q*` with
`Ω = diag(ω)`, in the **nodal** basis, by `K` defect-correction steps from the lumped start:

```
D_n = Sᵀω,   x ← Sᵀ(ω q*) / D_n,   repeat K times:  x ← x + (Sᵀ(ω q*) − Sᵀ(ω · S x)) / D_n
```

Contraction factor 0.17 in the reference (0.94–0.98 if the same iteration is run in the
Bernstein basis — do not do that). Every iterate conserves mass and keeps `q = 1`, so `K` only
affects accuracy; `K = 8` leaves a smooth continuous field unchanged to 5e-10. Convert per edge:
`b_H = R⁻¹ x` (one fixed `npt × npt` matrix; endpoints unchanged). Only interface unknowns iterate.

**Fluxes and limiter.** With `M⁺ = S⁺ᵀ Ω S⁺` (non-negative entries; off-diagonal only between
unknowns of the same master edge),

```
F_ij = M⁺_ij (b_H,i − b_H,j) = −F_ji
P⁺_i = Σ_j max(0, F_ij)          P⁻_i = Σ_j min(0, F_ij)
Q⁺_i = D_i (b_max,i − b_L,i)     Q⁻_i = D_i (b_min,i − b_L,i)
R⁺_i = min(1, Q⁺_i / P⁺_i)       R⁻_i = min(1, Q⁻_i / P⁻_i)        (1 where P is zero)
α_ij = min(R⁺_i, R⁻_j) if F_ij > 0 else min(R⁻_i, R⁺_j)
b_i  = b_L,i + (1 / D_i) Σ_j α_ij F_ij
```

`b_min,i`, `b_max,i`: min and max of the element bounds over every element with a node in
unknown `i`'s stencil. Use the bounds the limited values actually satisfy:
`lo_e = min(limiter lower bound, element min of q*)`, likewise `hi_e` (the limiter relaxes a
bound to the element mean when the mean is outside it). Finally `q_new = S⁺ b` at every local
node and tracer mass `= q_new · dp_new`.

**What is guaranteed** (all at roundoff in the reference, 200 random trials, `npt` 4 and 5):

- Bounds: `b ∈ [b_min, b_max]` by Zalesak; `q_new` is a convex combination of `b`.
- Mass: `⟨dp_new, q_new⟩_W = Dᵀb = ⟨dp*, q*⟩_W`. The first equality needs `range(S⁺) = V¹_h` and
  `dp_new = P_h(dp*)`; the second holds because the fluxes are antisymmetric.
- Consistency: `q* ≡ 1` gives `b_L = b_H = 1`, `F = 0`, `q_new = 1`.
- No limiting needed ⇒ `α = 1` ⇒ `q_new` is the `ω`-weighted projection, high-order and idempotent.

**What it costs.** Bounding Bernstein coefficients is sufficient, not necessary, for bounding
nodal values, so the limiter is somewhat stricter than it must be. Time-stepped transport
through a 2×2-element refined block (an interface-dominated worst case), relative L2 error:

| Field | No refinement | Refined, `P_h` (min q) | Refined, flux-corrected (min q) | Refined, low order only |
|---|---|---|---|---|
| cosine bell, radius 2.0 coarse elements | 0.073 | 0.059 (−1.6e-2) | 0.066 (0) | 0.492 |
| cosine bell, radius 1.2 | 0.225 | 0.161 (−2.0e-2) | 0.210 (0) | 0.738 |
| cylinder, radius 0.9 | 0.428 | 0.405 (−4.1e-2) | 0.417 (0) | 0.750 |

Mass drift ≤ 1e-14 in every run. The low-order assembly alone is first-order at the interface
and destroys the solution; it must only ever appear through the limiter.

**Rejected variants (tested).** One blend factor per refinement boundary, instead of pair
fluxes: bound-preserving and conservative, but it lost the entire refinement gain (L2 0.239
against 0.224 unrefined), because one node near zero drives the whole boundary to low order.
Repeating limiter → `P_h`: violation 0.26 → 0.05 after 12 passes; too slow. Bounds from limited
values instead of element bounds: more diffusive.

**Two conditions the tests exposed.**

- Tracer fields must enter the first step already in the constrained space. Sampling an initial
  condition pointwise at slave nodes produced out-of-bound element means in the first stages
  (2 events, 4.6e-6). Pass initial tracers through this assembly once.
- The corrected edge flux integrates the master's cubic between its nodes, so an element mean
  could in principle leave its bounds, which no limiter can repair. With constrained initial data
  it did not happen (0 bound relaxations in 3,600 stages). Count relaxations at runtime.

### 2.9 What carries over to the sphere

Everything in §2.4–§2.8 that is a conservation statement is algebra on nodal values. It uses:
positive weights `W`; the element summation-by-parts identity; fluxes that are single-valued at
conforming coincident nodes (already true of the conforming code); and the fact that two slave
edges tile their master edge in reference coordinates. None of it uses flat geometry.

Checked in section M of the script on a refined cubed sphere (`ne = 3`, `npt = 4`, element-local
metric, lon/lat vector components, Coriolis on; refined elements in a face interior, at a cube
corner, and across a cube edge; 28 hanging slave edges, 4 with swapped axes and 2 with reversed
direction relative to their master):

| Identity | Value |
|---|---|
| (GD_h), uncorrected → corrected | 5.9e-4 → 7.9e-18 |
| Shallow-water `dM/dt` | 2.8e-17 |
| Shallow-water `dE/dt`, raw → projected products | 4.3e-4 → 1.0e-16 |
| RK4 run, mass drift; energy drift at `dt`, `dt/2`, `dt/4` | ≤ 1.4e-16; 9.5e-12, 3.1e-13, 1.1e-14 |
| Tracer assembly: bounds, mass, `q = 1` | exact, 1.8e-16, 1.3e-15 |

Sphere-specific points that are **not** covered by this:

- **Poles.** The test mesh has no node on a pole. pySEs' existing pole handling is untouched, and
  hanging edges touching a pole node are refused (§2.7).
- **Area.** `Σ W` is not exactly 4π (−3.0e-5 relative at `ne = 3`) and changes when elements are
  refined (to −2.7e-5). "Mass" is defined by the current mesh's quadrature; it is conserved
  between regrids, not across them (Phase 7).
- **Cube edges.** The master's normal component and the slave's can be different reference axes,
  and the edge coordinate can run backwards. Hence separate `fc_master_axis` / `fc_slave_axis`
  and a signed `τ(η)` in `fc_C`. `SphereMesh` in the script is the reference for this topology.
- **3-D energy** is still unaudited (§2.6); nothing about the sphere changes that.

## 3. Code as it stands (verified on `29e10cc`)

| Concern | Where | Fact that matters |
|---|---|---|
| DSS | `pyses/operations_2d/local_assembly.py`: `project_scalar_wrapper` | `f*mass_matrix` → gather at `cols`, add at `rows` → `* mass_matrix_denominator`. `assembly_triple = (data, rows, cols)`; `data` is all ones and is not used on this path. |
| Min/max DSS | same file: `minmax_scalar` | Same triple, scatter-max. Has a `smooth_tau` straight-through surrogate that reuses the triple for sums. |
| Triple construction | `init_assembly_local(vert_redundancy_local)` | From a flat list of `((target e,i,j), (source e,i,j))` coincident pairs. |
| Grid struct | `pyses/operations_2d/horizontal_grid.py`: `init_spectral_element_grid` | Builds the dict; caller supplies `mass_mat` (assembled) and `inv_mass_mat`. `ghost_mask` marks padding. `dims` is a static frozendict with `shape`, `npt`, `num_elem`. |
| Sphere grid assembly | `pyses/mesh_generation/mesh.py`: `metric_terms_to_grid` | Assembles mass by looping over `vert_redundancy_gll`. |
| Plane grid assembly | `pyses/mesh_generation/periodic_plane.py`: `metric_terms_to_grid`, `init_uniform_grid` | Accepts arbitrary node coordinates and Jacobians. Note the deliberate metric pre-swap in `init_uniform_grid`; read its comment before touching vector components on the plane. |
| Element-local metric | `pyses/mesh_generation/element_local_metric.py`: `eval_metric_terms_elem_local` | Takes **lat/lon corners**, converts to unit-sphere Cartesian, then bilinear + normalize. Children built this way are **not** isoparametric (§5, Phase 1). |
| Bilinear map | `mesh.py`: `mesh_to_cart_bilinear(face_position, npt)` | Works on any Cartesian corners, normalized or not. |
| Topology | `mesh.py`: `init_element_corner_vert_redundancy(face_connectivity)`, `init_spectral_grid_redundancy` | `face_connectivity[elem, edge] = (remote_elem, remote_edge, same_direction)`: exactly one neighbour per edge. Cannot express a hanging edge. |
| Conventions | `pyses/mesh_generation/mesh_definitions.py` | Edge and vertex numbering, `FORWARDS`/`BACKWARDS`. Derive every index map from here; do not assume. |
| Strong operators | `pyses/operations_2d/operators.py`: `horizontal_divergence`, `horizontal_gradient`, `horizontal_vorticity` | `horizontal_divergence` forms `u_contra = (1/a)·metdet·physical_to_contravariant(u)`; component 0 is differentiated along axis −2, component 1 along axis −1. |
| Weak operators | same file: `horizontal_weak_divergence`, `horizontal_weak_laplacian`, `horizontal_weak_vector_laplacian` | No boundary terms. No change needed. |
| 3-D projection | `pyses/dynamical_cores/model_state.py`: `project_scalar_3d`, `project_dynamics` | `vmap` of the 2-D projector over the level axis. Tendencies are projected (`time_stepping.py: dynamics_tendency`). |
| Shallow water | `pyses/dynamical_cores/shallow_water_3d/explicit_terms.py` | `−div(d_mass·u)`, `−grad(KE + phi)`, `(f + ζ) k×u` on raw nodal products. |
| Tracer stage | `pyses/tracer_transport/eulerian_spectral.py`: `tracer_euler_step` | Per tracer: `tracer_mass + dt·tend + hypervis_tend` → `clip_and_sum_limiter(..., d_mass_for_limiter)` → `project_tracer_3d`. The limiter relaxes bounds to the element mean (`operations_2d/limiters.py: _relaxed_bounds`). |
| Tracer bounds | `pyses/tracer_transport/eulerian_spectral.py`: `calc_minmax` | Element min/max → `minmax_scalar` over shared nodes → element min/max again. The field given to `minmax_scalar` is element-wise constant. |
| Hyperviscosity | `pyses/operations_2d/tensor_hyperviscosity.py`, `horizontal_grid.py: smooth_tensor`, `dynamical_cores/hyperviscosity.py` | Tensor is computed per node from the metric. `smooth_tensor` uses `project_scalar`. |
| Time step | `pyses/dynamical_cores/time_stepping.py`: `eval_cfl_3d`, `eval_tensor_hypervis_eigenvalue`, `init_timestep_config` | The hyperviscosity eigenvalue is a power iteration through `project_scalar_3d`. |
| AD probes | `tests/fast_tests/ad_tests/probe_utils.py`: `probe_forward_reverse`, `probe_fd_directional` | Use these for every new kernel. |
| Reference impls | `tests/reference_implementations/` | Where slow oracles live. |

## 4. Data structure

`grid["mortar"]` exists only on non-conforming grids. All index triples are `[elem, i, j]` lists of
integer arrays, like `assembly_triple`'s `rows`. `n_s` = constrained local nodes, `n_Γ` = interface
DOFs, `n_c` = local copies of interface DOFs, `n_me` / `n_se` = master / slave edges.

| Field | Shape | Meaning |
|---|---|---|
| `slave_idx` | 3 × `(n_s,)` | Constrained local nodes. |
| `master_idx` | 3 × `(n_s, npt)` | For each, one local copy of each master-edge node (the copy on the master element). |
| `interp_weights` | `(n_s, npt)` | `ℓ_k(τ_q)`. |
| `gamma_idx` | 3 × `(n_Γ,)` | One canonical local copy per interface DOF. |
| `gamma_copy_idx`, `gamma_copy_dof` | 3 × `(n_c,)`, `(n_c,)` | Every unconstrained local copy of an interface DOF, and its index into the Γ vector. |
| `gamma_mass_inv` | `(n_Γ, n_Γ)` | Dense `(M_ΓΓ)⁻¹`. |
| `fc_master_idx`, `fc_master_axis`, `fc_master_sign` | 3 × `(n_me, npt)`, `(n_me,)`, `(n_me,)` | Master edge nodes in order of the master's tangential coordinate; which contravariant component is normal; outward sign. |
| `fc_slave_idx`, `fc_slave_axis`, `fc_slave_sign`, `fc_slave_master` | 3 × `(n_se, npt)`, `(n_se,)`, `(n_se,)`, `(n_se,)` | Same for slave edges, plus the index of each slave's master edge. |
| `fc_C` | `(n_se, npt, npt)` | Mixed mass matrix, orientation and `|dτ/dη|` included. |
| `fc_A1_minus_w` | `(npt, npt)` | `A1 − diag(w)`. |
| `minmax_triple` | like `assembly_triple` | All geometric coincidences (constrained nodes included) plus node-`q` ↔ node-`q` pairs across each hanging edge, both directions. |
| `ta_edge_gamma` | `(n_me, npt)` | For each master edge, the indices of its `npt` unknowns in the Γ vector (endpoints first and last). Interior Bernstein coefficients reuse the slots of the interior master nodes. |
| `ta_node_idx` | 3 × `(n_me, 3·npt − 2)` | Local nodes whose value depends on that edge's unknowns: the master's interior edge nodes and every node of both slave edges. |
| `ta_weights` | `(n_me, 3·npt − 2, npt)` | `β_j(s)` at each of those nodes. Non-negative; rows sum to 1. |
| `ta_dependent_mask` | grid-shaped | 1 on every node listed in `ta_node_idx`, 0 elsewhere. |
| `ta_bern_from_nodal` | `(npt, npt)` | `R⁻¹` for one edge: nodal edge values → Bernstein coefficients. |

On a mortar grid also redefine:

- `assembly_triple`: coincidences among **unconstrained** nodes only.
- `mass_matrix_denominator`: `1 / M_gg` on unconstrained copies of non-interface DOFs; **0** on
  interface copies and on constrained nodes.

`gamma_mass_inv` is dense. That is acceptable to a few thousand interface DOFs. Past that there
are two replacements: fixed-count Jacobi-preconditioned CG on `M_ΓΓ` (diagonally scaled condition
number ≈ 1.2, so a dozen or so iterations should reach roundoff; not tested), or the lumped
operator of §2.4. Do not build either now.

### Projection algorithm (2-D; 3-D comes from the existing `vmap`)

```
r = f * mass_matrix
r = index_add(r, master_idx, interp_weights * r[slave_idx][:, None])     # Sᵀ: slave → master
r = r with r[slave_idx] zeroed                                          # multiply by a 0/1 mask
r = r + scatter-add of coincident unconstrained copies                   # existing triple
y = r * mass_matrix_denominator                                          # 0 on Γ copies and slaves
yΓ = gamma_mass_inv @ r[gamma_idx]
y = index_add(y, gamma_copy_idx, yΓ[gamma_copy_dof])
y = index_add(y, slave_idx, sum_k interp_weights * y[master_idx])        # S: master → slave
```

## 5. Phases

### Phase 0 — land the oracle

- Copy `mortar_reference.py` to `tests/reference_implementations/mortar_reference.py`.
- Add `tests/fast_tests/operations_2d_tests/test_mortar_reference.py` (NumPy only, backend-independent)
  asserting the reference's own identities on its five meshes.

**Gate 0.** Projector identities, corrected (GD_h), `dM/dt`, and projected-product `dE/dt` all
≤ 1e-12 relative on every mesh. Tracer assembly (section K of the script): bounds, mass and
`q = 1` ≤ 1e-12 over its random trials. Uncorrected (GD_h) > 1e-6 on every refined mesh (guards against a
test that passes vacuously).

### Phase 1 — refined meshes

New module `pyses/mesh_generation/refinement.py`, pure NumPy.

1. `init_quadtree_leaves(base_corner_positions, base_face_connectivity, levels)`:
   `levels[root]` is an integer array on a `2^L × 2^L` grid per root (or a per-root scalar for a
   first version). Enforce or assert edge 2:1 balance, across root boundaries as well.
2. Leaf corners: evaluate the **root's un-normalized bilinear map** at the sub-square corners
   (`eval_bilinear_mapping` in `bilinear_utils.py`). Do not round-trip through lat/lon.
3. Add `eval_metric_terms_elem_local_cart(cart_corners, npt)` in `element_local_metric.py`:
   the body of `eval_metric_terms_elem_local` from `mesh_to_cart_bilinear` onward, taking
   Cartesian corners that are **not** re-normalized. The existing function stays as is.
4. Edge classification by exact integer intervals on each root edge: conforming, master, or slave.
   Map intervals across root boundaries with `face_connectivity`'s direction flag.
5. Outputs: leaf corner array; coincidence list among unconstrained nodes (flat, in the existing
   `vert_redundancy` flat format); full coincidence list including constrained nodes; hanging-edge
   list `(master_elem, master_edge, slave_elem, slave_edge, tau0, tau1)`.
6. `init_mortar_tables(...)`: build every array in §4. `M_ΓΓ` is accumulated from the slave rows:
   `M[g_k, g_l] += W_q · a_k · a_l` per constrained node, plus the regular copies on the diagonal.
7. Grid constructors in `pyses/grids.py`: `init_refined_periodic_plane(...)` and
   `init_refined_cubed_sphere(...)`. The plane constructor must accept a smooth analytic warp of
   the node positions (as the reference does) so that curved-edge behaviour is testable on the plane.
8. Refuse hanging edges touching a pole node (§2.7). Refuse sharding/MPI.
9. Use `SphereMesh` in the script as the oracle for sphere topology: which edges hang, the master's and slave's axes and signs, and `τ` along the master's chord.

**Gate 1.**
- Plane: `Σ mass_matrix` equals the domain area to 1e-13.
- Every slave node's physical position equals the master's map at `τ_q` to 1e-12 relative to
  element size, plane and sphere. (With normalized child corners this fails at 2.5e-5 for `ne=30`.)
- Coincident unconstrained nodes agree in position to 1e-12.
- Edge-balance violation and pole-touching patterns raise.
- On the reference's five patterns, `n_Γ` matches the reference (12, 16, 24, 48 for its refined meshes).

### Phase 2 — mortar assembly

1. In `project_scalar_wrapper`, add the static branch and the algorithm of §4. Leave the
   conforming branch byte-identical.
2. `project_scalar_sparse`: build the explicit sparse `P_h` for tests only.
3. `minmax_scalar`: on mortar grids use `minmax_triple`. Document that the mortar path is valid
   only for element-wise constant inputs, which is all `calc_minmax` gives it.
4. `metric_terms_to_grid` (both): produce the redefined `mass_matrix_denominator`.
5. Check every other reader of `mass_matrix_denominator` and `assembly_triple`
   (`pyses/mpi/global_assembly.py`, sharding helpers) is unreachable on a mortar grid.

**Gate 2.** On the five reference patterns, warped plane, all three backends:
- pySEs `project_scalar` equals the reference's dense `P` applied to the same field, ≤ 1e-12.
- Idempotent, W-self-adjoint, `P 1 = 1`, mass-preserving, ≤ 1e-12.
- Conforming grids: all existing tests pass, and `project_scalar` output is bit-identical to `ad-hardening`.
- `probe_forward_reverse` and `probe_fd_directional` pass on the mortar projector (it is linear, so
  the forward/reverse identity must hold to roundoff).

### Phase 3 — flux correction

1. New function `mortar_flux_correction(u_contra, grid)` in `operators.py`, implementing §2.5
   with gathers, small `einsum`s and `index_add`. Input is the `u_contra` already formed inside
   `horizontal_divergence` (it carries the `1/a` factor, which is correct).
2. `horizontal_divergence`: static branch adds `mortar_flux_correction(...) / grid["mass_matrix"]`.
3. Do not touch the weak operators, `horizontal_gradient` or `horizontal_vorticity`.

**Gate 3.** Warped plane, five patterns, random data, all backends:
- (GD_h) ≤ 1e-12 relative with `f = project_scalar(random)`, `u` projected componentwise.
- (GD_h) ≤ 1e-12 with `u` a raw nodal product of projected fields.
- `⟨1, div u⟩_W` ≤ 1e-13 relative.
- pySEs divergence equals the reference's `div(u, correct=True)` ≤ 1e-11.
- Smooth-field accuracy: the corrected divergence converges at order ≥ 2 in max norm at
  hanging-edge nodes (expected `d − 1`; §2.5) and at the conforming rate elsewhere.
- Sphere, the refinement pattern of the script's section M (face interior, cube corner, across a cube edge): (GD_h) and `⟨1, div u⟩_W` ≤ 1e-11, and agreement with `SphereMesh` ≤ 1e-10.
- AD probes pass on the corrected divergence.

### Phase 4 — shallow water

1. In `shallow_water_3d/explicit_terms.py`, behind the static mortar check, implement §2.6:
   project `d_mass·u` and `KE + phi`; write the vorticity term as `((f + ζ)/d_mass) k×F`.
   The tracer-consistency flux must be the same projected `F`.
2. Refined-plane and refined-sphere test cases built on the existing Williamson and Galewsky
   initial conditions (`pyses/analytic_initialization/`).

**Gate 4.** Hyperviscosity off unless stated.
- Instantaneous relative `dE/dt` ≤ 1e-12 and `dM/dt` ≤ 1e-13 for a random constrained state.
- Time integration: mass drift at roundoff; energy drift falls at the integrator's order when `dt`
  is halved (the reference shows ≈ dt⁵ with RK4: 7e-11, 2e-12, 5e-14).
- Williamson TC2 with one refined patch: error norms no worse than 1.5× the uniform coarse run,
  and no feature in the error field aligned with the interface above that level.
- TC5 and Galewsky with hyperviscosity on: stable to day 6 at the fine-mesh time step; compare
  against uniform coarse and uniform fine and report.

### Phase 5 — 3-D dynamics and tracers

1. Run CAM-SE and HOMME models on a refined sphere with **no** changes beyond Phases 1–3 first.
   Mass and tracer mass must already be exact.
2. Hyperviscosity: confirm `smooth_tensor` and `eval_tensor_hypervis_eigenvalue` run through the
   mortar projector, and that `eval_cfl_3d` reports the fine-mesh limit.
3. Tracers (§2.8). New function `assemble_tracer_fct(q_star, d_mass_star, lo_e, hi_e, d_mass_new, grid, dims)`
   in `pyses/tracer_transport/`, returning tracer mass. In `tracer_euler_step`, behind the static
   mortar check, replace `project_tracer_3d(tracer_out, ...)` with it, passing
   `q_star = tracer_out / d_mass_for_limiter`. Work in local arrays plus Γ-vectors:
   - `restrict⁺(v)`: zero `v` on `ta_dependent_mask`; add `einsum(ta_weights, v[ta_node_idx])` at
     the edge unknowns; then the ordinary coincident-copy sum. `prolong⁺(b)`: write
     `einsum(ta_weights, b[edge unknowns])` to `ta_node_idx`.
   - `D`, `b_L` from `restrict⁺`; nodal iteration with the Phase 2 restrict/prolong; per-edge
     `M_e = einsum(ω[ta_node_idx], ta_weights, ta_weights)`; fluxes, `P`, `Q`, `R`, `α` per edge
     with scatter-adds into Γ-vectors through `ta_edge_gamma`.
   - Bounds: `calc_minmax` through `minmax_triple`, relaxed with the element min/max of `q_star`.
   - Guard every division inside `where` (repo idiom). `K` is a static integer, default 8.
   - Confirm that `P_h(d_mass_for_limiter)` equals the mass the next stage divides by; if the
     code obtains it another way, the `q = 1` gate will show it.
   - Any hyperviscosity applied to tracers must be added **before** the limiter, as now.
   - Pass initial tracer fields through `assemble_tracer_fct` once at initialization.
   - Add a diagnostic count of limiter bound relaxations.
4. Energy audit (stretch): list every nodal product that is differentiated or paired with a
   projected tendency in `cam_se/explicit_terms*.py` and `homme/explicit_terms.py`, and propose
   where §2.6-style projections would be needed. Report; do not implement without sign-off.

**Gate 5.**
- Dry mass and tracer mass drift at roundoff over 100 steps, moist baroclinic wave, refined patch on the jet.
- Constant mixing ratio `q = 1` stays 1 to 1e-12 (tracer–continuity consistency).
- Baroclinic wave to day 9: no interface-aligned noise in surface pressure or 850 hPa vorticity
  above the uniform-coarse difference from uniform-fine.
- Tracer assembly equals the reference's `TracerAssembly.assemble` ≤ 1e-11 on the reference patterns (warped plane, random data), all backends.
- Tracer bounds: over the baroclinic-wave run every tracer stays within its limiter bounds to 1e-12 at every node, hanging edges included.
- A smooth continuous tracer is unchanged by one assembly to 1e-8 (`K = 8`).
- Planar transport test of §2.8 reproduced: flux-corrected error between the `P_h` and unrefined errors for all three fields, min q ≥ −1e-12.
- Reported, not gated: number of limiter bound relaxations; mean `α`; total-energy tendency with and without the stretch audit.

### Phase 6 — differentiation

- `probe_forward_reverse` on one full coupled step on a refined grid, CAM-SE and HOMME, JAX and torch.
- One reverse-mode trajectory test modelled on `test_cam_se_trajectory_reverse`.
- Confirm no mortar table receives a gradient (wrap them in `_be.stop_gradient` at construction if
  any path would differentiate with respect to the grid).

**Gate 6.** Forward/reverse dot-product identity at the tolerances the existing step tests use.

### Phase 7 — run-time adaptivity (design only; do not implement)

- **Fixed capacity.** `dims` is static, so changing the element count recompiles. Allocate
  `N_max` elements with `ghost_mask = 0` on unused slots, and pad every mortar table to a fixed
  capacity (zero weights, identity in `gamma_mass_inv`). Pass `grid` as a traced argument.
- **Regrid on the host** between jitted segments, at a fixed cadence.
- **Transfers.** Refinement: evaluate the parent polynomial at child nodes. Coarsening:
  W-weighted least squares onto the parent's polynomial space, then `P_h`.
- **Neither is bound-preserving.** Evaluating a parent cubic at child nodes can overshoot for the same reason `P_h` does. Tracer transfers need the Bernstein treatment of §2.8 or a limiter; not designed.
- **Neither is conservative on the sphere.** GLL quadrature of `J·f` differs between a parent and
  its children because `J` is not polynomial: 2e-7 relative per refined element at `ne=30` for
  rough data in the reference. On planar meshes with polynomial maps the defect is exactly zero,
  so **plane tests cannot detect this**. A mass fix is required and must be designed with the
  dry-mass / tracer-mass consistency in mind.
- The refinement indicator is discrete: `stop_gradient` on it; gradients flow through fixed-mesh segments.
- Surface geopotential on new children is an open science question (interpolate vs re-sample).

## 6. Risks

| ID | Risk | Evidence | Handling |
|---|---|---|---|
| R1 | Tracer bounds at hanging edges. | `P_h` alone: −0.17. With §2.8: 0 in random trials and in transport. | §2.8 in Phase 5, gated. Residual: element means leaving bounds through the edge flux (not observed; counted at runtime). |
| R2 | 3-D energy conserved only to truncation at the interface until the Phase 5 audit is acted on. | §2.6 table. | Report tendencies; watch for interface-localized growth. |
| R3 | Total vorticity / PV not conserved at roundoff: no tangential-trace correction for the curl. | Earlier planar prototype: 2.7e-12 drift vs 4e-18 conforming. | Out of scope; record the drift. |
| R4 | Dense `gamma_mass_inv` and the Γ gather are global. | — | Blocks sharding/MPI. Revisit after everything else passes: fixed-count CG, or the lumped operator (conservative, less accurate at the interface; §2.4). |
| R5 | Wave reflection and grid imprinting at 2:1 interfaces. | Not tested. | Gates 4 and 5 look for it explicitly. |
| R6 | Lat/lon vector components near poles. | §2.7. | Refused in Phase 1. |
| R8 | The tracer limiter is stricter than necessary (Bernstein-coefficient bounds), costing accuracy when features cross a hanging edge. | §2.8 table: roughly half of the refinement gain kept for a resolved bell, a quarter for a marginal one, in an interface-dominated test. | Accept for now. Refinement criteria should keep sharp features inside refined regions. |
| R9 | Zalesak's min/max add kinks to reverse-mode gradients. | Same class as the existing limiter. | Exact by default; a straight-through surrogate in the style of `docs/limiter_surrogate.md` is future work. |
| R7 | The flux correction is only second-order accurate pointwise at hanging-edge nodes. | §2.5 table: 8× the unrefined divergence error at `ne = 7`, order ≈ 2.2 against 3.0. Solution error unaffected in a short steady run. | Inherent to exact nodal conservation. Watch for interface imprint in long runs (Gates 4 and 5). |

## 7. Not in scope

p-refinement or mixed `npt`; more than one level of difference across an edge; Islet
semi-Lagrangian transport; local time stepping; sharding and MPI; any change to conforming numerics.

## 8. Reporting

After each phase, write `docs/mortar_amr_progress.md` (append): phase, commit, each gate criterion
with the measured number next to its tolerance, backends run, anything skipped and why, and any
deviation from this document with the reason. A criterion without a measured number is not passed.

## 9. Reference output to reproduce

From `python mortar_reference.py`, relative values:

| Mesh (`npt=4` unless noted) | `n_Γ` | (GD_h) uncorrected | (GD_h) corrected | `dE/dt` raw, corrected | `dE/dt` projected |
|---|---|---|---|---|---|
| one refined element | 12 | 2.1e-3 | 8.0e-18 | 3.2e-5 | 2.0e-16 |
| one refined element, `npt=5` | 16 | 2.1e-4 | 3.4e-17 | 4.1e-4 | 2.3e-16 |
| L-shaped patch | 24 | 2.0e-5 | 9.7e-18 | 1.7e-4 | 3.2e-17 |
| two levels | 48 | 5.5e-4 | 7.8e-18 | 1.1e-3 | 2.6e-16 |

Exact values depend on the random seed; orders of magnitude should not.

The tracer transport table of §2.8 comes from `python mortar_reference.py --transport` (about 15 s).
The sphere identities of §2.9 are section M of the default run; the accuracy tables of §2.5 come from `--sphere` (about two minutes).
