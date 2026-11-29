# Hardening automatic differentiation of the pySEs forward step

Status: strategy adopted; work tracked incrementally on the `ad-hardening` branch.

## 1. Goal

Make the full coupled forward step (`advance_coupling_step` in
`pyses/dynamical_cores/run_dycore.py`) reliably differentiable in both forward
(JVP) and reverse (VJP) mode on the JAX and torch backends, with

1. a stress-test harness that *measures* differentiability before we change any
   numerics,
2. targeted remediation of the operations that break or degrade gradients,
   including approximation-of-identity smoothing where (and only where) it is
   warranted, and
3. a backend-level implicit-differentiation feature (`custom_root` /
   fixed-point differentiation in the style of Blondel et al. 2022,
   arXiv:2105.15183) implemented natively for JAX **and** torch, with the HOMME
   DIRK Newton solve as its first consumer.

The default forward model must remain bitwise unchanged. Everything gradient-
motivated (smoothing temperatures, surrogate derivatives, implicit adjoints) is
opt-in via configuration so that existing science results are untouched.

## 2. Where we start (audit results, 2026-07-19)

### 2.1 There is no AD usage or testing today

- No `jax.grad/jvp/vjp`, no `torch.autograd` use, no `custom_vjp/custom_jvp`,
  no `stop_gradient`, and no gradient test anywhere in `pyses/` or `tests/`.
  AD is a stated goal (README, `pyproject.toml`) with no design doc.
- The backend layer (`pyses/_config.py`: `Backend` protocol + `NumpyBackend`,
  `JaxBackend`, `TorchBackend`) exposes `jit/vmap/scan/shard_map/index_*` but
  no differentiation interface at all.
- The code is already written *defensively* for reverse mode in places: the
  guard-the-denominator-inside-`where` idiom appears with explicit
  "poisons reverse-mode AD" comments in `operations_2d/limiters.py:75,157`,
  `dynamical_cores/hyperviscosity.py:566`, and
  `homme/implicit_terms.py:223-227`; the torch `halo_exchange` shim was built
  on `torch.distributed.nn.functional` specifically so DSS has a correct
  autograd adjoint (`_config.py:1196`). The conventions exist; nothing
  exercises them.
- Every iteration in the hot path is a **fixed-count** `scan` or unrolled loop
  (deliberately: `implicit_terms.py:262-264` defers a tolerance early-exit
  because `lax.while_loop` breaks reverse mode). So the step is *mechanically*
  differentiable end to end today; the open questions are NaN safety, gradient
  quality at kinks/discrete choices, and tape cost.

### 2.2 Hazard inventory of one forward step (ranked)

**Tier 1 — Zerroukat vertical remap** (`dynamical_cores/vertical_remap.py`,
runs for dynamics *and* tracers every subcycle). The densest hazard cluster:

- Cell search is an integer op: `idxs = clip(sum(below) - 1, ...)` at
  `vertical_remap.py:70-71` followed by data-dependent
  `take_along_axis` gathers (`:75-76`, `:274-278`). Zero gradient a.e. with
  respect to the interface pressures that decide the containing cell;
  discontinuous output when a reference interface crosses a model interface.
- Unguarded divisions by layer thickness: `:78` (`zgam`), `:85`
  (`h = 1/zhdp`), `:121` (Thomas pivot; the sequential recurrence spreads one
  bad pivot's NaN across the whole column's gradient).
- The monotonicity filter (`:135-268`) is ~40 data-dependent
  `where/abs/min/max/clip` selects assembling integer filter codes and
  piecewise parabola coefficients — step functions with zero or kinked
  gradients on the remapped fields.

**Tier 2 — tracer limiter chain** (every tracer Euler substep):
`clip_and_sum_limiter` clip-and-redistribute masks
(`operations_2d/limiters.py:47-79`), element bounds via `jnp.min/max`
reductions (`tracer_transport/eulerian_spectral.py:93-94`) and the scatter-MAX
minmax DSS (`operations_2d/local_assembly.py:245-246`). Piecewise-smooth;
zero gradient in saturated cells; nondifferentiable at ties.

**Tier 3 — thermodynamics smoothness boundary** (HOMME + CAM-SE tendencies):
fractional-power Exner functions, `log(exner)`, and pervasive division by
`d_mass` / `d_phi` / pressure (e.g. `homme/thermodynamics.py:73-77`,
`cam_se/explicit_terms.py:338-357`). Smooth on the physical interior but
NaN-under-differentiation at zero/negative thickness or pressure — these
matter because *perturbed* states in JVP/VJP stress tests and optimization
loops will visit the boundary.

**Tier 4 — HEVI implicit solve** (`homme/implicit_terms.py`, non-hydrostatic
`RK3_5STAGE_HEVI` only): fixed 5-sweep Newton `scan` (`:341-344`) with a
backtracking line search full of `where`/`min` switches (`:202-242`), an
analytic tridiagonal Jacobian (`calc_dirk_jacobian`, `:33`), and a Thomas
solve (`:106`). Differentiable today by unrolling the whole Newton tape.

**Tier 5 — deep-atmosphere geometry**: `phi_to_z`
(`dynamical_cores/utils_3d.py:177`) has the sqrt-at-zero /
`(b - sqrt(...))`-denominator trap.

Not hazards: the DSS projection itself (linear scatter-add), the spectral
operators (static metric constants), sponge/hyperviscosity linear algebra,
and initialization-only bisection loops (host-side, outside the jitted step).

## 3. Remediation taxonomy and decision rules

Classify every finding from the stress harness into one of four categories.
The category, not intuition, decides the fix. "Smoothing" is the *last*
resort, not the first.

**A. Latent NaN bugs (fix unconditionally, exact).** Unguarded divides,
`log`/`pow` of possibly-nonpositive arguments, `sqrt` at zero, where the
*primal* is fine but a cotangent/tangent becomes NaN or Inf. Remedy: the
existing safe-divide idiom (`where`-guard the operand, not the result) and
argument clamping with `stop_gradient`-free floors. These change no bits of
the forward model for physical states and need no flags. Tier 1 divides and
Tier 3 boundary guards are all category A.

**B. Piecewise-smooth kinks (leave exact by default).** `min/max/abs/clip`
where a subgradient is well defined and correct a.e. — limiter saturation,
line-search switches. AD frameworks return a valid element of the
subdifferential; for step-scale time integration that is usually fine.
Remediate only if Phase-1 evidence shows optimization-relevant gradient noise,
and then via category D machinery.

**C. Zero-gradient / discontinuous discrete choices.** Integer search +
gather (remap cell location), integer filter codes, scatter-max bound
selection. Two remedies, in order of preference:

1. **Freeze the discrete choice** (`stop_gradient` on the index/mask): primal
   is bitwise exact; the gradient treats the cell assignment / filter branch
   as locally constant — correct a.e., the standard treatment in
   differentiable semi-Lagrangian schemes. Cheap, safe, first thing to try.
2. **Surrogate-derivative ("straight-through") smoothing**: keep the exact
   primal, but define the derivative via a smoothed surrogate through
   `custom_jvp/custom_vjp` — e.g. the remap search becomes
   `sum(sigmoid((pi_ref - pi_model)/tau))` *on the tangent path only*, giving
   the gradient a sensitivity to interface motion that the frozen-index rule
   discards. Use when experiments show the frozen-choice gradient is too
   blind (e.g. optimizing quantities that move mass across many levels).

**D. True primal smoothing (opt-in only).** Replacing hard `where/min/max`
with sigmoid/softmax/log-sum-exp *in the forward model itself*. This changes
the physics (and can break the limiter's exact mass conservation and
monotonicity guarantees), so it is only ever enabled by an explicit
configuration (`ad_smoothing` config dict carrying temperatures, default
off), and every smoothed op must ship with (i) a bound on forward deviation
vs. the exact op as tau -> 0 and (ii) a conservation check where applicable
(softmax redistribution weights preserve the mass sum by construction; verify
in tests).

Shared infrastructure for C/D: a small library of smoothed primitives
(`soft_where`, `soft_clip`, `soft_min/soft_max` (LSE), `soft_sign`,
`smooth_cell_weights` for the searchsorted-equivalent), dispatched per
backend like `index_add` is today, plus straight-through wrappers built on the
new backend `custom_vjp` shim.

## 4. Implicit differentiation as a backend feature

### 4.1 Design (following Blondel et al. 2022)

Add to the `Backend` protocol a pair of primitives (implemented in
increment 5; full contract in `pyses/implicit_diff.py`):

```python
def root_solve(self, residual_fn, solver_fn, x0, theta,
               linear_solve=None, maxiter=50):
    """x* with F(x*, theta) = 0; differentiated via the implicit function
    theorem instead of through solver_fn's iterations. x is a single
    array; theta an arbitrary pytree of arrays."""

def fixed_point_solve(self, T, solver_fn, x0, theta, ...):
    # sugar: F(x, th) = T(x, th) - x
```

Semantics: the primal runs `solver_fn` (opaque to AD); derivatives come from
`-∂₁F(x*, θ) J = ∂₂F(x*, θ)`:

- JVP: solve `A (Jv) = B v` with `A = -∂₁F`, `B = ∂₂F` (products via `jax.jvp`
  / `torch.func.jvp` of the *residual*, never materializing Jacobians).
- VJP: solve `Aᵀ u = v`, return `uᵀ B` via one `vjp` of the residual.

`linear_solve(matvec, rhs, x_star, theta, transpose)` is caller-supplied so
structured solvers (the tridiagonal Thomas solve, rebuilt from
`x_star`/`theta`) can replace the default; the fallback is a fixed-iteration
matrix-free CG on the normal equations (`implicit_diff.cg_normal_equations`),
jit-safe and backend-neutral.

Per backend:

- **JAX**: a `jax.custom_jvp`/`custom_vjp`-wrapped function (equivalently
  `lax.custom_root`); residual derivatives via `jax.jvp`/`jax.vjp`.
- **torch**: the repo's first `torch.autograd.Function`, written with
  `setup_context` so it composes with `torch.func.vmap/jvp/vjp` (the torch
  backend's `vmap` is real `torch.func.vmap`, so this matters); `backward`
  solves the transposed system, and a `jvp` staticmethod provides forward
  mode. This is also where torch gains the most: torch's `scan` shim is a
  Python unroll, so differentiating *through* the Newton loop is exactly the
  regime the paper shows is dominated by implicit differentiation in both
  memory and error (their Fig. 3: implicit-diff Jacobian error tracks the
  iterate error bound; unrolling is strictly worse).
- **numpy**: runs the solver, raises on differentiation (the harness uses
  numpy only as the finite-difference oracle).

The implementation lives with its peers: protocol declaration in
`pyses/_config.py` beside `scan`, per-backend bodies in each backend class;
the reusable IFT math (residual-JVP/VJP plumbing, CG fallback) in a new
`pyses/implicit_diff.py` so the three backend methods stay thin.

### 4.2 First consumer: the DIRK Newton solve

`calc_implicit_update` (`homme/implicit_terms.py:247`) is the textbook target:

- residual: the `w`/`phi` compatibility residual already formed at
  `:306-317`;
- `A` is exactly the analytic tridiagonal Jacobian `calc_dirk_jacobian`
  (`:33`) the solver already builds every sweep;
- the linear solve is the existing `solve_strict_diag_dominant_tridiag`
  (`:106`); its adjoint is the same Thomas solve with the `jacL`/`jacU` bands
  swapped — no new numerics.

Payoff: reverse mode stops taping 5 Newton sweeps + line search per step
(the line-search `where` switches drop out of the adjoint entirely, removing
a whole cluster of Tier-4 kinks); gradients become exact at the solver's
converged point rather than "gradient of an approximate solver"; and the
deferred tolerance-based early exit (`:262-264`) becomes legal, because a
`while_loop` under `root_solve` no longer needs to be reverse-differentiated.
Rollout was flag-gated (`use_implicit_diff`, default off) with an equivalence
test against differentiate-through-unrolled on well-converged states, using
the paper's Theorem-1 bound (Jacobian error is O(iterate error)) to set
tolerances. Implicit differentiation is now the default
(`use_implicit_diff=True`); pass `False` to differentiate through the
unrolled sweeps.

Later candidates once the primitive exists: the remap Thomas solve (linear
custom-transpose VJP, cheap tape win), and — if gradients through
initialization are ever needed — the host-side bisection height inversion in
`initialization.py`.

## 5. Stress-test harness (built before any numerics change)

New suite `tests/fast_tests/ad_tests/` (auto-collected by the existing
`run_test_matrix.py` configs and CI workflows), selected like every other
suite by `PYSES_BACKEND` with a capability skip-guard (numpy runs only the
finite-difference oracles and the not-implemented contract).

Backend prerequisite: minimal AD shims on the protocol — `grad`, `jvp`,
`vjp`, `stop_gradient`, and `checkpoint`/remat (JAX: the obvious bindings;
torch: `torch.func` + `detach` + `torch.utils.checkpoint`) — so tests are
written once against `_be`.

Three layers, all float64:

1. **Kernel probes.** For each subsystem in the audit table (remap, limiter +
   minmax DSS, thermodynamics, tendencies, hyperviscosity, DIRK solve,
   projection, deep-atmosphere geometry): seed with cached fixture states plus
   adversarial perturbations (near-zero layer thickness, saturated limiter
   cells, interface-crossing remap states, degenerate ties), then assert
   (a) JVP and VJP are finite, (b) forward/reverse agree
   (`⟨v, Jw⟩ = ⟨Jᵀv, w⟩` dot-product test), (c) AD matches central finite
   differences away from known kinks, with a step-size sweep to localize
   disagreements onto the hazard inventory. Known category-B/C sites start as
   `xfail(strict=True)` entries — the inventory becomes executable.
2. **Single-step integration.** JVP and VJP of `advance_coupling_step` w.r.t.
   initial state and physics parameters for each dycore configuration in the
   fixture matrix (hydrostatic/NH, HOMME/CAM-SE, tracers on/off, remap
   on/off, diffusion on/off) — the config flags double as the bisection tool
   for localizing any NaN to a subsystem. `jax.debug_nans` / torch anomaly
   mode in the failure path.
3. **Short-trajectory tests.** N-step rollout under `scan` (bypassing the
   host-side NaN-assert generator loop in `run_dycore.py:357-380`), reverse
   mode with the new `checkpoint` shim, watching for tape memory and gradient
   blowup — this is what data assimilation will actually run.

## 6. Incremental plan on `ad-hardening`

Each increment is a self-contained commit (or small stack) that keeps all
three backends' existing suites green; gradient tests land with the increment
that makes them pass (or as strict xfails documenting a known hazard).

1. **This document.**
2. **Backend AD shims** (`grad/jvp/vjp/stop_gradient/checkpoint`) + smoke
   tests on toy functions per backend.
3. **Harness layer 1** (kernel probes seeded from the audit) — expected to
   *fail/xfail* on Tier-1 divides and discrete ops; this pins the baseline.
4. **Category-A fixes**, scoped by the increment-3 measurements: the one
   proven bite is the `d_phi` divide in `homme/thermodynamics.py`
   (`eval_pressure_exner_nonhydrostatic`), guarded with the safe-divide
   idiom — its xfail flips to a pass. The suspected remap divides
   (`vertical_remap.py:78,85,121`) measured safe (finite gradients even at
   1e-12 layer thickness) and the `phi_to_z` sqrt discriminant only
   vanishes at z ≈ a/3, far outside the atmosphere — both stay untouched,
   with the layer-1 probes standing as sentinels. Bitwise-identical
   forward model for physical states (asserted by existing suites).
5. **Implicit-diff primitive**: `root_solve`/`fixed_point_solve` +
   `pyses/implicit_diff.py`, validated on toys (ridge regression as in the
   paper; a batched tridiagonal root problem mirroring the DIRK structure)
   on jax and torch, forward and reverse.
6. **DIRK adoption** behind `use_implicit_diff`, with
   unrolled-vs-implicit gradient equivalence tests and a tape-memory check.
7. **Discrete-choice remediation** (category C), as landed: the frozen
   integer search is the *documented default policy* (positively tested,
   no longer an xfail), and `zerroukat_remap` gains an opt-in
   `smooth_search_tau` — a straight-through surrogate
   (`pyses/smoothing.py`) that keeps the exact primal but blends the
   neighboring cells' reconstructions within `tau` of a model interface.
   Because the cumulative integral is continuous at crossings, the
   surrogate recovers the slope across a crossing. Remeasured after
   `c723470` on the crossing column of `test_kernel_gradients.py` (filtered
   remap; the base point sits on two exact interface ties, with a third
   crossing δ = 1e-9 Pa away): the slope an optimizer moving by more than δ
   sees — central FD of the exact primal at h = 1e-4 Pa — is −2800.05; the
   surrogate gives −2800.0000 for τ from 1e-4 to 1 Pa, within 2e-5 of it
   (1.4e-6 at τ = 1e-4 Pa), while the frozen derivative reads −1400.0 (right
   sign, half the magnitude). At any width τ the surrogate tracks the
   central FD at step h ≈ τ (−7704 vs −7702 at 1e-10 Pa, −3289 vs −3290 at
   1e-8, −2804.90002 vs −2804.90005 at 1e-6): it mollifies at its own width,
   so agreement with FD at h = τ holds by construction and is not a check;
   compare with FD at the intended optimizer step instead. (The earlier
   record here, −5252.450 vs FD −5252.450 at 7e-9 relative with the frozen
   derivative at +700, predates `c723470` and was a comparison of that
   kind.) Too wide a τ biases the slope (−2796 at 10 Pa, −3509 at 100 Pa,
   against 100 Pa layers). Away from crossings the correction vanishes and
   surrogate tangents equal exact ones. The min/max bound
   extraction stays on the frozen/subgradient policy (ties measured
   consistent with FD on both backends).
8. **Limiter surrogate derivative** — landed as a straight-through
   surrogate (category C), not primal smoothing (category D); default off.
   Opt in with `init_timestep_config(..., limiter_tau=...)` (mixing-ratio
   units; optional `limiter_tau_A`), stored as
   `timestep_config["tracer_advection"]["ad_smoothing"]`; absent, every code
   path and compiled program is the old one. The value stays the exact
   limiter's (one rounding); the derivative is a surrogate's:
   - *clip and redistribution switches* (`clip_and_sum_limiter`,
     `full_limiter`, `smooth_tau`), v2.1, built entirely from softplus
     (`sp_tau(x) = tau log(1 + exp(x / tau))`, slope in (0, 1)): clip
     `q1 = q - sp(q - qmax) + sp(qmin - q)`; redistribution direction split
     exactly into channels `A = sp(A) - sp(-A)`; receiver rooms
     `sp(qmax - q1)`, `sp(q1 - qmin)` (floored, so plateaus divide by
     ~ tau ln2 sum(c), not by roundoff); no guard. Every piece is monotone
     with slope in [0, 1], so the tangent is non-expansive and mass is
     conserved exactly. Full derivation: `docs/limiter_surrogate.md`.
     *Anti-pattern (v1):* the clip was written `sigmoid((q - qmax)/tau) *
     (q - qmax)` — mask times value is a swish, slope in [-0.10, 1.10] —
     and the tangent grew ~1.1x per application: 3e16 after 200 steps on a
     plateau. *v2* fixed the swish but kept exact rooms with a soft guard
     `A / (D + eps_D)`; on plateaus `D ~ eps_D` and the softplus leak in
     `A+-` was divided by ~0 (14% tangent mass error, wrong-sign responses).
   - *bound ties* (`calc_minmax`, `minmax_scalar`, `smooth_tau`): the element
     min/max, the DSS min/max over shared nodes, and the final min/max over
     the element's nodes take a softmax-weighted mean on the tangent path
     (`pyses.smoothing.soft_reduce_max/min`). After the exact DSS reduction
     every copy of a node holds the same extremum, so the DSS softmax is a
     ratio of two plain assembly sums — on both the unsharded and the
     `shard_map` path. Written in shifted form, `m + sum(w (x - m)) / sum(w)`:
     the unshifted `sum(w x) / sum(w)` carries tie roundoff amplified by
     `1/tau` into the derivative (measured 3e-8 forward/reverse mismatch).

   *Where the eps-instability lived* (moist step fixture, 1-ulp input
   perturbation, relative change of J·v): exact 8e-2 (water vapour),
   1e-5 (wind); limiter removed 1e-14; clip/redistribution surrogate alone
   8e-2 (no change); exact clip with no derivative through the bounds 1e-13.
   The bounds tie *by construction* — an element extremum on a shared node
   is the same value in both elements, interior nodes hold the element's own
   extremum — and the exact derivative splits over whichever set is tied,
   which a 1-ulp change reshuffles. Plateaus (`qmax - qmin` ~ roundoff, e.g.
   the dry-air species, q = 1) are the extreme case, not the only one.

   *Measured with `limiter_tau=1e-8`, v2.1 surrogate* (moist fixture, jax
   on GPU; flag off in brackets): 1-ulp change of J·v 4e-15, no entry moving
   more than 1e-9 relative (4e-6..7e-6, 98-99% of entries); separate-program
   step identity 6.0e-15 (5e-6); 2-step trajectory identity 2.5e-11
   (3.7e-4); checkpointed vs plain trajectory gradient 5.7e-12 relative L2,
   4.7e-9 max per entry (6.4e-4, 140%). Plateau tangent growth (ne16
   deformational tracer case, max|v| 5.2): max|Jv| 15.6, 8.2, 12.4, 9.3
   after 1, 10, 50, 200 steps (exact derivative 32.8, 28.1, 18.8, 11.1;
   v1 3e16 at 200). Pinned in
   `tests/fast_tests/ad_tests/test_limiter_surrogate.py` (kernel: primal
   unchanged, tangent mass conservation, equality with the exact derivative
   >= 100 tau from every switch — at 10 tau the logistic tails are still
   5e-5 — identity, ulp-stable tie split) and `test_step_gradients.py`
   (`*_with_limiter_surrogate`).

   *Caveat — the surrogate is not the derivative of the primal.* Taylor
   remainders of the exact primal against the surrogate gradient (v1; ne3
   spun-up moist wave, one step, energy norm, unit-energy direction):
   tracer direction, one-sided remainder / (eps |Jv|) floors at 0.22 as
   eps -> 0 (exact gradient: 0.03 at eps = 1e-10, rising to 0.3 by 1e-6);
   central remainder best 0.11 near eps ~ 1e-5, i.e. where the perturbation
   of q is ~ tau. Dynamics direction: floor 8e-4 (exact: 3e-6 at 1e-6). No
   second-order regime exists for either gradient: the limiter's kinks lie
   at every distance from the state (the hyperviscosity stage alone clips
   ~20% of nodes and redistributes in ~95% of element-levels). Pair the
   surrogate with an Armijo backtracking line search, not strict Wolfe.
9. **Harness layers 2–3 in CI** (single-step + short-trajectory in the jax
   and torch workflows), closing the loop. As landed
   (`tests/fast_tests/ad_tests/test_step_gradients.py`), with four
   measured findings:
   - *Intrinsic Jacobian eps-instability* (root-caused 2026-07-20;
     originally suspected as "scan-linearization sensitivity"). The
     step's Jacobian moves by up to 4e-6 relative in J·v — broadly, 80%+
     of entries above 1e-9 — under a **1-ulp input perturbation**, with
     statistically identical signatures on the scanned production step
     and the unrolled instrumented step, while the primal moves only
     5e-14. So J evaluated at machine-indistinguishable states is only
     defined to ~4e-6: any eps-level difference in how the primal is
     evaluated (different compilations, a mode's internal primal pass,
     input rounding) re-samples it. The scan path's 2e-5 forward/reverse
     identity residual and its 1e-6..3e-5 deviation from the unrolled
     reference are just samplings of this floor — jvp-of-scan and
     vjp-of-scan compile *two different primal programs*, hence linearize
     at eps-different points; the unrolled eager path's 8e-14 identity is
     the accidental exception (per-op dispatch gives both modes one
     bitwise primal). The mechanism is the model's structurally
     degenerate switches: the limiter clips values *exactly onto* bounds
     and compares fields against their own element extrema, so
     value-continuous / derivative-discontinuous decisions sit at exact
     equality and flip on eps noise, with the O(1) local Jacobian jumps
     mixed globally by redistribution, DSS, and subcycling. Consequences:
     the identity tolerances pin a *model* property (no jax bug, nothing
     to fix in scan); trajectory-gradient noise (~1e-5–1e-4 per step,
     compounding to the measured 6.2e-4 at 2 steps and 2.6%/entry under
     remat) is a reproducibility floor, harmless for optimization-grade
     DA but impossible to remove without category-B/D smoothing of the
     limiter switches — which increment 8 should take up only if an
     outer optimization demonstrably suffers at this noise level.
     (Resolved opt-in by increment 8: the switches were the limiter's bound
     ties, and its surrogate brings all three numbers to roundoff.)
   - *Full-step elementwise FD is branch-noise-dominated* on the at-rest
     HEVI case (the line-search switch quantities sit exactly at their
     thresholds), so FD assertions live only at layer 1.
   - *torch forward-mode gap and reverse-mode defect — both fixed* by
     `_make_scatter_amax` in `pyses/_config.py`: the backend's
     scatter-max is now a custom `torch.autograd.Function` supplying the
     forward-AD rule PyTorch lacks for `index_reduce_`, a backward that
     saves inputs and recomputes the reduction (so no mutation-prone
     saved output — the cam_se in-place version error disappears without
     touching model code), and a hand-written vmap rule (batch folded
     into the scatter axis with per-batch index offsets; the
     auto-generated rule batches dim 0, which is the scatter dim).
     Primal path unchanged; derivatives split evenly at exact ties.
     Pinned by `tests/fast_tests/ad_tests/test_scatter_ad.py` (both
     modes, FD, hand-computed winner gradients, ties, multi-dim indices,
     vmap composition) on both AD backends; the step suite now runs both
     AD modes on torch with no xfails.

Ordering rationale: 2–3 give measurements before opinions; 4 is pure bug-fix;
5–6 remove the largest *structural* AD cost and de-risk the torch autograd
integration early; 7–8 are physics-adjacent and deliberately last, gated on
evidence from the harness rather than on the audit's suspicions.

## 7. Risks and non-goals

- **Sharded/MPI gradients are out of scope** for this branch: `shard_map`
  regions and the MPI torch path add collective-adjoint questions; the
  implicit-diff primitive is specified single-device first, and the harness
  runs unsharded. (The torch `halo_exchange` adjoint already exists, so the
  extension is natural later.)
- **`torch.compile` interaction**: increments land under eager torch
  (`PYSES_JIT_COMPILE=0`); compiling `autograd.Function` +
  `torch.func` compositions is validated separately before being claimed.
- **Conservation vs. smoothing**: any category-D change that cannot prove
  mass/energy conservation to round-off in tests stays off by default,
  permanently.
- **No solver behavior changes ride along**: tolerance early-exit for the
  Newton solve is enabled only after increment 6, as its own change.
