"""
mortar_reference.py -- dense NumPy reference for non-conforming (2:1) h-refinement
of the Taylor-Fournier / HOMME spectral element method.

Purpose: a small, slow, readable oracle. Every formula in MORTAR_AMR_HANDOFF.md is
implemented here with dense matrices and checked. Port ideas, not code: pySEs must
use gather/scatter, not dense S.

Domain: doubly periodic logical square [0, NB)^2, mapped to physical space by a
smooth analytic warp (so element edges are genuinely curved and the metric is not
polynomial). Elements are logical squares (x0, y0, h); children are the parent's
map restricted to a sub-square (isoparametric refinement, by construction).

Run:  python mortar_reference.py                 fast checks, plane and sphere (about 10 s)
      python mortar_reference.py --transport     adds tracer transport through a refined block
      python mortar_reference.py --sphere        adds accuracy tests on the refined sphere (about two minutes)
"""
import numpy as np
from numpy.polynomial import legendre as L


# ----------------------------------------------------------------------------
# 1-D spectral machinery
# ----------------------------------------------------------------------------
def gll(npt):
  n = npt - 1
  c = np.zeros(n + 1)
  c[n] = 1.0
  x = np.concatenate(([-1.0], np.sort(np.real(L.legroots(L.legder(c)))), [1.0]))
  w = 2.0 / (n * (n + 1) * L.legval(x, c)**2)
  return x, w


def lagrange(nodes, x):
  """Matrix B[q, k] = ell_k(x_q) for the Lagrange basis on `nodes`."""
  x = np.atleast_1d(x)
  B = np.ones((x.size, nodes.size))
  for k in range(nodes.size):
    for m in range(nodes.size):
      if m != k:
        B[:, k] *= (x - nodes[m]) / (nodes[k] - nodes[m])
  return B


def deriv_matrix(nodes):
  """D[i, j] = ell_j'(x_i)."""
  n = nodes.size
  D = np.zeros((n, n))
  for i in range(n):
    for j in range(n):
      if i != j:
        num = np.prod([nodes[i] - nodes[m] for m in range(n) if m not in (i, j)])
        den = np.prod([nodes[j] - nodes[m] for m in range(n) if m != j])
        D[i, j] = num / den
    D[i, i] = sum(1.0 / (nodes[i] - nodes[m]) for m in range(n) if m != i)
  return D


# ----------------------------------------------------------------------------
# Mesh: logical elements, analytic warp, metric
# ----------------------------------------------------------------------------
class Mesh:
  def __init__(self, nb, npt, refine_fn=None, levels=1, amp=0.08):
    self.nb, self.npt, self.amp = nb, npt, amp
    self.x, self.w = gll(npt)
    self.D = deriv_matrix(self.x)
    elems = [(float(i), float(j), 1.0) for j in range(nb) for i in range(nb)]
    for lev in range(levels):
      new = []
      for (x0, y0, h) in elems:
        if refine_fn is not None and refine_fn(x0, y0, h, lev):
          hh = h / 2
          new += [(x0, y0, hh), (x0 + hh, y0, hh), (x0, y0 + hh, hh), (x0 + hh, y0 + hh, hh)]
        else:
          new.append((x0, y0, h))
      elems = new
    self.elems = np.array(elems)
    self.ne = len(elems)
    xi, eta = np.meshgrid(self.x, self.x, indexing="ij")     # [i, j]: i <-> xi (X), j <-> eta (Y)
    self.X = self.elems[:, 0, None, None] + self.elems[:, 2, None, None] * (xi + 1) / 2
    self.Y = self.elems[:, 1, None, None] + self.elems[:, 2, None, None] * (eta + 1) / 2
    self.phys, dphys = self.warp(self.X, self.Y)
    # A[e, i, j, phys_comp, ref_comp] = d(phys)/d(ref) ; ref coords are each element's own [-1, 1]^2
    self.A = dphys * (self.elems[:, 2] / 2)[:, None, None, None, None]
    self.J = np.linalg.det(self.A)
    self.Ainv = np.linalg.inv(self.A)
    self.W = self.J * self.w[None, :, None] * self.w[None, None, :]   # local (unassembled) mass
    self._build_topology()

  def warp(self, X, Y):
    k = 2 * np.pi / self.nb
    a = self.amp * self.nb / (2 * np.pi)
    px = X + a * np.sin(k * X) * np.cos(k * Y)
    py = Y + a * np.sin(k * (X + 2 * Y))
    d = np.zeros(X.shape + (2, 2))
    d[..., 0, 0] = 1 + a * k * np.cos(k * X) * np.cos(k * Y)
    d[..., 0, 1] = -a * k * np.sin(k * X) * np.sin(k * Y)
    d[..., 1, 0] = a * k * np.cos(k * (X + 2 * Y))
    d[..., 1, 1] = 1 + 2 * a * k * np.cos(k * (X + 2 * Y))
    return np.stack([px, py], axis=-1), d

  def _find(self, X, Y):
    X, Y = X % self.nb, Y % self.nb
    for e, (x0, y0, h) in enumerate(self.elems):
      if x0 <= X < x0 + h and y0 <= Y < y0 + h:
        return e
    raise RuntimeError("point not in mesh")

  def _key(self, X, Y):
    q = 1e-9
    return (int(round((X % self.nb) / q)) % int(round(self.nb / q)),
            int(round((Y % self.nb) / q)) % int(round(self.nb / q)))

  def _build_topology(self):
    npt, n = self.npt, self.npt - 1
    # edges: (axis fixed, index fixed, outward sign). axis 0 = xi (first array index).
    edge_defs = [(0, 0, -1.0), (0, n, +1.0), (1, 0, -1.0), (1, n, +1.0)]
    self.type2 = []                    # list of dicts, one per (master edge, slave edge) pair
    constraint = {}                    # (e, i, j) -> (master elem, weights[npt, npt])
    for e, (x0, y0, h) in enumerate(self.elems):
      for (ax, idx, sgn) in edge_defs:
        eps = 1e-6 * h
        cx, cy = x0 + h / 2, y0 + h / 2
        pts = []
        for frac in (0.25, 0.75):
          t = (frac - 0.5) * h
          pts.append((cx + sgn * (h / 2 + eps), cy + t) if ax == 0 else (cx + t, cy + sgn * (h / 2 + eps)))
        nbrs = [self._find(*p) for p in pts]
        hn = self.elems[nbrs[0], 2]
        if nbrs[0] == nbrs[1] and np.isclose(hn, 2 * h):
          m = nbrs[0]                                   # this edge of e is a SLAVE of element m
          sl = (idx, slice(None)) if ax == 0 else (slice(None), idx)
          Xs, Ys = self.X[e][sl], self.Y[e][sl]
          # master reference coordinates of the slave nodes (periodic-aware)
          mx0, my0, mh = self.elems[m]
          dX = (Xs - mx0 + self.nb / 2) % self.nb - self.nb / 2
          dY = (Ys - my0 + self.nb / 2) % self.nb - self.nb / 2
          xi_m, eta_m = 2 * dX / mh - 1, 2 * dY / mh - 1
          Bx, By = lagrange(self.x, xi_m), lagrange(self.x, eta_m)
          for q in range(npt):
            ij = (idx, q) if ax == 0 else (q, idx)
            wts = np.outer(Bx[q], By[q])
            wts[np.abs(wts) < 1e-13] = 0.0
            constraint.setdefault((e,) + ij, (m, wts))
          # record the Type II pair for the flux correction
          m_idx = 0 if sgn > 0 else n                    # master's facing edge has the opposite sign
          tau = eta_m if ax == 0 else xi_m               # master tangential coordinate of slave nodes
          self.type2.append(dict(master=m, slave=e, axis=ax, m_axis=ax, s_axis=ax, m_idx=m_idx, s_idx=idx,
                                 m_sign=-sgn, s_sign=sgn, tau0=tau[0], tau1=tau[-1]))
        elif nbrs[0] != nbrs[1]:
          assert np.isclose(hn, h / 2), "2:1 edge balance violated"
        else:
          assert np.isclose(hn, h), "2:1 edge balance violated"
    self.constraint = constraint
    # global DOFs = unique keys among unconstrained local nodes
    gid, self.ndof = {}, 0
    self.local_gid = -np.ones((self.ne, npt, npt), dtype=int)
    for e in range(self.ne):
      for i in range(npt):
        for j in range(npt):
          if (e, i, j) in constraint:
            continue
          k = self._key(self.X[e, i, j], self.Y[e, i, j])
          if k not in gid:
            gid[k] = self.ndof
            self.ndof += 1
          self.local_gid[e, i, j] = gid[k]
    self._build_algebra()

  def _build_algebra(self):
    """Everything after topology: S, the projector, and the flux-correction matrices. No geometry enters here."""
    npt, constraint = self.npt, self.constraint
    nloc = self.ne * npt * npt
    S = np.zeros((nloc, self.ndof))
    flat = lambda e, i, j: (e * npt + i) * npt + j
    for e in range(self.ne):
      for i in range(npt):
        for j in range(npt):
          if (e, i, j) in constraint:
            m, wts = constraint[(e, i, j)]
            for a in range(npt):
              for b in range(npt):
                if wts[a, b] != 0.0:
                  # edge balance => master edge nodes are never themselves constrained
                  assert self.local_gid[m, a, b] >= 0, "chained constraint"
                  S[flat(e, i, j), self.local_gid[m, a, b]] += wts[a, b]
          else:
            S[flat(e, i, j), self.local_gid[e, i, j]] = 1.0
    self.S = S
    Wf = self.W.flatten()
    self.M = S.T @ (Wf[:, None] * S)                     # constrained-space mass matrix S^T W S
    self.P = S @ np.linalg.solve(self.M, S.T * Wf[None, :])
    self.m_lumped = S.T @ Wf
    self.P_lumped = S @ ((S.T * Wf[None, :]) / self.m_lumped[:, None])
    # exact 1-D mass matrices for the flux correction
    xg, wg = L.leggauss(npt + 1)
    Bg = lagrange(self.x, xg)
    self.A1 = Bg.T @ (wg[:, None] * Bg)                  # A1[j, k] = int ell_j ell_k
    for t in self.type2:
      # slave coordinate eta in [-1, 1] -> master tangential coordinate tau(eta), affine
      tau = t["tau0"] + (t["tau1"] - t["tau0"]) * (xg + 1) / 2
      Bm = lagrange(self.x, tau)
      t["C"] = abs(t["tau1"] - t["tau0"]) / 2 * (Bg.T @ (wg[:, None] * Bm))   # C[j, k]

  # --------------------------------------------------------------------------
  # operators (element-local, exactly the Taylor-Fournier / HOMME forms)
  # --------------------------------------------------------------------------
  def proj(self, f, lumped=False):
    P = self.P_lumped if lumped else self.P
    return (P @ f.reshape(-1)).reshape(f.shape)

  def proj_vec(self, u, lumped=False):
    return np.stack([self.proj(u[..., 0], lumped), self.proj(u[..., 1], lumped)], axis=-1)

  def contra_flux(self, u):
    """J * (contravariant components of u): the reference-space flux densities."""
    return self.J[..., None] * np.einsum("eijab,eijb->eija", self.Ainv, u)

  def div(self, u, correct=False):
    F = self.contra_flux(u)
    d = (np.einsum("ik,ekj->eij", self.D, F[..., 0]) + np.einsum("jk,eik->eij", self.D, F[..., 1])) / self.J
    if correct:
      d = d + self.flux_correction(F) / self.W
    return d

  def grad(self, f):
    cov = np.stack([np.einsum("ik,ekj->eij", self.D, f), np.einsum("jk,eik->eij", self.D, f)], axis=-1)
    return np.einsum("eijab,eija->eijb", self.Ainv, cov)

  def vort(self, u):
    cov = np.einsum("eijba,eijb->eija", self.A, u)       # covariant components
    return (np.einsum("ik,ekj->eij", self.D, cov[..., 1]) - np.einsum("jk,eik->eij", self.D, cov[..., 0])) / self.J

  def flux_correction(self, F):
    """
    W * delta: replaces the GLL boundary flux on Type II edges with the exact integral of
    the MASTER's flux polynomial, on both sides. Depends only on nodal fluxes on the edge.
    """
    Wd = np.zeros(self.W.shape)
    w = self.w
    done_master = set()
    for t in self.type2:
      am, as_, m, s = t["m_axis"], t["s_axis"], t["master"], t["slave"]     # the two sides may use different axes (cube edges)
      msl = (t["m_idx"], slice(None)) if am == 0 else (slice(None), t["m_idx"])
      ssl = (t["s_idx"], slice(None)) if as_ == 0 else (slice(None), t["s_idx"])
      Fout_m = t["m_sign"] * F[m][msl][..., am]          # outward from master, at master edge nodes
      Fout_s = t["s_sign"] * F[s][ssl][..., as_]         # outward from slave, at slave edge nodes
      if (m, am, t["m_idx"]) not in done_master:         # master edge appears once per slave
        done_master.add((m, am, t["m_idx"]))
        Wd[m][msl] += self.A1 @ Fout_m - w * Fout_m
      Wd[s][ssl] += -(t["C"] @ Fout_m) - w * Fout_s
    return Wd

  def ip(self, f, g):
    return np.sum(self.W * f * g)

  def ipv(self, u, v):
    return np.sum(self.W[..., None] * u * v)


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def checks(mesh, rng, label):
  n = mesh.W.shape
  rnd = lambda: rng.standard_normal(n)
  out = {}
  Wf = mesh.W.flatten()
  P, S = mesh.P, mesh.S
  one = np.ones(Wf.size)
  out["S 1 = 1"] = np.abs(S @ np.ones(mesh.ndof) - 1).max()
  out["P idempotent"] = np.abs(P @ P - P).max()
  out["P W-self-adjoint"] = np.abs(Wf[:, None] * P - (Wf[:, None] * P).T).max() / Wf.max()
  out["P 1 = 1"] = np.abs(P @ one - 1).max()
  x = rnd().flatten()
  out["mass <1,Px> = <1,x>"] = abs(Wf @ (P @ x) - Wf @ x) / abs(Wf).sum()
  out["lumped: mass"] = abs(Wf @ (mesh.P_lumped @ x) - Wf @ x) / abs(Wf).sum()
  out["lumped: idempotency defect"] = np.abs(mesh.P_lumped @ mesh.P_lumped - mesh.P_lumped).max()
  out["lumped: min m_g / max m_g"] = mesh.m_lumped.min() / mesh.m_lumped.max()
  # interface block structure of M
  offdiag = mesh.M - np.diag(np.diag(mesh.M))
  coupled = np.where(np.abs(offdiag).sum(axis=1) > 1e-14)[0]
  out["n_dof"], out["n_interface_dof"] = mesh.ndof, coupled.size
  # discrete divergence theorem
  f = mesh.proj(rnd())
  u = mesh.proj_vec(np.stack([rnd(), rnd()], axis=-1))
  scale = np.sqrt(mesh.ip(f, f) * mesh.ipv(u, u)) * mesh.npt**2
  out["GD_h, no correction"] = abs(mesh.ip(f, mesh.div(u)) + mesh.ipv(u, mesh.grad(f))) / scale
  out["GD_h, corrected"] = abs(mesh.ip(f, mesh.div(u, True)) + mesh.ipv(u, mesh.grad(f))) / scale
  out["<1, div u>, no correction"] = abs(mesh.ip(np.ones(n), mesh.div(u))) / scale
  out["<1, div u>, corrected"] = abs(mesh.ip(np.ones(n), mesh.div(u, True))) / scale
  # shallow-water energy tendency, random constrained state (h > 0)
  g = 1.0
  h = 2.0 + 0.3 * mesh.proj(rnd())
  uu = mesh.proj_vec(0.3 * np.stack([rnd(), rnd()], axis=-1))
  B = 0.5 * np.sum(uu * uu, axis=-1) + g * h
  hu = h[..., None] * uu
  q = mesh.vort(uu) / h
  kx = lambda v: np.stack([-v[..., 1], v[..., 0]], axis=-1)

  def dEdt(Fl, G, correct):
    ht = -mesh.proj(mesh.div(Fl, correct))
    ut = -mesh.proj_vec(q[..., None] * kx(Fl) + mesh.grad(G))
    return (mesh.ipv(hu, ut) + mesh.ip(B, ht)), mesh.ip(np.ones(n), ht)

  E = mesh.ip(np.ones(n), 0.5 * h * np.sum(uu * uu, axis=-1) + 0.5 * g * h * h)
  out["dE/dt: raw products, no correction"] = abs(dEdt(hu, B, False)[0]) / E
  out["dE/dt: raw products, corrected"] = abs(dEdt(hu, B, True)[0]) / E
  out["dE/dt: projected products, corrected"] = abs(dEdt(mesh.proj_vec(hu), mesh.proj(B), True)[0]) / E
  out["dM/dt: corrected"] = abs(dEdt(hu, B, True)[1]) / mesh.ip(np.ones(n), h)
  out["dM/dt: no correction"] = abs(dEdt(hu, B, False)[1]) / mesh.ip(np.ones(n), h)
  # accuracy of the correction on a smooth field
  k = 2 * np.pi / mesh.nb
  px, py = mesh.phys[..., 0], mesh.phys[..., 1]
  us = np.stack([np.sin(k * px) * np.cos(k * py), np.cos(k * (px - py))], axis=-1)
  exact = k * np.cos(k * px) * np.cos(k * py) + k * np.sin(k * (px - py))
  out["smooth div error, no correction"] = np.abs(mesh.proj(mesh.div(us)) - exact).max()
  out["smooth div error, corrected"] = np.abs(mesh.proj(mesh.div(us, True)) - exact).max()
  print(f"\n== {label}: {mesh.ne} elements, npt={mesh.npt}, {len(mesh.type2)} slave edges ==")
  for key, val in out.items():
    print(f"  {key:42s} {val:.3e}" if isinstance(val, float) else f"  {key:42s} {val}")
  return out


def swe_run(mesh, dt, nsteps, projected):
  """RK4 rotational-form shallow water; returns relative mass and energy drift."""
  g = 1.0
  k = 2 * np.pi / mesh.nb
  px, py = mesh.phys[..., 0], mesh.phys[..., 1]
  h = mesh.proj(1.0 + 0.1 * np.sin(k * px) * np.cos(k * py))
  u = mesh.proj_vec(0.2 * np.stack([np.cos(k * py), np.sin(k * px)], axis=-1))
  kx = lambda v: np.stack([-v[..., 1], v[..., 0]], axis=-1)

  def rhs(h, u):
    B = 0.5 * np.sum(u * u, axis=-1) + g * h
    Fl = h[..., None] * u
    if projected:
      B, Fl = mesh.proj(B), mesh.proj_vec(Fl)
    q = mesh.vort(u) / h
    return -mesh.proj(mesh.div(Fl, True)), -mesh.proj_vec(q[..., None] * kx(Fl) + mesh.grad(B))

  def diag(h, u):
    one = np.ones(h.shape)
    return mesh.ip(one, h), mesh.ip(one, 0.5 * h * np.sum(u * u, axis=-1) + 0.5 * g * h * h)

  m0, e0 = diag(h, u)
  for _ in range(nsteps):
    k1 = rhs(h, u)
    k2 = rhs(h + dt / 2 * k1[0], u + dt / 2 * k1[1])
    k3 = rhs(h + dt / 2 * k2[0], u + dt / 2 * k2[1])
    k4 = rhs(h + dt * k3[0], u + dt * k3[1])
    h = h + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
    u = u + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
  m1, e1 = diag(h, u)
  return abs(m1 - m0) / m0, abs(e1 - e0) / e0


def extra_checks(rng):
  np.set_printoptions(precision=5, suppress=True, linewidth=140)
  print("== A. convergence of div on smooth field (max error after projection) ==")
  def smooth_err(mesh):
    k = 2 * np.pi / mesh.nb * (mesh.nb / 3)       # fixed physical wavenumber as nb grows? keep one wave per 3 base elems
    k = 2 * np.pi / mesh.nb
    px, py = mesh.phys[..., 0], mesh.phys[..., 1]
    us = np.stack([np.sin(k * px) * np.cos(k * py), np.cos(k * (px - py))], axis=-1)
    exact = k * np.cos(k * px) * np.cos(k * py) + k * np.sin(k * (px - py))
    d0 = mesh.proj(mesh.div(us)); d1 = mesh.proj(mesh.div(us, True))
    delta = mesh.flux_correction(mesh.contra_flux(us)) / mesh.W
    return np.abs(d0 - exact).max(), np.abs(d1 - exact).max(), np.abs(delta).max()
  center = lambda x0, y0, h, lev: (x0, y0) == (1.0, 1.0)
  for npt in (4, 5, 6, 7, 8, 10):
    e_conf = smooth_err(Mesh(3, npt, None))
    e = smooth_err(Mesh(3, npt, center))
    print(f"  p-refine npt={npt:2d}: conforming {e_conf[0]:.2e} | refined, no corr {e[0]:.2e} | corrected {e[1]:.2e} | max|delta| {e[2]:.2e}")
  for nb in (3, 6, 12):
    mid = float(nb // 2)
    ref = lambda x0, y0, h, lev, mid=mid: (x0, y0) == (mid, mid)
    e_conf = smooth_err(Mesh(nb, 4, None, amp=0.08))
    e = smooth_err(Mesh(nb, 4, ref, amp=0.08))
    print(f"  h-refine nb={nb:2d}:  conforming {e_conf[0]:.2e} | refined, no corr {e[0]:.2e} | corrected {e[1]:.2e} | max|delta| {e[2]:.2e}")

  print("\n== B. which projections does energy need? (random constrained state, one refined element, npt=4) ==")
  mesh = Mesh(3, 4, center)
  n = mesh.W.shape
  rnd = lambda: rng.standard_normal(n)
  g = 1.0
  h = 2.0 + 0.3 * mesh.proj(rnd())
  uu = mesh.proj_vec(0.3 * np.stack([rnd(), rnd()], axis=-1))
  B = 0.5 * np.sum(uu * uu, axis=-1) + g * h
  hu = h[..., None] * uu
  q = mesh.vort(uu) / h
  kx = lambda v: np.stack([-v[..., 1], v[..., 0]], axis=-1)
  E = mesh.ip(np.ones(n), 0.5 * h * np.sum(uu * uu, axis=-1) + 0.5 * g * h * h)
  def dEdt(Fdiv, Fcor, G):
    ht = -mesh.proj(mesh.div(Fdiv, True))
    ut = -mesh.proj_vec(q[..., None] * kx(Fcor) + mesh.grad(G))
    return abs(mesh.ipv(hu, ut) + mesh.ip(B, ht)) / E
  PF, PB = mesh.proj_vec(hu), mesh.proj(B)
  print(f"  F raw,  G raw                 : {dEdt(hu, hu, B):.2e}")
  print(f"  F proj, G raw                 : {dEdt(PF, PF, B):.2e}")
  print(f"  F raw,  G proj                : {dEdt(hu, hu, PB):.2e}")
  print(f"  F proj in div only, G proj    : {dEdt(PF, hu, PB):.2e}")
  print(f"  F proj (div and Coriolis), G proj: {dEdt(PF, PF, PB):.2e}")
  f = mesh.proj(rnd())
  print(f"  GD_h with f in V1_h, u = raw nodal product: {abs(mesh.ip(f, mesh.div(hu, True)) + mesh.ipv(hu, mesh.grad(f))):.2e}")
  fr = rnd()
  print(f"  GD_h with f NOT in V1_h (random):            {abs(mesh.ip(fr, mesh.div(PF, True)) + mesh.ipv(PF, mesh.grad(fr))):.2e}")
  print("  how far is the raw product from the constrained space?  ||B - PB||/||B|| =",
        f"{np.sqrt(mesh.ip(B-PB, B-PB)/mesh.ip(B, B)):.2e}")

  print("\n== C. smooth state: energy tendency with raw products vs resolution (explains why it can look exact) ==")
  for npt in (4, 6, 8, 10):
    m = Mesh(3, npt, center)
    k = 2 * np.pi / m.nb
    px, py = m.phys[..., 0], m.phys[..., 1]
    h = m.proj(1.0 + 0.1 * np.sin(k * px) * np.cos(k * py))
    u = m.proj_vec(0.2 * np.stack([np.cos(k * py), np.sin(k * px)], axis=-1))
    B = 0.5 * np.sum(u * u, axis=-1) + h; hu = h[..., None] * u; q = m.vort(u) / h
    one = np.ones(h.shape); E = m.ip(one, 0.5 * h * np.sum(u * u, axis=-1) + 0.5 * h * h)
    def de(F, G, corr):
      ht = -m.proj(m.div(F, corr)); ut = -m.proj_vec(q[..., None] * kx(F) + m.grad(G))
      return abs(m.ipv(hu, ut) + m.ip(B, ht)) / E
    print(f"  npt={npt:2d}: no correction {de(hu, B, False):.2e} | corrected, raw products {de(hu, B, True):.2e} | corrected, projected {de(m.proj_vec(hu), m.proj(B), True):.2e}")

  print("\n== D. weak Laplacian on the constrained space needs no flux correction ==")
  mesh = Mesh(3, 4, center)
  nloc = mesh.W.size
  G = np.zeros((2 * nloc, nloc))
  for c in range(nloc):
    e = np.zeros(nloc); e[c] = 1.0
    G[:, c] = np.moveaxis(mesh.grad(e.reshape(n)), -1, 0).reshape(-1)
  W2 = np.concatenate([mesh.W.flatten(), mesh.W.flatten()])
  K = G.T @ (W2[:, None] * G)                       # local stiffness: <grad phi_i, grad phi_j>_W
  Kg = mesh.S.T @ K @ mesh.S                        # constrained-space stiffness
  print(f"  symmetric: {np.abs(Kg - Kg.T).max():.1e}; min eigenvalue {np.linalg.eigvalsh(Kg).min():.1e}; K 1 = {np.abs(Kg @ np.ones(mesh.ndof)).max():.1e}")
  Lap = -mesh.S @ np.linalg.solve(mesh.M, mesh.S.T @ K)   # local -> local weak Laplacian with mortar assembly
  x = mesh.proj(rnd()).flatten()
  print(f"  mass of Laplacian tendency <1, Lap x>_W = {abs(mesh.W.flatten() @ (Lap @ x)):.1e}; energy rate <x, Lap x>_W = {x @ (mesh.W.flatten() * (Lap @ x)):.3e} (must be <= 0)")
  # same thing computed the pySEs way: weak residual / W, then project
  r = -(K @ x)
  alt = mesh.P @ (r / mesh.W.flatten())
  print(f"  P_h(residual / W) equals S M^-1 S^T residual: {np.abs(alt - Lap @ x).max():.1e}")

  print("\n== E. structure of the interface mass block ==")
  M = mesh.M
  off = M - np.diag(np.diag(M))
  gam = np.where(np.abs(off).sum(axis=1) > 1e-14)[0]
  print(f"  dofs {mesh.ndof}, interface dofs {gam.size}; cond(M_GammaGamma) = {np.linalg.cond(M[np.ix_(gam, gam)]):.1f}; cond of diag-scaled = "
        f"{np.linalg.cond(M[np.ix_(gam, gam)] / np.sqrt(np.outer(np.diag(M)[gam], np.diag(M)[gam]))):.2f}")
  Minv = np.linalg.inv(M[np.ix_(gam, gam)])
  print(f"  fraction of M_GammaGamma entries nonzero: {(np.abs(M[np.ix_(gam, gam)]) > 1e-14).mean():.2f}; of its inverse (>1e-10 rel): {(np.abs(Minv) > 1e-10 * np.abs(Minv).max()).mean():.2f}")
  big = Mesh(8, 4, lambda x0, y0, h, lev: 2 <= x0 < 6 and 2 <= y0 < 6)
  Mb = big.M; offb = Mb - np.diag(np.diag(Mb)); gb = np.where(np.abs(offb).sum(axis=1) > 1e-14)[0]
  Mi = np.linalg.inv(Mb[np.ix_(gb, gb)])
  print(f"  4x4 refined block in 8x8: interface dofs {gb.size} = 3 per master edge x {gb.size // 3} edges; inverse entries > 1e-10 rel: {(np.abs(Mi) > 1e-10 * np.abs(Mi).max()).mean():.2f}; > 1e-4 rel: {(np.abs(Mi) > 1e-4 * np.abs(Mi).max()).mean():.2f}")

  print("\n== F. worked numbers, npt = 4 ==")
  x, w = gll(4)
  print("  GLL nodes  ", x); print("  GLL weights", w)
  for name, half in (("left half ", (x - 1) / 2), ("right half", (x + 1) / 2)):
    print(f"  slave nodes in master coordinate ({name}):", half)
    print(lagrange(x, half))
  xg, wg = L.leggauss(5); Bg = lagrange(x, xg); A1 = Bg.T @ (wg[:, None] * Bg)
  print("  exact 1-D mass A1:\n", A1); print("  A1 - diag(w):\n", A1 - np.diag(w)); print("  row sums of A1 - diag(w):", (A1 - np.diag(w)).sum(axis=1))
  Il, Ir = lagrange(x, (x - 1) / 2), lagrange(x, (x + 1) / 2)
  Bedge = 0.5 * (Il.T @ (w[:, None] * Il) + Ir.T @ (w[:, None] * Ir))
  print("  slave-side edge mass block (affine, per unit transverse weight): B_e = 1/2 sum_i I_i^T diag(w) I_i\n", Bedge)
  print("  its row sums (lumped):", Bedge.sum(axis=1), " vs GLL weights", w)

  print("\n== G. the projector is not monotone at the interface ==")
  mesh = Mesh(3, 4, center)
  worst = 0.0
  for _ in range(200):
    fpos = (rng.random(mesh.W.shape) > 0.7) * rng.random(mesh.W.shape)     # non-negative, with zeros
    worst = min(worst, mesh.proj(fpos).min())
  conf = Mesh(3, 4, None)
  worst_conf = min(conf.proj((rng.random(conf.W.shape) > 0.7) * rng.random(conf.W.shape)).min() for _ in range(200))
  print(f"  min of P_h f over 200 non-negative fields with max 1: refined {worst:.3f}, conforming {worst_conf:.3f}")


def sphere_checks(rng):
  print("\n== H. spherical elements: child maps, area and mass under interpolation ==")
  def bilinear(c, xi, eta):          # c[4,3] in order (-1,-1),(1,-1),(-1,1),(1,1); returns X and derivatives
    a, b = (1 - xi) / 2, (1 + xi) / 2
    p, q = (1 - eta) / 2, (1 + eta) / 2
    X = a[..., None]*p[..., None]*c[0] + b[..., None]*p[..., None]*c[1] + a[..., None]*q[..., None]*c[2] + b[..., None]*q[..., None]*c[3]
    Xxi = 0.5*(-p[..., None]*c[0] + p[..., None]*c[1] - q[..., None]*c[2] + q[..., None]*c[3])
    Xeta = 0.5*(-a[..., None]*c[0] - b[..., None]*c[1] + a[..., None]*c[2] + b[..., None]*c[3])
    return X, Xxi, Xeta

  def sphere_map(c, xi, eta):
    X, Xxi, Xeta = bilinear(c, xi, eta)
    r = np.linalg.norm(X, axis=-1, keepdims=True)
    x = X / r
    xxi = (Xxi - x * np.sum(x * Xxi, axis=-1, keepdims=True)) / r
    xeta = (Xeta - x * np.sum(x * Xeta, axis=-1, keepdims=True)) / r
    J = np.linalg.norm(np.cross(xxi, xeta), axis=-1)
    return x, J

  for ne in (4, 16, 30):
    # an element near a cube corner of an ne x ne equiangular face (most distorted)
    ang = np.linspace(-np.pi/4, np.pi/4, ne + 1)
    t0, t1 = np.tan(ang[-2]), np.tan(ang[-1])
    corners = np.array([[1, t0, t0], [1, t1, t0], [1, t0, t1], [1, t1, t1]], float)
    corners /= np.linalg.norm(corners, axis=1, keepdims=True)      # pySEs puts base corners on the unit sphere
    for npt in (4,):
      x1, w = gll(npt)
      XI, ETA = np.meshgrid(x1, x1, indexing="ij")
      xp, Jp = sphere_map(corners, XI, ETA)
      elem_size = np.linalg.norm(corners[1] - corners[0])
      # child = lower-left quadrant
      cxi, ceta = (XI - 1) / 2, (ETA - 1) / 2
      x_true, _ = sphere_map(corners, cxi, ceta)                  # parent map restricted (isoparametric)
      sub = bilinear(corners, np.array([-1., 0., -1., 0.]), np.array([-1., -1., 0., 0.]))[0]   # un-normalized sub-corners
      x_iso, J_iso = sphere_map(sub, XI, ETA)
      sub_n = sub / np.linalg.norm(sub, axis=1, keepdims=True)    # what a lat/lon round trip does
      x_bad, J_bad = sphere_map(sub_n, XI, ETA)
      print(f"ne={ne:2d}: child node mismatch / element size: un-normalized corners {np.abs(x_iso - x_true).max()/elem_size:.1e}, "
            f"normalized corners {np.abs(x_bad - x_true).max()/elem_size:.1e} "
            f"(on the shared edge: {np.abs(x_bad[:, 0] - x_true[:, 0]).max()/elem_size:.1e})")
      # area and mass under plain interpolation prolongation
      f = rng.standard_normal((npt, npt)) + 3.0
      mass_p = np.sum(np.outer(w, w) * Jp * f)
      area_p = np.sum(np.outer(w, w) * Jp)
      mass_c = area_c = 0.0
      for ox in (-1, 1):
        for oy in (-1, 1):
          cx, cy = (x1 + ox) / 2, (x1 + oy) / 2
          CX, CY = np.meshgrid(cx, cy, indexing="ij")
          _, Jc = sphere_map(corners, CX, CY)
          fc = lagrange(x1, cx) @ f @ lagrange(x1, cy).T
          mass_c += np.sum(np.outer(w, w) * Jc / 4 * fc)
          area_c += np.sum(np.outer(w, w) * Jc / 4)
      print(f"        area: parent vs 4 children rel diff {abs(area_c - area_p)/area_p:.1e}; mass under interpolation rel diff {abs(mass_c - mass_p)/abs(mass_p):.1e}")


def lumped_checks(rng):
  """The lumped operator S diag(S^T W 1)^-1 S^T W: conservative, but not a projection."""
  print("\n== I. lumped assembly: conserves mass and energy, but changes continuous fields ==")
  center = lambda x0, y0, h, lev: (x0, y0) == (1.0, 1.0)
  kx = lambda v: np.stack([-v[..., 1], v[..., 0]], axis=-1)
  m = Mesh(3, 4, center)
  n = m.W.shape
  h = 2.0 + 0.3 * m.proj(rng.standard_normal(n))
  u = m.proj_vec(0.3 * rng.standard_normal(n + (2,)))
  B = 0.5 * np.sum(u * u, -1) + h
  hu = h[..., None] * u
  q = m.vort(u) / h
  E = m.ip(np.ones(n), 0.5 * h * np.sum(u * u, -1) + 0.5 * h * h)
  for lumped in (False, True):
    F, G = m.proj_vec(hu, lumped), m.proj(B, lumped)
    ht = -m.proj(m.div(F, True), lumped)
    ut = -m.proj_vec(q[..., None] * kx(F) + m.grad(G), lumped)
    print(f"  lumped={lumped!s:5s}: dE/dt {abs(m.ipv(hu, ut) + m.ip(B, ht)) / E:.2e}  dM/dt {abs(m.ip(np.ones(n), ht)) / m.ip(np.ones(n), h):.2e}")
  for npt in (4, 6, 8, 10):
    m = Mesh(3, npt, center)
    k = 2 * np.pi / m.nb
    f = m.proj(np.sin(k * m.phys[..., 0]) * np.cos(k * m.phys[..., 1]))
    print(f"  npt={npt:2d}: smooth continuous field, max |P f - f|: lumped {np.abs(m.proj(f, True) - f).max():.1e}, exact {np.abs(m.proj(f) - f).max():.1e}")
  m = Mesh(3, 4, center)
  ev = np.sort(np.linalg.eigvals(np.diag(1 / m.m_lumped) @ m.M).real)
  print(f"  eigenvalues of M_lumped^-1 M: min {ev.min():.4f}, max {ev.max():.4f}")


def own_polynomial_check(rng):
  """Why the slave side must integrate the MASTER's flux polynomial, not its own."""
  print("\n== J. flux correction with each side's own polynomial: exact on straight edges only ==")
  center = lambda x0, y0, h, lev: (x0, y0) == (1.0, 1.0)
  for amp in (0.0, 0.08):
    mesh = Mesh(3, 4, center, amp=amp)
    n = mesh.W.shape
    f = mesh.proj(rng.standard_normal(n))
    u = mesh.proj_vec(rng.standard_normal(n + (2,)))
    F = mesh.contra_flux(u)
    Wd = np.zeros(n)
    done = set()
    for t in mesh.type2:
      ax, m, s = t["axis"], t["master"], t["slave"]
      msl = (t["m_idx"], slice(None)) if ax == 0 else (slice(None), t["m_idx"])
      ssl = (t["s_idx"], slice(None)) if ax == 0 else (slice(None), t["s_idx"])
      Fm, Fs = t["m_sign"] * F[m][msl][..., ax], t["s_sign"] * F[s][ssl][..., ax]
      if (m, ax, t["m_idx"]) not in done:
        done.add((m, ax, t["m_idx"]))
        Wd[m][msl] += mesh.A1 @ Fm - mesh.w * Fm
      Wd[s][ssl] += mesh.A1 @ Fs - mesh.w * Fs
    scale = np.sqrt(mesh.ip(f, f) * mesh.ipv(u, u)) * mesh.npt**2
    base = mesh.ip(f, mesh.div(u)) + mesh.ipv(u, mesh.grad(f))
    print(f"  warp amplitude {amp}: none {abs(base) / scale:.1e} | own polynomial {abs(base + np.sum(f * Wd)) / scale:.1e} | "
          f"master polynomial {abs(base + np.sum(f * mesh.flux_correction(F))) / scale:.1e}")


# ----------------------------------------------------------------------------
# Bound-preserving tracer assembly: Bernstein coefficients + flux-corrected mass matrix
# ----------------------------------------------------------------------------
def bernstein(d, s):
  """B[q, j] = C(d, j) s_q^j (1 - s_q)^(d - j): the degree-d Bernstein basis on [0, 1]. Non-negative, rows sum to 1."""
  from math import comb
  s = np.atleast_1d(s)
  return np.stack([comb(d, j) * s**j * (1 - s)**(d - j) for j in range(d + 1)], axis=-1)


class TracerAssembly:
  """
  Assembles an element-local mixing ratio q* (weights om = W * dp*) into the constrained space
  with local bounds, exact mass and exact preservation of q = 1.

  Same space as the dynamics (range of S), different unknowns: on every master edge the interior
  nodal values are replaced by Bernstein coefficients, so every local value is a convex
  combination of unknowns (S_plus >= 0). Low order = lumped mass (convex average). High order =
  consistent mass (the om-weighted L2 projection). Their difference is a sum of antisymmetric
  pair fluxes f_ij = M_ij (b_i - b_j), limited with Zalesak's algorithm.
  """
  def __init__(self, mesh):
    self.mesh = mesh
    d = mesh.npt - 1
    R = np.eye(mesh.ndof)
    seen = set()
    for t in mesh.type2:
      m, ax, mi = t["master"], t["m_axis"], t["m_idx"]
      if (m, ax, mi) in seen:
        continue
      seen.add((m, ax, mi))
      g = mesh.local_gid[m, mi, :] if ax == 0 else mesh.local_gid[m, :, mi]
      B = bernstein(d, (mesh.x + 1) / 2)                  # nodal values of each Bernstein function
      for k in range(1, d):                               # endpoints stay nodal: B rows 0 and d are unit vectors
        R[g[k], :] = 0.0
        R[g[k], g] = B[k]
    self.Sp = mesh.S @ R                                  # local values from Bernstein unknowns; all entries >= 0
    self.Sp[np.abs(self.Sp) < 1e-14] = 0.0
    self.G = np.where((self.Sp.T @ self.Sp > 0).sum(axis=1) > 1)[0]     # unknowns with off-diagonal mass coupling
    self.SpG = self.Sp[:, self.G]
    self.pat = self.SpG > 0
    self.SnG = mesh.S[:, self.G]                          # the same unknowns in the nodal basis
    self.Rinv = np.linalg.inv(R[np.ix_(self.G, self.G)])  # nodal values -> Bernstein coefficients, edge by edge

  def assemble(self, q, dps, lo, hi, K=8, limit=True):
    """q, dps, lo, hi: local arrays. K: defect-correction steps for the high-order target (None = exact solve)."""
    mesh, Sp, G, SpG = self.mesh, self.Sp, self.G, self.SpG
    n = q.shape
    om = (mesh.W * dps).reshape(-1)
    D = Sp.T @ om                                         # lumped mass: positive
    rhs = Sp.T @ (om * q.reshape(-1))
    bL = rhs / D                                          # convex average: the bound-preserving low-order answer
    MG = SpG.T @ (om[:, None] * SpG)                      # consistent mass on the coupled unknowns; entries >= 0
    if K is None:
      bHG = np.linalg.solve(MG, rhs[G])
    else:
      # High-order target by defect correction in the NODAL basis, where the lumped mass is a good
      # preconditioner (contraction ~0.2; in the Bernstein basis it is ~0.95). Every iterate
      # conserves mass and keeps q = 1, so K only affects accuracy.
      Dn = self.SnG.T @ om
      rn = self.SnG.T @ (om * q.reshape(-1))
      Mn = self.SnG.T @ (om[:, None] * self.SnG)
      x = rn / Dn
      for _ in range(K):
        x = x + (rn - Mn @ x) / Dn
      bHG = self.Rinv @ x
    b = bL.copy()
    alpha_mean = 1.0
    if not limit:
      b[G] = bHG
    else:
      F = MG * (bHG[:, None] - bHG[None, :])              # antisymmetric pair fluxes; sum_j F_ij = D_i (bH_i - bL_i)
      np.fill_diagonal(F, 0.0)
      bmin = np.where(self.pat, lo.reshape(-1)[:, None], np.inf).min(axis=0)
      bmax = np.where(self.pat, hi.reshape(-1)[:, None], -np.inf).max(axis=0)
      Pp, Pm = np.maximum(F, 0).sum(axis=1), np.minimum(F, 0).sum(axis=1)
      Qp, Qm = D[G] * (bmax - bL[G]), D[G] * (bmin - bL[G])
      Rp = np.where(Pp > 0, np.minimum(1.0, Qp / np.where(Pp > 0, Pp, 1.0)), 1.0)
      Rm = np.where(Pm < 0, np.minimum(1.0, Qm / np.where(Pm < 0, Pm, -1.0)), 1.0)
      A = np.where(F > 0, np.minimum(Rp[:, None], Rm[None, :]), np.minimum(Rm[:, None], Rp[None, :]))
      b[G] = bL[G] + (A * F).sum(axis=1) / D[G]
      act = np.abs(F) > 1e-14
      alpha_mean = float(A[act].mean()) if act.any() else 1.0
    return (Sp @ b).reshape(n), alpha_mean


def element_limiter(W, f, lo, hi):
  """Clip and redistribute inside each element. If the element mean is outside the bounds, relax the bound to the mean."""
  mean = np.sum(W * f, axis=(1, 2), keepdims=True) / np.sum(W, axis=(1, 2), keepdims=True)
  lo, hi = np.minimum(lo, mean), np.maximum(hi, mean)
  out = np.clip(f, lo, hi)
  d = np.sum(W * (f - out), axis=(1, 2), keepdims=True)
  up, dn = hi - out, out - lo
  su, sd = np.sum(W * up, axis=(1, 2), keepdims=True), np.sum(W * dn, axis=(1, 2), keepdims=True)
  out = out + np.where(d > 0, d / np.maximum(su, 1e-300), 0.0) * up
  out = out - np.where(d < 0, -d / np.maximum(sd, 1e-300), 0.0) * dn
  return out, lo, hi


def tracer_assembly_checks(rng):
  print("\n== K. bound-preserving tracer assembly (Bernstein unknowns, flux-corrected mass) ==")
  center = lambda x0, y0, h, lev: (x0, y0) == (1.0, 1.0)
  for npt in (4, 5):
    mesh = Mesh(3, npt, center)
    n = mesh.W.shape
    ta = TracerAssembly(mesh)
    lo0, hi0 = np.zeros(n), np.ones(n)
    res = dict(lo=0.0, hi=0.0, mass=0.0, one=0.0, raw=0.0, alpha=[])
    for _ in range(200):
      dps = 1.0 + 0.3 * rng.random(n)                     # element-local, discontinuous, positive
      q = (rng.random(n) > 0.6) * rng.random(n)           # element-local, in [0, 1]
      dpn = mesh.proj(dps)                                # the dynamics' mass field keeps the exact projector
      qn, a = ta.assemble(q, dps, lo0, hi0)
      res["lo"], res["hi"] = min(res["lo"], qn.min()), max(res["hi"], qn.max() - 1)
      res["mass"] = max(res["mass"], abs(mesh.ip(dpn, qn) - mesh.ip(dps, q)) / mesh.ip(dps, q))
      res["one"] = max(res["one"], np.abs(ta.assemble(np.ones(n), dps, lo0, hi0)[0] - 1).max())
      res["raw"] = min(res["raw"], (mesh.proj(dps * q) / dpn).min())
      res["alpha"].append(a)
    om = (mesh.W * (1.0 + 0.3 * rng.random(n))).reshape(-1)
    D = ta.Sp.T @ om
    MG = ta.SpG.T @ (om[:, None] * ta.SpG)
    rho = np.abs(np.linalg.eigvals(np.eye(len(ta.G)) - MG / D[ta.G][:, None])).max()
    Dn = ta.SnG.T @ om
    rho_n = np.abs(np.linalg.eigvals(np.eye(len(ta.G)) - (ta.SnG.T @ (om[:, None] * ta.SnG)) / Dn[:, None])).max()
    assert Dn.min() > 0
    k = 2 * np.pi / mesh.nb
    smooth = mesh.proj(0.5 + 0.4 * np.sin(k * mesh.phys[..., 0]) * np.cos(k * mesh.phys[..., 1]))
    same = np.abs(ta.assemble(smooth, np.ones(n), lo0, hi0, K=None)[0] - smooth).max()
    same8 = np.abs(ta.assemble(smooth, np.ones(n), lo0, hi0, K=8)[0] - smooth).max()
    print(f"  npt={npt}: min S+ entry {ta.Sp.min():.0e}, rank {np.linalg.matrix_rank(ta.Sp)}/{mesh.ndof}, coupled unknowns {len(ta.G)}")
    print(f"    200 random trials: min q {res['lo']:.1e}, max q - 1 {res['hi']:.1e}, mass error {res['mass']:.1e}, q=1 error {res['one']:.1e}, mean alpha {np.mean(res['alpha']):.2f}")
    print(f"    same trials with P_h(q dp)/P_h(dp): min q {res['raw']:.3f}")
    print(f"    smooth continuous field is left unchanged: exact target {same:.1e}, 8 nodal iterations {same8:.1e}")
    print(f"    defect-correction contraction factor: nodal basis {rho_n:.2f}, Bernstein basis {rho:.2f}")


def tracer_transport(q0fn, T, dt, scheme, refine, nb=6, K=8):
  """SSP-RK3 advection of a tracer with a consistent mass field. scheme: 'projector' | 'fct' | 'low'."""
  mesh = Mesh(nb, 4, refine)
  n = mesh.W.shape
  ta = TracerAssembly(mesh)
  keys = {}
  for e in range(mesh.ne):
    for i in range(mesh.npt):
      for j in range(mesh.npt):
        keys.setdefault(mesh._key(mesh.X[e, i, j], mesh.Y[e, i, j]), set()).add(e)
  adj = np.eye(mesh.ne, dtype=bool)
  for s in keys.values():
    for a in s:
      for b in s:
        adj[a, b] = True
  for t in mesh.type2:
    adj[t["master"], t["slave"]] = adj[t["slave"], t["master"]] = True
  u = np.zeros(n + (2,))
  u[..., 0], u[..., 1] = 1.0, 0.5
  px, py = mesh.phys[..., 0], mesh.phys[..., 1]
  one = np.ones(n)
  dp, Qdp = np.ones(n), q0fn(px, py, 0.0, nb)
  m0 = mesh.ip(one, Qdp)
  st = dict(min=np.inf, max=-np.inf, relax=0, alpha=[])

  def euler(dp, Qdp):
    q = Qdp / dp
    emin, emax = q.min(axis=(1, 2)), q.max(axis=(1, 2))
    lo = np.array([emin[adj[e]].min() for e in range(mesh.ne)])[:, None, None]
    hi = np.array([emax[adj[e]].max() for e in range(mesh.ne)])[:, None, None]
    dps = dp - dt * mesh.div(dp[..., None] * u, True)
    qs, lo_r, hi_r = element_limiter(mesh.W * dps, (Qdp - dt * mesh.div(Qdp[..., None] * u, True)) / dps, lo, hi)
    st["relax"] += int(((lo - lo_r) > 1e-13).sum() + ((hi_r - hi) > 1e-13).sum())
    dpn = mesh.proj(dps)
    if scheme == "projector":
      return dpn, mesh.proj(qs * dps)
    qn, a = ta.assemble(qs, dps, np.broadcast_to(lo_r, n), np.broadcast_to(hi_r, n), K=K, limit=True) if scheme == "fct" \
        else ((ta.Sp @ ((ta.Sp.T @ ((mesh.W * dps * qs).reshape(-1))) / (ta.Sp.T @ (mesh.W * dps).reshape(-1)))).reshape(n), 1.0)
    st["alpha"].append(a)
    return dpn, qn * dpn

  for _ in range(int(round(T / dt))):
    d1, Q1 = euler(dp, Qdp)
    d2, Q2 = euler(d1, Q1)
    d2, Q2 = 0.75 * dp + 0.25 * d2, 0.75 * Qdp + 0.25 * Q2
    d3, Q3 = euler(d2, Q2)
    dp, Qdp = dp / 3 + 2 * d3 / 3, Qdp / 3 + 2 * Q3 / 3
    st["min"], st["max"] = min(st["min"], (Qdp / dp).min()), max(st["max"], (Qdp / dp).max())
  ex = q0fn(px, py, T, nb)
  err = Qdp / dp - ex
  return dict(min=st["min"], over=max(st["max"] - 1, 0.0), mass=abs(mesh.ip(one, Qdp) - m0) / m0,
              l2=np.sqrt(mesh.ip(err, err) / mesh.ip(ex, ex)), relax=st["relax"], alpha=float(np.mean(st["alpha"])) if st["alpha"] else 1.0)


def tracer_transport_checks():
  print("\n== L. tracer advected through a 2x2-element refined block (400 SSP-RK3 steps; slow) ==")
  def shape(kind, R):
    def fn(px, py, t, nb):
      dx = (px - 0.6 - t + nb / 2) % nb - nb / 2
      dy = (py - 2.4 - 0.5 * t + nb / 2) % nb - nb / 2
      r = np.hypot(dx, dy)
      return np.where(r < R, 0.5 * (1 + np.cos(np.pi * r / R)), 0.0) if kind == "bell" else (r < R).astype(float)
    return fn
  block = lambda x0, y0, h, lev: 2.0 <= x0 < 4.0 and 2.0 <= y0 < 4.0
  for name, fn in (("cosine bell, radius 2.0 coarse elements", shape("bell", 2.0)), ("cosine bell, radius 1.2", shape("bell", 1.2)), ("cylinder, radius 0.9", shape("cyl", 0.9))):
    print(f"  {name}")
    for label, scheme, ref in (("no refinement", "projector", None), ("refined, exact projector", "projector", block),
                               ("refined, flux-corrected", "fct", block), ("refined, low order only", "low", block)):
      r = tracer_transport(fn, 4.0, 0.01, scheme, ref)
      print(f"    {label:26s} min q {r['min']:+.1e}  max over 1 {r['over']:.1e}  mass drift {r['mass']:.0e}  L2 error {r['l2']:.3f}  mean alpha {r['alpha']:.2f}  bound relaxations {r['relax']}")


# ----------------------------------------------------------------------------
# The same construction on a cubed sphere
# ----------------------------------------------------------------------------
class SphereMesh(Mesh):
  """
  Unit cubed sphere with ne x ne elements per face, element-local metric as in HOMME/pySEs
  (flat bilinear patch through the corners, projected radially). Vectors are stored as
  (lon, lat) physical components, as pySEs stores them. Chosen elements are refined once.

  iso=True : children restrict the parent's flat patch (un-normalized sub-corners).
  iso=False: children are rebuilt from corners moved onto the sphere (what a lat/lon round trip does).
             Topology and constraint weights are unchanged; only the children's metric differs.
  Use odd ne with even npt so that no node sits on a pole.
  """
  def __init__(self, ne, npt, refine=(), iso=True):
    self.npt = npt
    self.x, self.w = gll(npt)
    self.D = deriv_matrix(self.x)
    n = npt - 1
    ang = np.linspace(-np.pi / 4, np.pi / 4, ne + 1)
    tn = np.tan(ang)
    # four equatorial faces with longitude increasing, then top and bottom: neighbouring faces meet with
    # swapped axes and with reversed edge directions, as on any cubed sphere
    frames = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
              ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0))]
    base = []
    for nrm, t1, t2 in frames:                           # t1 x t2 = outward normal on every face
      nrm, t1, t2 = np.array(nrm, float), np.array(t1, float), np.array(t2, float)
      for j in range(ne):
        for i in range(ne):
          c = np.array([nrm + tn[i + a] * t1 + tn[j + b] * t2 for b in (0, 1) for a in (0, 1)])
          base.append(c / np.linalg.norm(c, axis=1, keepdims=True))     # base corners sit on the sphere
    base = np.array(base)
    ckey = lambda p: tuple(np.round(p / np.linalg.norm(p), 9) + 0.0)
    refine = set(refine)
    corners, corners_iso, info = [], [], []              # info: (base id, child ix, child iy) or (base id, None, None)
    for b in range(len(base)):
      if b in refine:
        for cy in (0, 1):
          for cx in (0, 1):
            xs, ys = np.array([cx - 1.0, cx - 0.0]), np.array([cy - 1.0, cy - 0.0])
            sub = np.array([self._bilinear(base[b], np.array(xs[a]), np.array(ys[c]))[0] for c in (0, 1) for a in (0, 1)])
            corners_iso.append(sub)
            corners.append(sub if iso else sub / np.linalg.norm(sub, axis=1, keepdims=True))
            info.append((b, cx, cy))
      else:
        corners.append(base[b]); corners_iso.append(base[b]); info.append((b, None, None))
    self.ne = len(corners)
    XI, ETA = np.meshgrid(self.x, self.x, indexing="ij")
    pos_iso = np.zeros((self.ne, npt, npt, 3))
    self.pos = np.zeros((self.ne, npt, npt, 3))
    A3 = np.zeros((self.ne, npt, npt, 3, 2))
    for e in range(self.ne):
      Xi, _, _ = self._bilinear(corners_iso[e], XI, ETA)
      pos_iso[e] = Xi / np.linalg.norm(Xi, axis=-1, keepdims=True)       # used for topology and constraint weights only
      X, Xa, Xb = self._bilinear(corners[e], XI, ETA)
      r = np.linalg.norm(X, axis=-1, keepdims=True)
      p = X / r
      self.pos[e] = p
      A3[e, ..., 0] = (Xa - p * np.sum(p * Xa, axis=-1, keepdims=True)) / r
      A3[e, ..., 1] = (Xb - p * np.sum(p * Xb, axis=-1, keepdims=True)) / r
    self.lon = np.arctan2(self.pos[..., 1], self.pos[..., 0])
    self.lat = np.arcsin(np.clip(self.pos[..., 2], -1, 1))
    assert np.abs(np.abs(self.lat) - np.pi / 2).min() > 1e-6, "a node sits on a pole"
    e_lon = np.stack([-np.sin(self.lon), np.cos(self.lon), np.zeros_like(self.lon)], axis=-1)
    e_lat = np.stack([-np.sin(self.lat) * np.cos(self.lon), -np.sin(self.lat) * np.sin(self.lon), np.cos(self.lat)], axis=-1)
    E = np.stack([e_lon, e_lat], axis=-1)                # [..., xyz, (lon, lat)]
    self.A = np.einsum("eijcp,eijca->eijpa", E, A3)      # d(lon, lat physical)/d(ref): 2 x 2, as in pySEs
    self.J = np.linalg.det(self.A)
    assert self.J.min() > 0, "element orientation"
    self.Ainv = np.linalg.inv(self.A)
    self.W = self.J * self.w[None, :, None] * self.w[None, None, :]
    # ---- topology from positions; hanging edges from the refinement pattern
    elem_of_base = {info[e][0]: e for e in range(self.ne) if info[e][1] is None}
    bkeys = [[ckey(c) for c in base[b]] for b in range(len(base))]
    edge_corner = {(0, 0): (0, 2), (0, n): (1, 3), (1, 0): (0, 1), (1, n): (2, 3)}        # (axis, index) -> corner pair
    constraint, self.type2 = {}, []
    for e in range(self.ne):
      b, cx, cy = info[e]
      if cx is None:
        continue
      for (ax, idx, sgn) in [(0, 0, -1.0), (0, n, +1.0), (1, 0, -1.0), (1, n, +1.0)]:
        on_parent_boundary = (ax == 0 and idx == (n if cx == 1 else 0)) or (ax == 1 and idx == (n if cy == 1 else 0))
        if not on_parent_boundary:
          continue
        ka, kb = (bkeys[b][c] for c in edge_corner[(ax, idx)])
        nb = [o for o in range(len(base)) if o != b and ka in bkeys[o] and kb in bkeys[o]]
        assert len(nb) == 1
        if nb[0] in refine:
          continue                                       # both sides refined: an ordinary conforming edge
        m = elem_of_base[nb[0]]
        (axm, idxm), = [k for k, (c0, c1) in edge_corner.items() if {bkeys[nb[0]][c0], bkeys[nb[0]][c1]} == {ka, kb}]
        msl = (idxm, slice(None)) if axm == 0 else (slice(None), idxm)
        ssl = (idx, slice(None)) if ax == 0 else (slice(None), idx)
        pa, pb = pos_iso[m][msl][0], pos_iso[m][msl][-1]                 # master edge endpoints, in the master's own order
        ps = pos_iso[e][ssl]
        d = pb - pa
        cr = np.cross(ps, d)
        t = -np.sum(np.cross(ps, pa) * cr, axis=-1) / np.sum(cr * cr, axis=-1)   # position along the master's chord
        tau = 2 * t - 1
        Bm = lagrange(self.x, tau)
        for q in range(npt):
          ij = (idx, q) if ax == 0 else (q, idx)
          wts = np.zeros((npt, npt))
          if axm == 0:
            wts[idxm, :] = Bm[q]
          else:
            wts[:, idxm] = Bm[q]
          wts[np.abs(wts) < 1e-13] = 0.0
          constraint.setdefault((e,) + ij, (m, wts))
        self.type2.append(dict(master=m, slave=e, axis=ax, m_axis=axm, s_axis=ax, m_idx=idxm, s_idx=idx,
                               m_sign=(1.0 if idxm == n else -1.0), s_sign=sgn, tau0=tau[0], tau1=tau[-1]))
    self.constraint = constraint
    gid, self.ndof = {}, 0
    self.local_gid = -np.ones((self.ne, npt, npt), dtype=int)
    for e in range(self.ne):
      for i in range(npt):
        for j in range(npt):
          if (e, i, j) in constraint:
            continue
          k = ckey(pos_iso[e, i, j])
          if k not in gid:
            gid[k] = self.ndof
            self.ndof += 1
          self.local_gid[e, i, j] = gid[k]
    self._build_algebra()

  @staticmethod
  def _bilinear(c, xi, eta):
    """Flat bilinear patch through corners c[(-1,-1), (1,-1), (-1,1), (1,1)], and its two derivatives."""
    a, b, p, q = ((1 - xi) / 2)[..., None], ((1 + xi) / 2)[..., None], ((1 - eta) / 2)[..., None], ((1 + eta) / 2)[..., None]
    X = a * p * c[0] + b * p * c[1] + a * q * c[2] + b * q * c[3]
    return X, 0.5 * (p * (c[1] - c[0]) + q * (c[3] - c[2])), 0.5 * (a * (c[2] - c[0]) + b * (c[3] - c[1]))


def sphere_refinement_checks(rng):
  print("\n== M. the same identities on a cubed sphere (ne=3, npt=4, lon/lat vector components, Coriolis on) ==")
  kx = lambda v: np.stack([-v[..., 1], v[..., 0]], axis=-1)
  ne = 3
  # refine a face-interior element, a cube-corner element (hanging edges across two cube edges), and a pair across a cube edge
  patterns = {"no refinement": (), "interior + cube-corner + cube-edge elements": (4, 8, 9 + 2, 18 + 6)}
  for label, refine in patterns.items():
    for iso in ((True,) if not refine else (True, False)):
      m = SphereMesh(ne, 4, refine, iso=iso)
      n = m.W.shape
      one = np.ones(n)
      rnd = lambda: rng.standard_normal(n)
      Wf = m.W.flatten()
      f = m.proj(rnd())
      u = m.proj_vec(np.stack([rnd(), rnd()], axis=-1))
      scale = np.sqrt(m.ip(f, f) * m.ipv(u, u)) * m.npt**2
      gd0 = abs(m.ip(f, m.div(u)) + m.ipv(u, m.grad(f))) / scale
      gd1 = abs(m.ip(f, m.div(u, True)) + m.ipv(u, m.grad(f))) / scale
      h = 2.0 + 0.3 * m.proj(rnd())
      uu = m.proj_vec(0.3 * np.stack([rnd(), rnd()], axis=-1))
      B = 0.5 * np.sum(uu * uu, axis=-1) + h
      hu = h[..., None] * uu
      q = (m.vort(uu) + 2.0 * np.sin(m.lat)) / h
      E = m.ip(one, 0.5 * h * np.sum(uu * uu, axis=-1) + 0.5 * h * h)
      def tend(Fl, G):
        ht = -m.proj(m.div(Fl, True))
        ut = -m.proj_vec(q[..., None] * kx(Fl) + m.grad(G))
        return abs(m.ipv(hu, ut) + m.ip(B, ht)) / E, abs(m.ip(one, ht)) / m.ip(one, h)
      de_raw, _ = tend(hu, B)
      de_proj, dm = tend(m.proj_vec(hu), m.proj(B))
      ta = TracerAssembly(m)
      lo0, hi0 = np.zeros(n), np.ones(n)
      tr = dict(lo=0.0, hi=0.0, mass=0.0, one=0.0)
      for _ in range(50):
        dps = 1.0 + 0.3 * rng.random(n)
        qq = (rng.random(n) > 0.6) * rng.random(n)
        qn, _ = ta.assemble(qq, dps, lo0, hi0)
        tr["lo"], tr["hi"] = min(tr["lo"], qn.min()), max(tr["hi"], qn.max() - 1)
        tr["mass"] = max(tr["mass"], abs(m.ip(m.proj(dps), qn) - m.ip(dps, qq)) / m.ip(dps, qq))
        tr["one"] = max(tr["one"], np.abs(ta.assemble(one, dps, lo0, hi0)[0] - 1).max())
      # accuracy of the corrected divergence for a smooth field: solid-body rotation about a tilted axis is non-divergent
      ax_ = np.array([0.3, 0.2, 1.0]); ax_ /= np.linalg.norm(ax_)
      v3 = np.cross(ax_, m.pos)
      e_lon = np.stack([-np.sin(m.lon), np.cos(m.lon), np.zeros_like(m.lon)], axis=-1)
      e_lat = np.stack([-np.sin(m.lat) * np.cos(m.lon), -np.sin(m.lat) * np.sin(m.lon), np.cos(m.lat)], axis=-1)
      vs = np.stack([np.sum(v3 * e_lon, -1), np.sum(v3 * e_lat, -1)], axis=-1)
      phi = 1.0 + 0.2 * m.pos[..., 0] * m.pos[..., 2]
      dv = np.abs(m.proj(m.div(phi[..., None] * vs, True)) - np.sum(vs * m.grad(phi), axis=-1)).max()   # div(phi v) = v . grad(phi) exactly
      print(f"  {label}{'' if not refine else (', children restricted from parent' if iso else ', children rebuilt from own corners')}: "
            f"{m.ne} elements, {len(m.type2)} slave edges, area/4pi - 1 = {Wf.sum() / (4 * np.pi) - 1:+.1e}")
      print(f"    projector idempotent {np.abs(m.P @ m.P - m.P).max():.0e}, constants {np.abs(m.P @ np.ones(Wf.size) - 1).max():.0e}; "
            f"divergence theorem: uncorrected {gd0:.1e}, corrected {gd1:.1e}")
      print(f"    shallow water with Coriolis: dM/dt {dm:.1e}, dE/dt raw products {de_raw:.1e}, projected products {de_proj:.1e}")
      print(f"    tracer assembly: min q {tr['lo']:.1e}, max q - 1 {tr['hi']:.1e}, mass error {tr['mass']:.1e}, q=1 error {tr['one']:.1e}")
      print(f"    smooth-field check, max |div(phi v) - v.grad(phi)| after projection: {dv:.2e}")
  print("  shallow water on the refined sphere, RK4 to T=0.2 (drift in mass, energy):")
  m = SphereMesh(ne, 4, patterns["interior + cube-corner + cube-edge elements"])
  n = m.W.shape
  one = np.ones(n)
  for dt in (0.01, 0.005, 0.0025):
    h = m.proj(1.0 + 0.1 * np.cos(m.lat) * np.sin(m.lon) * np.sin(m.lat))
    u = m.proj_vec(np.stack([0.2 * np.cos(m.lat) + 0.05 * np.sin(m.lat) * np.cos(m.lon), 0.05 * np.sin(2 * m.lon) * np.cos(m.lat)], axis=-1))
    def rhs(h, u):
      B = m.proj(0.5 * np.sum(u * u, axis=-1) + h)
      Fl = m.proj_vec(h[..., None] * u)
      q = (m.vort(u) + 2.0 * np.sin(m.lat)) / h
      return -m.proj(m.div(Fl, True)), -m.proj_vec(q[..., None] * kx(Fl) + m.grad(B))
    dg = lambda h, u: (m.ip(one, h), m.ip(one, 0.5 * h * np.sum(u * u, axis=-1) + 0.5 * h * h))
    m0, e0 = dg(h, u)
    for _ in range(int(round(0.2 / dt))):
      k1 = rhs(h, u); k2 = rhs(h + dt / 2 * k1[0], u + dt / 2 * k1[1]); k3 = rhs(h + dt / 2 * k2[0], u + dt / 2 * k2[1]); k4 = rhs(h + dt * k3[0], u + dt * k3[1])
      h = h + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); u = u + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    m1, e1 = dg(h, u)
    print(f"    dt={dt:<7}: mass {abs(m1 - m0) / m0:.1e}, energy {abs(e1 - e0) / e0:.1e}")


def sphere_accuracy_checks():
  """Accuracy on the refined sphere: what the conservative edge treatment costs pointwise, and whether the solution notices."""
  print("\n== N. accuracy on the refined sphere (slow: about two minutes) ==")
  kx = lambda v: np.stack([-v[..., 1], v[..., 0]], axis=-1)

  def div_error(m, correct):
    ax_ = np.array([0.3, 0.2, 1.0]); ax_ /= np.linalg.norm(ax_)
    v3 = np.cross(ax_, m.pos)                            # solid-body rotation: non-divergent
    e_lon = np.stack([-np.sin(m.lon), np.cos(m.lon), np.zeros_like(m.lon)], axis=-1)
    e_lat = np.stack([-np.sin(m.lat) * np.cos(m.lon), -np.sin(m.lat) * np.sin(m.lon), np.cos(m.lat)], axis=-1)
    vs = np.stack([np.sum(v3 * e_lon, -1), np.sum(v3 * e_lat, -1)], axis=-1)
    phi = 1.0 + 0.2 * m.pos[..., 0] * m.pos[..., 2]
    exact = np.sum(v3 * (0.2 * np.stack([m.pos[..., 2], np.zeros_like(phi), m.pos[..., 0]], -1)), axis=-1)   # div(phi v) = v . grad(phi)
    return np.abs(m.proj(m.div(phi[..., None] * vs, correct)) - exact).max()

  def tc2(m, T=0.3, dt=0.005, conservative=True):
    Om, u0 = 1.0, 0.3                                    # Williamson test 2 on the unit sphere, g = 1
    n = m.W.shape
    hex_ = 1.0 - (Om * u0 + 0.5 * u0**2) * np.sin(m.lat)**2
    h, u = m.proj(hex_), m.proj_vec(np.stack([u0 * np.cos(m.lat), np.zeros(n)], axis=-1))
    def rhs(h, u):
      B, Fl = 0.5 * np.sum(u * u, axis=-1) + h, h[..., None] * u
      if conservative:
        B, Fl = m.proj(B), m.proj_vec(Fl)
      q = (m.vort(u) + 2.0 * Om * np.sin(m.lat)) / h
      return -m.proj(m.div(Fl, conservative)), -m.proj_vec(q[..., None] * kx(Fl) + m.grad(B))
    for _ in range(int(round(T / dt))):
      k1 = rhs(h, u); k2 = rhs(h + dt / 2 * k1[0], u + dt / 2 * k1[1]); k3 = rhs(h + dt / 2 * k2[0], u + dt / 2 * k2[1]); k4 = rhs(h + dt * k3[0], u + dt * k3[1])
      h = h + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); u = u + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return np.abs(h - hex_).max()

  for ne in (3, 5, 7):
    refine = (ne * ne // 2, ne * ne - 1)                 # a face-centre element and a cube-corner element
    plain, iso, own = SphereMesh(ne, 4, ()), SphereMesh(ne, 4, refine), SphereMesh(ne, 4, refine, iso=False)
    print(f"  ne={ne}: max divergence error of a smooth field: unrefined {div_error(plain, True):.2e} | refined, corrected {div_error(iso, True):.2e} "
          f"(uncorrected {div_error(iso, False):.2e}) | children rebuilt from own corners, corrected {div_error(own, True):.2e}")
    print(f"        steady shallow-water flow, max height error at T=0.3: unrefined {tc2(plain):.2e} | refined, conservative {tc2(iso):.2e} | refined, uncorrected {tc2(iso, conservative=False):.2e}")


if __name__ == "__main__":
  rng = np.random.default_rng(0)
  center = lambda x0, y0, h, lev: (x0, y0) == (1.0, 1.0)
  checks(Mesh(3, 4, None), rng, "conforming 3x3")
  checks(Mesh(3, 4, center), rng, "one refined element")
  checks(Mesh(3, 5, center), rng, "one refined element, odd npt")
  pair = lambda x0, y0, h, lev: lev == 0 and (x0, y0) in [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0)]
  checks(Mesh(4, 4, pair), rng, "L-shaped refined patch")

  def two_level(x0, y0, h, lev):
    if lev == 0:
      return 1.0 <= x0 < 3.0 and 1.0 <= y0 < 3.0
    return h == 0.5 and 1.5 <= x0 < 2.5 and 1.5 <= y0 < 2.5
  checks(Mesh(4, 4, two_level, levels=2), rng, "two refinement levels")

  print("\n== shallow water, one refined element, npt=4: drift over T=0.4 ==")
  mesh = Mesh(3, 4, center)
  for projected in (False, True):
    for dt in (0.02, 0.01, 0.005):
      dm, de = swe_run(mesh, dt, int(round(0.4 / dt)), projected)
      print(f"  projected products={projected!s:5s} dt={dt:6.3f}  mass drift {dm:.2e}  energy drift {de:.2e}")
  extra_checks(np.random.default_rng(1))
  sphere_checks(np.random.default_rng(2))
  lumped_checks(np.random.default_rng(5))
  own_polynomial_check(np.random.default_rng(7))
  tracer_assembly_checks(np.random.default_rng(9))
  sphere_refinement_checks(np.random.default_rng(13))
  import sys
  if "--transport" in sys.argv:
    tracer_transport_checks()
  if "--sphere" in sys.argv:
    sphere_accuracy_checks()
