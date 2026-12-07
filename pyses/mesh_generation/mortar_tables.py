"""
Host-side (NumPy) topology and lookup tables for 2:1 non-conforming meshes.

A *hanging edge* is a coarse element edge (the **master**) whose neighbour
across it is two elements one level finer (the two **slaves**). Every node on
a slave edge is *constrained*: its value is the master edge polynomial
evaluated at that point. See ``docs/mortar_amr_handoff.md`` (sections 2-4)
for the mathematics and the meaning of every table built here.

Nothing in this module runs inside jitted code. It is pure NumPy, and it
must not import from ``operations_2d`` (``horizontal_grid`` imports it).

Conventions
-----------
Element-local nodes are indexed ``(elem, i, j)``. GLL points are stored in
descending order (``gll_points[0] == +1``), so we use the edge parameter
``sigma = (1 - x) / 2``, which increases with the node index. Edges follow
``mesh_definitions``: ``TOP_EDGE`` is ``j = 0`` from vertex 0 to vertex 1,
``LEFT_EDGE`` is ``i = 0`` from vertex 0 to vertex 2, ``RIGHT_EDGE`` is
``i = npt - 1`` from vertex 1 to vertex 3, ``BOTTOM_EDGE`` is ``j = npt - 1``
from vertex 2 to vertex 3. Edge nodes are listed in increasing free index,
which runs from the edge's first vertex to its second.
"""
from math import comb

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .mesh_definitions import TOP_EDGE, LEFT_EDGE, RIGHT_EDGE, BOTTOM_EDGE
from .spectral import init_spectral

EDGES = (TOP_EDGE, LEFT_EDGE, RIGHT_EDGE, BOTTOM_EDGE)
# (first vertex, second vertex) of each edge, as in ``mesh.edge_to_vert``
# (not imported: ``mesh`` imports ``horizontal_grid``, which imports this module)
EDGE_VERTS = {TOP_EDGE: (0, 1), LEFT_EDGE: (0, 2), RIGHT_EDGE: (1, 3), BOTTOM_EDGE: (2, 3)}


def edge_node_indices(edge_id, npt):
  """
  Element-local ``(i, j)`` indices of the nodes on one element edge.

  Parameters
  ----------
  edge_id : int
      Edge id from ``mesh_definitions``.
  npt : int
      Number of GLL points per element edge.

  Returns
  -------
  i_idx, j_idx : np.ndarray, shape (npt,)
      Node indices, ordered from the edge's first vertex to its second.
  normal_axis : int
      The reference axis normal to the edge (0 for ``alpha``, 1 for ``beta``);
      equivalently, the contravariant component that crosses it.
  """
  k = np.arange(npt)
  last = np.full(npt, npt - 1)
  first = np.zeros(npt, dtype=np.int64)
  if edge_id == TOP_EDGE:
    return k, first, 1
  if edge_id == LEFT_EDGE:
    return first, k, 0
  if edge_id == RIGHT_EDGE:
    return last, k, 0
  if edge_id == BOTTOM_EDGE:
    return k, last, 1
  raise ValueError(f"unknown edge id {edge_id}")


def outward_signs(npt):
  """
  Outward signs of the low- and high-index element sides.

  Derived from the GLL summation-by-parts identity
  ``W D + (W D)^T = diag(s_low, 0, ..., 0, s_high)`` so that no assumption
  about the ordering of the GLL points is made.

  Returns
  -------
  s_low, s_high : float
      Outward sign of the side with node index 0 and with node index ``npt - 1``.
  """
  spectrals = init_spectral(npt)
  WD = spectrals["gll_weights"][:, None] * spectrals["deriv"]
  bnd = WD + WD.T
  s_low, s_high = np.rint(bnd[0, 0]), np.rint(bnd[-1, -1])
  assert abs(bnd[0, 0] - s_low) < 1e-12 and abs(bnd[-1, -1] - s_high) < 1e-12
  assert {s_low, s_high} == {-1.0, 1.0}
  return float(s_low), float(s_high)


def edge_outward_sign(edge_id, npt):
  """
  Outward sign of the normal contravariant flux on one element edge.

  Returns
  -------
  float
      ``+1`` or ``-1``.
  """
  s_low, s_high = outward_signs(npt)
  return s_low if edge_id in (TOP_EDGE, LEFT_EDGE) else s_high


def lagrange_matrix(nodes, x):
  """
  Lagrange basis evaluation matrix.

  Parameters
  ----------
  nodes : np.ndarray, shape (n,)
  x : np.ndarray, shape (m,)

  Returns
  -------
  np.ndarray, shape (m, n)
      ``B[q, k] = ell_k(x_q)``.
  """
  x = np.atleast_1d(np.asarray(x, dtype=np.float64))
  B = np.ones((x.size, nodes.size))
  for k in range(nodes.size):
    for m in range(nodes.size):
      if m != k:
        B[:, k] *= (x - nodes[m]) / (nodes[k] - nodes[m])
  return B


def bernstein_matrix(degree, s):
  """
  Degree-``degree`` Bernstein basis on ``[0, 1]``.

  Returns
  -------
  np.ndarray, shape (m, degree + 1)
      ``B[q, j] = C(d, j) s_q^j (1 - s_q)^(d - j)``; non-negative, rows sum to one.
  """
  s = np.atleast_1d(np.asarray(s, dtype=np.float64))
  return np.stack([comb(degree, j) * s**j * (1 - s)**(degree - j) for j in range(degree + 1)], axis=-1)


def cluster_points(points, tol, boxsize=None):
  """
  Label points that coincide to within ``tol``.

  Parameters
  ----------
  points : np.ndarray, shape (n, d)
  tol : float
  boxsize : np.ndarray, shape (d,), optional
      Periodic box lengths; points are wrapped into ``[0, boxsize)``.

  Returns
  -------
  np.ndarray, shape (n,)
      Cluster labels, numbered in order of first appearance.
  """
  pts = np.asarray(points, dtype=np.float64)
  if boxsize is not None:
    boxsize = np.asarray(boxsize, dtype=np.float64)
    pts = np.mod(pts, boxsize)
    pts = np.where(pts >= boxsize, 0.0, pts)
  tree = cKDTree(pts, boxsize=boxsize)
  pairs = tree.query_pairs(tol, output_type="ndarray")
  n = pts.shape[0]
  graph = coo_matrix((np.ones(pairs.shape[0]), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
  _, labels = connected_components(graph, directed=False)
  _, first = np.unique(labels, return_index=True)
  order = np.argsort(first)
  renumber = np.empty_like(order)
  renumber[order] = np.arange(order.size)
  return renumber[labels]


def init_mortar_topology(corner_keys,
                         edge_mid_keys,
                         node_keys,
                         npt,
                         boxsize=None):
  """
  Classify every element edge and constrain the nodes of hanging edges.

  The inputs are *keys*: positions in any space where coincident points of
  the mesh coincide (unit-sphere Cartesian positions on the sphere, logical
  coordinates on a periodic plane). They must come from isoparametric child
  maps, so that coincidences are exact up to roundoff.

  Parameters
  ----------
  corner_keys : np.ndarray, shape (nelem, 4, d)
      Element corners in ``mesh_definitions`` vertex order.
  edge_mid_keys : np.ndarray, shape (nelem, 4, d)
      Midpoint of each element edge, indexed by edge id.
  node_keys : np.ndarray, shape (nelem, npt, npt, d)
      Every GLL node.
  npt : int
      Number of GLL points per element edge.
  boxsize : np.ndarray, shape (d,), optional
      Periodic box lengths of the key space.

  Returns
  -------
  dict
      ``hanging``: list of ``(master_elem, master_edge, slave_elem, slave_edge,
      sigma0, sigma1)``, where ``sigma0`` and ``sigma1`` are the master edge
      parameters of the slave edge's first and last node.
      ``constraints``: dict ``(e, i, j) -> (master_elem, master_edge, weights[npt])``.
      ``gid``: ``(nelem, npt, npt)`` int array of global DOF ids, ``-1`` on
      constrained nodes. ``ndof``: number of global DOFs.
      ``all_node_cluster``: ``(nelem, npt, npt)`` coincidence labels including
      constrained nodes. ``npt``.

  Raises
  ------
  ValueError
      If an edge is neither conforming nor part of a 2:1 hanging edge (edge
      balance violated), or if a constraint would chain.
  """
  nelem = corner_keys.shape[0]
  d = corner_keys.shape[-1]
  spectrals = init_spectral(npt)
  sigma = (1.0 - spectrals["gll_points"]) / 2.0

  # characteristic length in key space, for coincidence tolerances
  edge_len = np.linalg.norm(corner_keys[:, [1, 2, 3, 3], :] - corner_keys[:, [0, 0, 1, 2], :], axis=-1)
  if boxsize is not None:
    diff = corner_keys[:, [1, 2, 3, 3], :] - corner_keys[:, [0, 0, 1, 2], :]
    diff = diff - np.asarray(boxsize) * np.rint(diff / np.asarray(boxsize))
    edge_len = np.linalg.norm(diff, axis=-1)
  tol = 1e-7 * edge_len.min()
  assert tol > 0, "degenerate element"

  # vertices: corners and edge midpoints, clustered together
  pts = np.concatenate([corner_keys.reshape(-1, d), edge_mid_keys.reshape(-1, d)], axis=0)
  labels = cluster_points(pts, tol, boxsize=boxsize)
  corner_vid = labels[:nelem * 4].reshape(nelem, 4)
  mid_vid = labels[nelem * 4:].reshape(nelem, 4)

  edge_ends = {}
  for e in range(nelem):
    for edge in EDGES:
      v0, v1 = EDGE_VERTS[edge]
      a, b = corner_vid[e, v0], corner_vid[e, v1]
      if a == b:
        raise ValueError(f"element {e} edge {edge} has coincident endpoints")
      edge_ends[(e, edge)] = (a, b, mid_vid[e, edge])

  by_full = {}
  by_pair = {}
  for key, (a, b, m) in edge_ends.items():
    by_full.setdefault((min(a, b), m, max(a, b)), []).append(key)
    by_pair.setdefault((min(a, b), max(a, b)), []).append(key)

  unmatched = set()
  for full, keys in by_full.items():
    if len(keys) == 2:
      continue
    if len(keys) > 2:
      raise ValueError(f"edge shared by {len(keys)} elements: {keys}")
    unmatched.add(keys[0])

  hanging = []
  classified = set()
  for key in sorted(unmatched):
    a, b, m = edge_ends[key]
    halves = []
    for (p, q) in ((a, m), (m, b)):
      cands = [k for k in by_pair.get((min(p, q), max(p, q)), []) if k in unmatched and k != key]
      if len(cands) != 1:
        halves = None
        break
      halves.append(cands[0])
    if halves is None:
      continue
    classified.add(key)
    master_sigma = {a: 0.0, m: 0.5, b: 1.0}
    for skey in halves:
      p, q, _ = edge_ends[skey]
      hanging.append((key[0], key[1], skey[0], skey[1], master_sigma[p], master_sigma[q]))
      classified.add(skey)
  leftover = unmatched - classified
  if leftover:
    raise ValueError("2:1 edge balance violated (or the mesh is not a quadtree of a conforming mesh); "
                     f"unclassified element edges: {sorted(leftover)[:8]}")
  master_edges = {(h[0], h[1]) for h in hanging}
  slave_edges = {(h[2], h[3]) for h in hanging}
  if master_edges & slave_edges:
    raise ValueError("an edge is both a master and a slave: edge balance violated")

  # constraints; a fine corner can lie on two slave edges, checked below
  candidates = {}
  for (me, medge, se, sedge, s0, s1) in hanging:
    si, sj, _ = edge_node_indices(sedge, npt)
    tau = s0 + (s1 - s0) * sigma
    wts = lagrange_matrix(sigma, tau)
    wts[np.abs(wts) < 1e-13] = 0.0
    near_one = np.abs(wts - 1.0) < 1e-13
    wts[near_one] = 1.0
    for q in range(npt):
      node = (se, int(si[q]), int(sj[q]))
      candidates.setdefault(node, []).append((me, medge, wts[q]))

  flat_keys = node_keys.reshape(-1, d)
  all_cluster = cluster_points(flat_keys, tol, boxsize=boxsize).reshape(nelem, npt, npt)
  constraints = {}
  for node, rows in candidates.items():
    for other in rows[1:]:
      if not _same_constraint(rows[0], other, npt, all_cluster):
        raise ValueError(f"node {node} receives two different constraints")
    constraints[node] = rows[0]

  # nodes of master edges must not be constrained (no chains)
  for (me, medge) in master_edges:
    mi, mj, _ = edge_node_indices(medge, npt)
    for q in range(npt):
      if (me, int(mi[q]), int(mj[q])) in constraints:
        raise ValueError("chained constraint: a master edge node is itself constrained")

  constrained_mask = np.zeros((nelem, npt, npt), dtype=bool)
  for (e, i, j) in constraints:
    constrained_mask[e, i, j] = True
  free = np.flatnonzero(~constrained_mask.reshape(-1))
  free_labels = cluster_points(flat_keys[free], tol, boxsize=boxsize)
  gid = -np.ones(nelem * npt * npt, dtype=np.int64)
  gid[free] = free_labels
  gid = gid.reshape(nelem, npt, npt)
  return {"hanging": hanging,
          "constraints": constraints,
          "gid": gid,
          "ndof": int(free_labels.max()) + 1 if free.size else 0,
          "all_node_cluster": all_cluster,
          "npt": npt}


def _same_constraint(c0, c1, npt, cluster):
  """
  Check that two constraint rows define the same linear functional of master nodes.

  Rows on different master edges can only agree if both are unit rows on
  coincident master nodes (a fine corner at a shared master endpoint).
  """
  (m0, e0, w0), (m1, e1, w1) = c0, c1
  if (m0, e0) == (m1, e1):
    return np.allclose(w0, w1, atol=1e-13)
  i0, j0, _ = edge_node_indices(e0, npt)
  i1, j1, _ = edge_node_indices(e1, npt)
  k0, k1 = np.flatnonzero(w0), np.flatnonzero(w1)
  if k0.size != 1 or k1.size != 1:
    return False
  if not (np.isclose(w0[k0[0]], 1.0) and np.isclose(w1[k1[0]], 1.0)):
    return False
  return cluster[m0, i0[k0[0]], j0[k0[0]]] == cluster[m1, i1[k1[0]], j1[k1[0]]]


def coincidence_pairs(labels, mask=None):
  """
  Flat redundancy list from node coincidence labels.

  Parameters
  ----------
  labels : np.ndarray, shape (nelem, npt, npt)
      Coincidence labels; ``-1`` entries are skipped.
  mask : np.ndarray of bool, same shape, optional
      Only nodes where ``mask`` is true take part.

  Returns
  -------
  list of tuple
      ``((target_elem, target_i, target_j), (source_elem, source_i, source_j))``
      for every ordered pair of distinct coincident nodes, in the flat format of
      ``init_assembly_local``.
  """
  lab = labels.copy()
  if mask is not None:
    lab = np.where(mask, lab, -1)
  flat = lab.reshape(-1)
  order = np.argsort(flat, kind="stable")
  sorted_labels = flat[order]
  bounds = np.flatnonzero(np.diff(sorted_labels)) + 1
  groups = np.split(order, bounds)
  shape = labels.shape
  pairs = []
  for g in groups:
    if g.size < 2 or flat[g[0]] < 0:
      continue
    idx = [tuple(int(v) for v in np.unravel_index(k, shape)) for k in g]
    for a in idx:
      for b in idx:
        if a != b:
          pairs.append((a, b))
  return pairs


def init_mortar_tables(topology, mass_matrix):
  """
  Build every array of ``grid["mortar"]`` (handoff section 4), in NumPy.

  Parameters
  ----------
  topology : dict
      Output of :func:`init_mortar_topology`.
  mass_matrix : np.ndarray, shape (nelem, npt, npt)
      Local, unassembled mass ``W = J w_i w_j``; must be the array the grid
      stores as ``grid["mass_matrix"]``.

  Returns
  -------
  tables : dict
      The ``grid["mortar"]`` entries (index triples as lists of three int arrays).
  unconstrained_pairs : list
      Coincidences among unconstrained nodes, flat format; becomes ``assembly_triple``.
  mass_matrix_denominator : np.ndarray, shape (nelem, npt, npt)
      ``1 / M_gg`` on unconstrained copies of non-interface DOFs, 0 on interface
      copies and on constrained nodes.
  """
  npt = topology["npt"]
  gid = topology["gid"]
  constraints = topology["constraints"]
  hanging = topology["hanging"]
  W = np.asarray(mass_matrix, dtype=np.float64)
  nelem = W.shape[0]
  spectrals = init_spectral(npt)
  x, w = spectrals["gll_points"], spectrals["gll_weights"]
  sigma = (1.0 - x) / 2.0
  degree = npt - 1

  def triple(idx_list, shape):
    arr = np.asarray(idx_list, dtype=np.int64).reshape(shape + (3,))
    return [arr[..., 0].copy(), arr[..., 1].copy(), arr[..., 2].copy()]

  # ---- master edges, interface DOFs Gamma
  master_list = []
  master_pos = {}
  for (me, medge, *_rest) in hanging:
    if (me, medge) not in master_pos:
      master_pos[(me, medge)] = len(master_list)
      master_list.append((me, medge))
  master_nodes = []
  gamma_of_gid = {}
  gamma_idx = []
  for (me, medge) in master_list:
    mi, mj, _ = edge_node_indices(medge, npt)
    nodes = [(me, int(mi[q]), int(mj[q])) for q in range(npt)]
    master_nodes.append(nodes)
    for node in nodes:
      g = int(gid[node])
      assert g >= 0
      if g not in gamma_of_gid:
        gamma_of_gid[g] = len(gamma_idx)
        gamma_idx.append(node)
  n_gamma = len(gamma_idx)

  # ---- constrained nodes
  slave_nodes = sorted(constraints)
  n_s = len(slave_nodes)
  master_idx = np.zeros((n_s, npt, 3), dtype=np.int64)
  interp_weights = np.zeros((n_s, npt))
  for k, node in enumerate(slave_nodes):
    me, medge, wts = constraints[node]
    master_idx[k] = np.asarray(master_nodes[master_pos[(me, medge)]])
    interp_weights[k] = wts

  # ---- global mass: diagonal over all DOFs, dense block on Gamma
  ndof = topology["ndof"]
  diag = np.zeros(ndof)
  np.add.at(diag, gid[gid >= 0], W[gid >= 0])
  M_gg = np.zeros((n_gamma, n_gamma))
  for g, k in gamma_of_gid.items():
    M_gg[k, k] = diag[g]
  for k, node in enumerate(slave_nodes):
    gam = np.array([gamma_of_gid[int(gid[tuple(m)])] for m in master_idx[k]])
    a = interp_weights[k]
    M_gg[np.ix_(gam, gam)] += W[node] * np.outer(a, a)
  gamma_mass_inv = np.linalg.inv(M_gg) if n_gamma else np.zeros((0, 0))

  is_gamma_gid = np.zeros(ndof, dtype=bool)
  is_gamma_gid[list(gamma_of_gid)] = True
  free = gid >= 0
  denom = np.zeros_like(W)
  interior_copy = free & ~is_gamma_gid[np.where(free, gid, 0)]
  denom[interior_copy] = 1.0 / diag[gid[interior_copy]]

  gamma_copy_mask = free & is_gamma_gid[np.where(free, gid, 0)]
  copy_nodes = np.argwhere(gamma_copy_mask)
  gamma_copy_dof = np.array([gamma_of_gid[int(gid[tuple(n)])] for n in copy_nodes], dtype=np.int64)

  # ---- flux correction
  xg, wg = np.polynomial.legendre.leggauss(npt + 1)
  Bg = lagrange_matrix(x, xg)
  A1 = Bg.T @ (wg[:, None] * Bg)
  fc_A1_minus_w = A1 - np.diag(w)
  n_me = len(master_list)
  fc_master_idx = np.zeros((n_me, npt, 3), dtype=np.int64)
  fc_master_axis = np.zeros(n_me, dtype=np.int64)
  fc_master_sign = np.zeros(n_me)
  for k, (me, medge) in enumerate(master_list):
    fc_master_idx[k] = np.asarray(master_nodes[k])
    fc_master_axis[k] = edge_node_indices(medge, npt)[2]
    fc_master_sign[k] = edge_outward_sign(medge, npt)
  n_se = len(hanging)
  fc_slave_idx = np.zeros((n_se, npt, 3), dtype=np.int64)
  fc_slave_axis = np.zeros(n_se, dtype=np.int64)
  fc_slave_sign = np.zeros(n_se)
  fc_slave_master = np.zeros(n_se, dtype=np.int64)
  fc_C = np.zeros((n_se, npt, npt))
  sigma_g = (1.0 - xg) / 2.0          # Gauss points as slave edge parameters
  for k, (me, medge, se, sedge, s0, s1) in enumerate(hanging):
    si, sj, ax = edge_node_indices(sedge, npt)
    fc_slave_idx[k] = np.stack([np.full(npt, se), si, sj], axis=-1)
    fc_slave_axis[k] = ax
    fc_slave_sign[k] = edge_outward_sign(sedge, npt)
    fc_slave_master[k] = master_pos[(me, medge)]
    tau = s0 + (s1 - s0) * sigma_g                       # master edge parameter
    Bm = lagrange_matrix(x, 1.0 - 2.0 * tau)
    fc_C[k] = abs(s1 - s0) * (Bg.T @ (wg[:, None] * Bm))

  # ---- tracer assembly (Bernstein unknowns on master edges)
  R = bernstein_matrix(degree, sigma)                    # R[l, j] = beta_j(sigma_l)
  ta_bern_from_nodal = np.linalg.inv(R)
  slaves_of_master = [[] for _ in range(n_me)]
  for (me, medge, se, sedge, s0, s1) in hanging:
    slaves_of_master[master_pos[(me, medge)]].append((se, sedge, s0, s1))
  n_dep = 3 * npt - 2
  ta_edge_gamma = np.zeros((n_me, npt), dtype=np.int64)
  ta_node_idx = np.zeros((n_me, n_dep, 3), dtype=np.int64)
  ta_weights = np.zeros((n_me, n_dep, npt))
  ta_dependent_mask = np.zeros_like(W)
  for k in range(n_me):
    nodes = master_nodes[k]
    ta_edge_gamma[k] = [gamma_of_gid[int(gid[n])] for n in nodes]
    dep, s_pos = list(nodes[1:-1]), list(sigma[1:-1])
    assert len(slaves_of_master[k]) == 2
    for (se, sedge, s0, s1) in slaves_of_master[k]:
      si, sj, _ = edge_node_indices(sedge, npt)
      dep += [(se, int(si[q]), int(sj[q])) for q in range(npt)]
      s_pos += list(s0 + (s1 - s0) * sigma)
    ta_node_idx[k] = np.asarray(dep)
    bw = bernstein_matrix(degree, np.asarray(s_pos))
    bw[np.abs(bw) < 1e-15] = 0.0
    ta_weights[k] = bw
    for n in dep:
      ta_dependent_mask[n] = 1.0
  # A slave corner on two hanging edges is listed under both master edges, with
  # the same unit weight on the same corner unknown. Restriction must count it once.
  multiplicity = np.zeros_like(W)
  for k in range(n_me):
    for n in ta_node_idx[k]:
      multiplicity[tuple(n)] += 1.0
  ta_multiplicity = multiplicity[ta_node_idx[..., 0], ta_node_idx[..., 1], ta_node_idx[..., 2]]
  ta_restrict_weights = ta_weights / np.maximum(ta_multiplicity, 1.0)[..., None]

  # ---- min/max triple: all coincidences, plus node q <-> node q across each hanging edge
  minmax_pairs = coincidence_pairs(topology["all_node_cluster"])
  for k, (me, medge, se, sedge, s0, s1) in enumerate(hanging):
    for q in range(npt):
      a = tuple(int(v) for v in fc_master_idx[fc_slave_master[k], q])
      b = tuple(int(v) for v in fc_slave_idx[k, q])
      minmax_pairs += [(a, b), (b, a)]
  minmax_pairs = sorted(set(minmax_pairs))

  unconstrained_pairs = coincidence_pairs(np.where(gid >= 0, gid, -1))

  tables = {
      "slave_idx": triple(slave_nodes, (n_s,)),
      "master_idx": _split(master_idx),
      "interp_weights": interp_weights,
      "slave_mask": _mask_from(slave_nodes, W.shape),
      "gamma_idx": triple(gamma_idx, (n_gamma,)),
      "gamma_copy_idx": _split(copy_nodes),
      "gamma_copy_dof": gamma_copy_dof,
      "gamma_mass_inv": gamma_mass_inv,
      "fc_master_idx": _split(fc_master_idx),
      "fc_master_axis": fc_master_axis,
      "fc_master_sign": fc_master_sign,
      "fc_slave_idx": _split(fc_slave_idx),
      "fc_slave_axis": fc_slave_axis,
      "fc_slave_sign": fc_slave_sign,
      "fc_slave_master": fc_slave_master,
      "fc_C": fc_C,
      "fc_A1_minus_w": fc_A1_minus_w,
      "minmax_triple": _pairs_to_triple(minmax_pairs),
      "ta_edge_gamma": ta_edge_gamma,
      "ta_node_idx": _split(ta_node_idx),
      "ta_weights": ta_weights,
      "ta_restrict_weights": ta_restrict_weights,
      "ta_dependent_mask": ta_dependent_mask,
      "ta_bern_from_nodal": ta_bern_from_nodal,
  }
  return tables, unconstrained_pairs, denom


def _split(nodes):
  """
  The three index components of ``nodes[..., 3]``, each contiguous.

  Strided column views would reach torch as strided tensors, and Inductor's
  2-D tiled CPU scatter (torch 2.12) mis-addresses strided index inputs:
  the mortar tracer assembly then gave wrong sums and corrupted the heap.
  """
  return [np.ascontiguousarray(nodes[..., k]) for k in range(3)]


def _mask_from(nodes, shape):
  mask = np.zeros(shape)
  for n in nodes:
    mask[n] = 1.0
  return mask


def _pairs_to_triple(pairs):
  """``(data, rows, cols)`` in the layout of ``init_assembly_local``: rows = source, cols = target."""
  rows = [[], [], []]
  cols = [[], [], []]
  for (t, s) in pairs:
    for k in range(3):
      rows[k].append(s[k])
      cols[k].append(t[k])
  return (np.ones(len(pairs)),
          [np.asarray(r, dtype=np.int64) for r in rows],
          [np.asarray(c, dtype=np.int64) for c in cols])
