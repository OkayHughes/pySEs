"""
Shared helpers for the mortar AMR tests: refined pySEs grids built on the same
patterns as ``tests/reference_implementations/mortar_reference.py``, and the
element map between the two.

The reference ``Mesh(nb, npt, refine_fn, levels)`` lives on the logical square
``[0, nb)^2``; ``init_refined_periodic_plane(nb, nb, npt, ..., length = nb,
origin = (0, 0), warp = sinusoidal_warp(nb, nb, 0.08))`` builds the same mesh.
Node ``(i, j)`` of an element is the same point in both (pySEs stores GLL points
in descending order, and its ``s = (1 - alpha) / 2`` equals the reference's
``(xi + 1) / 2``).
"""
import numpy as np

from pyses.mesh_generation.refinement import init_refined_periodic_plane, sinusoidal_warp
from ..reference_implementations import mortar_reference as mr

WARP_AMP = 0.08


def _center(x0, y0, h, lev):
  return (x0, y0) == (1.0, 1.0)


def _l_shape(x0, y0, h, lev):
  return lev == 0 and (x0, y0) in [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0)]


def _two_level(x0, y0, h, lev):
  if lev == 0:
    return 1.0 <= x0 < 3.0 and 1.0 <= y0 < 3.0
  return h == 0.5 and 1.5 <= x0 < 2.5 and 1.5 <= y0 < 2.5


def _two_level_levels():
  levels = {}
  # roots (l, m) = (1, 1), (2, 1), (1, 2), (2, 2) -> ids m * 4 + l; the level-2
  # block is the quadrant of each root that touches the centre (2, 2)
  for root, (qx, qy) in {5: (1, 1), 6: (0, 1), 9: (1, 0), 10: (0, 0)}.items():
    arr = np.ones((4, 4), dtype=int)
    arr[2 * qx:2 * qx + 2, 2 * qy:2 * qy + 2] = 2
    levels[root] = arr
  return levels


# name -> (nb, npt, reference refine_fn, reference levels, pySEs levels, n_Gamma)
PATTERNS = {
    "conforming": (3, 4, None, 1, {}, 0),
    "one_refined": (3, 4, _center, 1, {4: 1}, 12),
    "one_refined_npt5": (3, 5, _center, 1, {4: 1}, 16),
    "l_shaped": (4, 4, _l_shape, 1, {5: 1, 6: 1, 9: 1}, 24),
    "two_level": (4, 4, _two_level, 2, _two_level_levels(), 48),
}


def build_plane_pair(name, wrapped=False, warp=True):
  """
  Build the pySEs refined plane and the reference mesh for one pattern.

  Returns
  -------
  grid, dims, info
      From ``init_refined_periodic_plane(..., return_mesh_info=True)``.
  ref : mortar_reference.Mesh
  elem_map : np.ndarray, shape (nelem,)
      ``elem_map[e]`` is the reference element that equals pySEs element ``e``.
  """
  nb, npt, refine_fn, ref_levels, levels, _ = PATTERNS[name]
  amp = WARP_AMP if warp else 0.0
  grid, dims, info = init_refined_periodic_plane(nb, nb, npt, levels, length_x=float(nb), length_y=float(nb),
                                                 origin=(0.0, 0.0), warp=sinusoidal_warp(nb, nb, amp) if warp else None,
                                                 wrapped=wrapped, return_mesh_info=True)
  ref = mr.Mesh(nb, npt, refine_fn, levels=ref_levels, amp=amp)
  leaves = info["leaves"]
  h = 1.0 / 2.0**leaves["level"]
  x0 = leaves["root"] % nb + leaves["ix"] * h
  y0 = leaves["root"] // nb + leaves["iy"] * h
  lookup = {tuple(np.round(r, 12)): k for k, r in enumerate(ref.elems)}
  elem_map = np.array([lookup[(round(a, 12), round(b, 12), round(c, 12))] for a, b, c in zip(x0, y0, h)])
  return grid, dims, info, ref, elem_map


def to_reference(f, elem_map, ref):
  """Reorder a pySEs element array (element axis first) into reference element order."""
  out = np.zeros((ref.ne,) + f.shape[1:])
  out[elem_map] = f
  return out


def from_reference(f, elem_map):
  """Reorder a reference element array into pySEs element order."""
  return f[elem_map]
