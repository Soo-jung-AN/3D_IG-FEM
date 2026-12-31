"""Batched P1 tetrahedral IG-FEM assembly.

Keep the signed determinant convention and the four rounded Gauss points used
by preprocessing3.Get_gp_cood_3D. Both sides use det(J), not det(J)/6.
"""
import numpy as np
from scipy import sparse

# At a quadrature point the four linear shape functions are its barycentric
# coordinates. Their products do not depend on the physical element.
_GAUSS = np.full((4, 4), 0.13819660)
np.fill_diagonal(_GAUSS, 0.58541020)
_MASS = (_GAUSS.T @ _GAUSS) * 0.25
_ROWS, _COLS = np.indices((4, 4)).reshape(2, -1)


def _element_terms(x, u, nodes):
    """Return det(J) and each element's common nine-entry load at its four nodes."""
    a, b, c, d = (x[nodes[:, k]] for k in range(4))
    b -= a
    c -= a
    d -= a
    # Rows of the cofactor matrix are det(J) times the shape gradients at
    # nodes 1, 2, 3. Using displacement differences includes node 0 as well.
    cof = np.stack((np.cross(c, d), np.cross(d, b), np.cross(b, c)), axis=1)
    det = np.einsum('ei,ei->e', b, cof[:, 0])
    # A repeated node can give a tiny, nonzero scalar triple product after
    # cancellation. Scale the roundoff bound by the three edge magnitudes.
    scale = (np.abs(b).max(axis=1) * np.abs(c).max(axis=1) * np.abs(d).max(axis=1))
    if not np.all(np.isfinite(det)) or np.any(np.abs(det) <= 32 * np.finfo(float).eps * scale):
        raise np.linalg.LinAlgError("Degenerate or non-finite tetrahedron")
    du = u[nodes[:, 1:]] - u[nodes[:, 0], None, :]
    load = np.einsum('eki,ekj->eij', du, cof).reshape(-1, 9)
    # Integral of N_i is det(J)/4 in the original normalization. The
    # reference identity contributes to columns 0, 4 and 8 only.
    load[:, ::4] += det[:, None]
    load *= 0.25
    return det, load


def assemble_system(X0, ele_id, displacement, *, batch_size=32768):
    """Assemble the consistent scalar mass and nine RHS without global derivatives.

    Process bounded batches of tetrahedra. Merge equal-sized sparse partial
    sums in pairs so a large mesh does not repeatedly copy the whole matrix.
    The input ordering determines the sign of each element, as in Assembly3.
    """
    x = np.asarray(X0, dtype=np.float64)
    u = np.asarray(displacement, dtype=np.float64)
    cells = np.asarray(ele_id)
    n = len(x)
    if n == 0 or x.shape != (n, 3) or u.shape != x.shape:
        raise ValueError("Expected matching nonempty (n, 3) position and displacement arrays")
    if (cells.ndim != 2 or cells.shape[1] != 4 or not len(cells)
            or not np.issubdtype(cells.dtype, np.integer)
            or cells.min() < 0 or cells.max() >= n):
        raise ValueError("Expected a nonempty (m, 4) array of valid particle indices")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    rhs = np.zeros((n, 9), dtype=np.float64)
    levels = []
    index_dtype = np.int32 if n <= np.iinfo(np.int32).max else np.int64
    for start in range(0, len(cells), batch_size):
        nodes = cells[start:start + batch_size].astype(index_dtype, copy=False)
        det, load = _element_terms(x, u, nodes)
        for k in range(4):
            np.add.at(rhs, nodes[:, k], load)
        del load
        rows = nodes[:, _ROWS].ravel()
        cols = nodes[:, _COLS].ravel()
        values = (det[:, None] * _MASS.reshape(1, 16)).ravel()
        part = sparse.csr_matrix((values, (rows, cols)), shape=(n, n))
        del rows, cols, values
        level = 0
        while level < len(levels) and levels[level] is not None:
            part = levels[level] + part
            levels[level] = None
            level += 1
        if level == len(levels):
            levels.append(None)
        levels[level] = part
    mass = None
    for part in levels:
        if part is not None:
            mass = part if mass is None else part + mass
    return mass, np.asfortranarray(rhs)
