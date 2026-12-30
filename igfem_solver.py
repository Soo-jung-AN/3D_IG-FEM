"""One scalar IG-FEM mass matrix, nine deformation-gradient components."""
import os
from threading import Lock

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from Assembly3 import M_assembly_3D_block, A_assembly_3D_block, R_assembly_3D_block
from preprocessing3 import Get_shf_coef_3D, Get_gp_cood_3D
from tetra_projection import assemble_system

SOLVERS = ("auto", "pardiso", "superlu")
# PyPardiso 0.4.6 uses one shared native solver, including on Windows.
_pardiso_lock = Lock()


def select_solver(solver=None):
    """An explicit choice takes precedence over IGFEM_SOLVER."""
    name = os.environ.get("IGFEM_SOLVER", "auto") if solver is None else solver
    if name not in SOLVERS:
        raise ValueError(f"Unknown solver {name!r}. Choose one of {SOLVERS}.")
    if name == "superlu":
        return name
    try:
        import pypardiso
    except (ImportError, OSError) as exc:
        if name == "auto":
            return "superlu"
        raise ImportError("PARDISO requires PyPardiso and the MKL runtime. "
                          "Install pypardiso or select superlu.") from exc
    return "pardiso"


def assemble_projection(X0, ele_id):
    """Reference assembly for callers that need explicit derivative matrices."""
    n, ne = len(X0), len(ele_id)
    sc = np.empty((ne, 4, 4))
    pq = np.empty_like(sc)
    Get_shf_coef_3D(sc, ele_id, X0)
    Get_gp_cood_3D(pq, ele_id, X0)

    # Every tetrahedron contributes the same sixteen row/column pairs to each block.
    count = 16 * ne
    rc = np.empty((2, count), dtype=np.int64)
    values = np.empty(count)
    M_assembly_3D_block(sc, ele_id, X0, pq, rc, values)
    mass = sparse.csr_matrix((values, (rc[0], rc[1])), shape=(n, n))
    del values

    deriv = [np.empty(count) for _ in range(3)]
    A_assembly_3D_block(sc, ele_id, X0, pq, rc, *deriv)
    operators = tuple(sparse.csr_matrix((v, (rc[0], rc[1])), shape=(n, n))
                      for v in deriv)
    del rc, deriv

    reference = np.zeros(n)
    R_assembly_3D_block(sc, ele_id, X0, pq, reference)
    return mass, operators, reference


def solve_gradient(mass, operators, displacement, reference, solver=None):
    """Return F[n, i, j] with displacement component i and derivative direction j."""
    name = select_solver(solver)
    n = mass.shape[0]
    if (n == 0 or mass.shape != (n, n) or displacement.shape != (n, 3)
            or reference.shape != (n,) or len(operators) != 3
            or any(a.shape != (n, n) for a in operators)):
        raise ValueError("Incompatible or empty IG-FEM system")
    # Column 3*i+j stores F_ij. Only the three diagonal entries include I.
    rhs = np.empty((n, 9), dtype=np.float64, order="F")
    for i in range(3):
        for j, op in enumerate(operators):
            rhs[:, 3*i+j] = op @ displacement[:, i]
        rhs[:, 4*i] += reference
    return _solve_system(mass, rhs, name)


def _solve_system(mass, rhs, name):
    """Factor the scalar mass once and solve all nine components of F."""
    n = mass.shape[0]
    if np.any(np.diff(mass.indptr) == 0):
        raise ValueError("Mass matrix has unsupported particles. Check the mesh.")
    if name == "pardiso":
        import pypardiso
        with _pardiso_lock:
            try:
                result = pypardiso.spsolve(mass.tocsr(), rhs, squeeze=False)
            finally:
                # Release factors even between stages within a single Python process.
                pypardiso.ps.free_memory(everything=True)
    else:
        lu = splu(mass.tocsc())
        result = np.empty_like(rhs)
        for col in range(9):
            result[:, col] = lu.solve(rhs[:, col])

    if not np.isfinite(result).all():
        raise FloatingPointError(f"{name} returned a non-finite deformation gradient")
    return result.reshape(n, 3, 3)


def deformation_gradient(X0, X1, ele_id, solver=None):
    """Project the displacement of each reference particle to a 3 by 3 tensor."""
    name = select_solver(solver)
    if X0.shape != X1.shape or X0.ndim != 2 or X0.shape[1] != 3:
        raise ValueError("Expected matching (n, 3) particle coordinates")
    displacement = np.subtract(X1, X0, dtype=np.float64)
    mass, rhs = assemble_system(X0, ele_id, displacement)
    return _solve_system(mass, rhs, name)
