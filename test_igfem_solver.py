"""Run with python -m unittest -v test_igfem_solver."""
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

import igfem_solver as ig


def examples():
    X = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                  [0, 0, 1], [1, 1, 1]], dtype=float)
    T = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    return X, T


class SolverTests(unittest.TestCase):
    def check_maps(self, solver):
        X, T = examples()
        c, s = np.cos(.63), np.sin(.63)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        affine = np.array([[1.12, .08, -.06], [-.025, .94, .05], [.035, -.04, 1.07]])
        for F0, translation in [(np.eye(3), 0), (np.eye(3), [1.2, -.7, .2]),
                                (rotation, 0), (affine, 0)]:
            Y = X @ F0.T + translation
            F = ig.deformation_gradient(X, Y, T, solver)
            self.assertEqual(F.shape, (len(X), 3, 3))
            self.assertEqual(F.dtype, np.float64)
            self.assertLess(np.max(np.abs(F-F0)), 1e-12)
            self.assertLess(np.max(np.abs(np.linalg.det(F)-np.linalg.det(F0))), 1e-12)

    def test_superlu_maps(self):
        self.check_maps("superlu")

    def test_pardiso_maps_and_repeated_calls(self):
        if ig.select_solver("auto") != "pardiso":
            self.skipTest("PyPardiso or MKL unavailable")
        self.check_maps("pardiso")

    def test_superlu_factors_once(self):
        X, T = examples()
        with patch.object(ig, "splu", wraps=ig.splu) as factor:
            ig.deformation_gradient(X, X, T, "superlu")
            factor.assert_called_once()

    def test_pardiso_one_call_and_nonaffine_agreement(self):
        if ig.select_solver("auto") != "pardiso":
            self.skipTest("PyPardiso or MKL unavailable")
        import pypardiso
        X, T = examples()
        Y = X.copy()
        Y[-1] += [.08, -.02, .23]
        ref = ig.deformation_gradient(X, Y, T, "superlu")
        with patch.object(pypardiso, "spsolve", wraps=pypardiso.spsolve) as solve:
            F = ig.deformation_gradient(X, Y, T, "auto")
            solve.assert_called_once()
            mat, rhs = solve.call_args.args
            self.assertEqual(mat.format, "csr")
            self.assertEqual(mat.shape, (len(X), len(X)))
            self.assertEqual(rhs.shape, (len(X), 9))
            self.assertTrue(rhs.flags.f_contiguous)
            np.testing.assert_allclose(F, ref, atol=1e-12, rtol=0)

    def test_no_silent_retry_on_native_error(self):
        from unittest.mock import Mock
        fake = Mock()
        fake.spsolve.side_effect = RuntimeError("factorization failed")
        X, T = examples()
        with patch.dict(sys.modules, {"pypardiso": fake}):
            with self.assertRaisesRegex(RuntimeError, "factorization failed"):
                ig.deformation_gradient(X, X, T, "auto")
            fake.ps.free_memory.assert_called_once_with(everything=True)

    def test_config_and_missing_dependency(self):
        with patch.dict(os.environ, IGFEM_SOLVER="bad"):
            with self.assertRaises(ValueError):
                ig.select_solver()
            self.assertEqual(ig.select_solver("superlu"), "superlu")
        with patch.dict(sys.modules, {"pypardiso": None}):
            self.assertEqual(ig.select_solver("auto"), "superlu")
            with self.assertRaises(ImportError):
                ig.select_solver("pardiso")

    def test_unsupported_particle(self):
        X, T = examples()
        with self.assertRaisesRegex(ValueError, "unsupported"):
            ig.deformation_gradient(X, X, T[:1], "superlu")

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            ig.solve_gradient(sparse.eye(2, format="csr"), [], np.zeros((2, 3)),
                              np.zeros(2), "superlu")


if __name__ == "__main__":
    unittest.main()
