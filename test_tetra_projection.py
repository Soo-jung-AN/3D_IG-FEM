"""Compare the batched RHS and mass to the original four-point integration."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial import Delaunay

import igfem_solver as ig
from tetra_projection import assemble_system


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8421)
        self.x = rng.uniform(-5, 5, (33, 3))
        self.u = rng.normal(0, .3, self.x.shape)
        t = Delaunay(self.x).simplices.copy()
        det = np.linalg.det(self.x[t[:, 1:]] - self.x[t[:, :1]])
        t[det < 0] = t[det < 0][:, [0, 1, 3, 2]]
        self.t = t

    def test_quadrature_two_orientations_and_chunk_boundaries(self):
        for cells in (self.t, self.t[:, [0, 1, 3, 2]]):
            m, ops, ref = ig.assemble_projection(self.x, cells)
            rhs = np.column_stack([ops[j] @ self.u[:, i] for i in range(3)
                                   for j in range(3)])
            rhs[:, ::4] += ref[:, None]
            for batch in (1, 7, len(cells), len(cells)+1):
                with self.subTest(batch=batch):
                    mass, result = assemble_system(self.x, cells, self.u, batch_size=batch)
                    self.assertTrue(mass.has_canonical_format)
                    self.assertTrue(result.flags.f_contiguous)
                    np.testing.assert_allclose(mass.toarray(), m.toarray(), atol=1e-11, rtol=1e-12)
                    np.testing.assert_allclose(result, rhs, atol=1e-11, rtol=1e-12)

    def test_nonlinear_field_and_offset(self):
        m, ops, ref = ig.assemble_projection(self.x, self.t)
        original = ig.solve_gradient(m, ops, self.u, ref, 'superlu')
        for shift in (0, [50000., -25000., -3500.]):
            x = self.x + shift
            with patch.object(ig, 'assemble_projection', side_effect=AssertionError):
                result = ig.deformation_gradient(x, x + self.u, self.t, 'superlu')
            np.testing.assert_allclose(result, original, rtol=1e-10, atol=1e-10)

    def test_inputs_and_indices(self):
        before = [a.copy() for a in (self.x, self.t, self.u)]
        assemble_system(self.x, self.t, self.u)
        for a, b in zip(before, (self.x, self.t, self.u)):
            np.testing.assert_array_equal(a, b)
        for bad in (self.t[:0], self.t[:, :-1], self.t.astype(float),
                    np.array([[0, 1, 2, -1]]), np.array([[0, 1, 2, len(self.x)]])):
            with self.assertRaises(ValueError):
                assemble_system(self.x, bad, self.u)
        with self.assertRaises(ValueError):
            assemble_system(self.x, self.t, self.u, batch_size=0)
        with self.assertRaises(np.linalg.LinAlgError):
            assemble_system(self.x, np.array([[0, 1, 1, 3]]), self.u)

    def test_unit_tetrahedron_mass_and_rigid_translation(self):
        x = np.vstack((np.zeros(3), np.eye(3)))
        for dtype in (np.float64, np.float32, np.int64):
            mass, rhs = assemble_system(x.astype(dtype), np.arange(4)[None, :],
                                        np.ones_like(x, dtype=dtype))
            np.testing.assert_allclose(mass.toarray(), .05*(np.eye(4)+1), atol=1e-9)
            np.testing.assert_allclose(rhs, np.tile(np.eye(3).ravel()/4, (4, 1)), atol=1e-14)


if __name__ == '__main__':
    unittest.main()
