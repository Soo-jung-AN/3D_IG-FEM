"""Exercise the command-line runners on a small, known deformation in temporary files."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial import Delaunay

from igfem_solver import select_solver


ROOT = Path(__file__).resolve().parent


class CommandLineTests(unittest.TestCase):
    def run_case(self, solver):
        import vtk
        rng = np.random.default_rng(712)
        X = rng.uniform(-250, 250, size=(64, 3)) + [50_000, -12_000, -3_500]
        F = np.array([[1.04, -.02, .01], [.03, .96, .02], [.015, .04, 1.02]])
        Y = (X-X.mean(0)) @ F.T + X.mean(0)
        # Add a smooth term to distinguish the projected and local estimates.
        Y[:, 0] += 1e-5 * (X[:, 1]+12_000)**2
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            txt = cwd / "txt"
            txt.mkdir()
            results = cwd / "results"
            results.mkdir()
            for key, arr in (('init_pos', X), ('m4_1_pos', Y), ('init_rad', np.ones(len(X))),
                             ('m4_1_contactF', np.ones_like(X)), ('case_init_pos', X),
                             ('case_pos', Y), ('case_density', np.full(len(X), 2500.0))):
                np.savetxt(txt / (key+'.txt'), arr)
            pts = vtk.vtkPoints()
            grid = vtk.vtkUnstructuredGrid()
            for p in X:
                pts.InsertNextPoint(*p)
            grid.SetPoints(pts)
            for tet in Delaunay(X).simplices:
                if np.linalg.det(X[tet[1:]]-X[tet[0]]) < 0:
                    tet = tet[[1, 0, 2, 3]]
                grid.InsertNextCell(vtk.VTK_TETRA, 4, tet.tolist())
            writer = vtk.vtkXMLUnstructuredGridWriter()
            writer.SetFileName(str(txt/'tetrahedrone.vtu'))
            writer.SetInputData(grid)
            self.assertEqual(writer.Write(), 1)

            def run(script, *args):
                # A conflicting environment setting tests the explicit CLI override.
                env = dict(os.environ, MPLBACKEND="Agg", IGFEM_SOLVER="bad",
                           MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                job = subprocess.run([sys.executable, str(ROOT/script), "--solver", solver, *args],
                                     cwd=cwd, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors="replace")
                self.assertEqual(job.returncode, 0, job.stdout)
                self.assertIn("IG-FEM solver: "+solver, job.stdout)
                return job.stdout

            run("run_stage.py", "m4_1")
            run("main.py")
            reader = vtk.vtkUnstructuredGridReader()
            reader.SetFileName(str(results/'80-3.vtk'))
            reader.ReadAllScalarsOn()
            reader.Update()
            pdata = reader.GetOutput().GetPointData()
            vol = np.load(results/'vol_m4_1.npy')
            vtk_vol = np.array([pdata.GetArray("vol").GetValue(i) for i in range(len(X))])
            np.testing.assert_allclose(vtk_vol, vol, rtol=1e-6, atol=1e-7)
            log = run("pfc_pipeline.py", "--stem", "txt/case", "--only", "strain", "vp")
            self.assertEqual(log.count("IG-FEM solver: "+solver), 2)
            with np.load(results/'strain_case.npz') as strain, np.load(results/'vp_case.npz') as vp:
                np.testing.assert_allclose(strain['vol'], vp['vol'], rtol=1e-6, atol=1e-7)
                self.assertTrue(np.isfinite(vp['Vp']).all())
                return vol, strain['F'], strain['E'], vp['vol']

    def test_runners(self):
        reference = self.run_case("superlu")
        if select_solver("auto") == "pardiso":
            for a, b in zip(reference, self.run_case("pardiso")):
                np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
