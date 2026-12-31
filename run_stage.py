"""IG-FEM volumetric strain for one DEM stage, saved as .npy.

main.py runs the whole pipeline for one hard-coded stage and writes a
98 MB .vtk. For a sweep across the five strength models of An & So (2026)
only the strain field is wanted, so this reuses the same assembly and
solve and writes a single array.

Usage:  python3 run_stage.py m4_1 [out_dir]
"""
import argparse
import time

import numpy as np
import vtk
from igfem_solver import SOLVERS, deformation_gradient, select_solver
from preprocessing3 import reshape_3D


def load_mesh(path="./txt/tetrahedrone.vtu"):
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(path)
    reader.Update()
    data = reader.GetOutput()
    cells = data.GetCells()
    cells.InitTraversal()
    tets = []
    for _ in range(data.GetNumberOfCells()):
        ids = vtk.vtkIdList()
        cells.GetNextCell(ids)
        if ids.GetNumberOfIds() == 4:
            tets.append([ids.GetId(j) for j in range(4)])
    return np.array(tets)


def vol_strain(undeformed, deformed, ele_id, solver=None):
    F = deformation_gradient(undeformed, deformed, ele_id, solver=solver)
    F11, H12, H13 = F[:, 0, :].T
    H21, F22, H23 = F[:, 1, :].T
    H31, H32, F33 = F[:, 2, :].T
    return (F11 * (F22 * F33 - H23 * H32)
            - H12 * (H21 * F33 - H23 * H31)
            + H13 * (H21 * H32 - F22 * H31)) - 1.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("out_dir", nargs="?", default="./results")
    ap.add_argument("--solver", choices=SOLVERS, help="default: IGFEM_SOLVER or auto")
    args = ap.parse_args()
    solver = select_solver(args.solver)
    print(f"IG-FEM solver: {solver}", flush=True)
    stage, out_dir = args.stage, args.out_dir
    t0 = time.time()
    undeformed = np.loadtxt("./txt/init_pos.txt")
    deformed = np.loadtxt(f"./txt/{stage}_pos.txt")
    ele_id = reshape_3D(undeformed, load_mesh())
    print(f"{stage}: {len(undeformed)} particles, {len(ele_id)} elements "
          f"after the sliver filter", flush=True)
    vol = vol_strain(undeformed, deformed, ele_id, solver=solver)
    np.save(f"{out_dir}/vol_{stage}.npy", vol)
    print(f"{stage}: vol  mean {vol.mean():+.4f}  median {np.median(vol):+.4f}  "
          f"min {vol.min():+.2f}  max {vol.max():+.2f}   [{time.time()-t0:.0f} s]", flush=True)
