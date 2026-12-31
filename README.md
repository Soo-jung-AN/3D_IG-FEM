# 3D IG-FEM

3D IG-FEM projects displacements from matched DEM particles onto a continuous
deformation gradient field. The calculation uses four-node tetrahedra in the
reference configuration.

## Tensor correction and strike-slip shear

Correcting the tensor component order reveals a narrow band of positive shear
along the strike-slip fault. In the third row, the archived code gives high
shear throughout the host rock (g). The intermediate revision gives mixed
signs in the core (h). The corrected calculation concentrates positive shear
in the core (i).

![Figure 1. Oblique 3D views of normal, reverse and strike-slip fault models. Panel (j) compares preprocessing, assembly, solving and 3D plotting times for five versions.](docs/fault-shear-3d-timed.png)

**Figure 1.** The corrected strain field separates the fault core from the
host rock. Panel (j) compares the five implementations on the same strike-slip
model used in (g)–(i). Each sphere retains its initial position and radius. Color shows
signed, dimensionless fault-parallel shear from the initial to the final
stage, with saturation at ±1. All nine views use the same camera and scale.
The first two columns retain the historical strain formulas.
[Archived main](https://github.com/Soo-jung-AN/3D_IG-FEM/tree/5f244080ea168af239bdb4d26e38627b42d3b4f3)
identifies the original code used here.

The 70 m slab contains 40,945 particles across the three models. Particle
centers span `−600 ≤ x ≤ 600 m`, `25 < y < 95 m` and `−600 ≤ z ≤ 0 m`.
The y axis follows strike and z points up. The [original x–z projection](docs/fault-shear.png)
shows the same particles.

### Stage times for Figure 1j

The mean elapsed time decreased from 23.05 s with the archived code to 4.23 s with
batched PARDISO (5.45× speedup). With the same corrected tensor convention,
explicit assembly took 3.53 s with block PARDISO and batched assembly took
0.76 s. The first two rows retain the original tensor errors.

The bars show mean wall time over three trials per implementation, from
two unwrapped snapshots to one PNG. We rotated execution order, pinned the
process to one logical CPU and used one numerical thread. All 15 runs
used the same 24,305 particles and 138,645 tetrahedra. We warmed up the
solvers and renderer and compiled explicit element loops with Numba before
timing. System load varied from 45.6% to 72.0%.

| Stage | Timed work |
| --- | --- |
| Preprocessing | Read both snapshots, match particle IDs, remove the driven shells and build the mesh. |
| Assembly | Form the mass matrix, any explicit operators and all right-hand sides. |
| Solving | Factor the matrix, solve for nine gradient components and compute shear strain. |
| 3D plotting | Select the 11,797 particles in the slab, render one view and save an 828 × 564 pixel PNG. |

Preprocessing and plotting use the same code across versions. Their measured
differences include timing variability. The three corrected paths produced
identical pixels. The [per-run times](docs/strike-slip-trials.csv) include
mesh and pixel checksums. The [summary](docs/strike-slip-timing.csv) gives
means, medians and ranges. The separate Model 3 benchmark below ends at
compressed strain output and uses a different particle set.

### Strike-slip fault in 3D

![Rotating close-up of the same strike-slip particles in panels g, h and i. The shear band extends through the slab.](docs/strike-slip-orbit.gif)

Only the camera moves. The three views show the same 3,692 particles at
fixed positions and strain values. The detail spans 270 m across strike,
70 m along strike and 270 m vertically, centered 300 m below the surface.

| Strike-slip region | Particles | Archived main | Pre-SuperLU | SuperLU | Block PARDISO | Batched PARDISO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Core | 3,207 | 0.969 | -0.014 | 0.778 | 0.778 | 0.778 |
| Host | 6,706 | 0.999978 | -1.68e-07 | 0.000020 | 0.000020 | 0.000020 |

Values are medians of dimensionless tensor shear over the same interior
particles. The core extends 7.5 m to either side of the settled fault center.
The host begins 50 m from the center. The full models contain 82,564
non-shell particles before the display crop. The [summary CSV](docs/fault-shear.csv)
includes all three cases and a second core comparison with a common volume
screen. See the [Word methodology note](docs/IGFEM_Methodology.docx) for
the stage definitions, the six-increment check and the Model 3 benchmark.

### Why the order matters

The first index of `H[i,j]` is the displacement component and the second
is the reference coordinate. The original assembly emitted derivatives
diagonal first, but the code read them back row by row.

| Zero-based slot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original assembly | 11 | 22 | 33 | 12 | 23 | 31 | 13 | 21 | 32 |
| Current order | 11 | 12 | 13 | 21 | 22 | 23 | 31 | 32 | 33 |

The reference identity belongs in the diagonal slots. Those were 0, 1, 2
in the old assembly. Moving the identity to 0, 4, 8 without reordering the
derivatives left an error in `f389b09`. The correction in `78b224c`
restored consistent indexing. The current solver uses row order throughout,
with the identity added once to columns 0, 4, 8. The expanded expression
for `E13` also uses the product `H21 * H23` in place of `H21 * H13`.

```python
# F has shape (n_particles, 3, 3) and already includes the identity.
E = 0.5 * (F.transpose(0, 2, 1) @ F - np.eye(3))
vol = np.linalg.det(F) - 1.0
```

For a vertical fault with x normal to the fault and y along strike,
prescribing `u_y = k X` gives `F21 = k`, `F12 = 0`, `E12 = k / 2`,
`E11 = k**2 / 2` and `vol = 0`. The test below checks both signs
and zero displacement. The CLI tests also compare all six strain fields
in the VTK export against the matrix calculation.

```sh
python -m unittest -v test_igfem_cli.CommandLineTests.test_signed_strike_slip
```

### Scope of the checks

For the direct initial-to-final comparison we matched particle IDs,
unwrapped the periodic direction and removed the driven shells. We projected
the tensor onto the fault normal and the down-dip direction for normal and
reverse faults, or onto the normal and the strike direction for strike slip.
Batched PARDISO and SuperLU agreed to within 1.39 × 10⁻⁹ in every independent
strain component. Both identified the same 3,085 particles with
`det(F) <= 0`. The table above retains these points to compare the codes.
Inspect them before interpreting local strains.

For the strike-slip case, screening the core with the common SuperLU
criterion `0 < det(F) < 2` retained 2,403 particles and gave a corrected
median of 0.703. The six-stage analysis in the method note uses incremental
gradients and Hencky strain. The two measures should be interpreted separately.

Figure 1 uses local fault-box simulations. The separate Model 3 dataset
bundled here lets you run the current strain workflow. `strain_analysis.py`
builds its own Delaunay mesh. `main.py` and `run_stage.py` read the supplied
VTU mesh.

```sh
mkdir results_model3_check
python strain_analysis.py --init txt_strikeslip/init_pos3.txt --pos txt_strikeslip/pos_3.txt --alpha 125 --q-min 0.05 --solver auto --out results_model3_check/strain.npz
```

The new assembly forms nine loads directly in batches. On the 52,995-particle
Model 3 example, the median time from input to compressed output was 21.62 s
with batched PARDISO and 391.77 s with the earlier explicit-operator SuperLU
implementation. Peak process memory was 487.2 and 1,468.1 MiB, respectively.
Each version ran three times with one numerical thread. System load varied.
Both backends in the **current** code use batched assembly, so changing
`--solver` alone will not reproduce the historical comparison.

<details>
<summary>Original repository illustration</summary>

<img width="1353" height="1250" alt="Image" src="https://github.com/user-attachments/assets/71644e9b-10cc-46df-9956-970df1b96dbe" />

</details>

## Solver selection

All strain runners call `deformation_gradient` in `igfem_solver.py`. Each batch
of up to 32,768 four-node tetrahedra contributes to a consistent N by N
mass matrix and nine right-hand sides. `tetra_projection.py` evaluates the
four original Gauss points in barycentric coordinates once. Edge cross
products give the determinant-weighted shape gradients. The displacement
differences then give each element's contribution to the nine columns
directly. Each node receives one quarter of the contribution, including
the reference identity on columns 0, 4 and 8. The common signed determinant
normalization is retained on both sides. The mass remains consistent.

The output has shape (N, 3, 3). Column 3*i+j corresponds to displacement
component i and derivative direction j. The explicit derivative matrices
remain available via `assemble_projection` and `solve_gradient` for reference
and reuse. The default strain path does not allocate those three matrices.
Orient the tetrahedra consistently and remove degenerate elements before
projection. The solver rejects unsupported particles.

Install the core dependencies and optionally PyPardiso with Intel MKL.

```sh
python -m pip install numpy scipy matplotlib vtk
python -m pip install pypardiso==0.4.6
```

The default `auto` selects PARDISO when PyPardiso and MKL load successfully.
It otherwise uses SciPy SuperLU. Set `--solver pardiso` to require PARDISO
or `--solver superlu` for the SciPy implementation. The command line overrides
the `IGFEM_SOLVER` environment variable. Each runner prints the selected solver.
A numerical failure during factorization or solution stops the calculation.

- PARDISO accepts the CSR matrix and nine right-hand sides in one call. The
  solver releases its native factors after each projection.
- SuperLU factors one CSC matrix and reuses the factors for nine solves.
- MKL thread settings are controlled by the caller. For a one-thread comparison,
  set `MKL_NUM_THREADS`, `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1 before
  launching Python. If MKL is outside the package search path, set
  `PYPARDISO_MKL_RT` to the full path of its runtime library.

Run the bundled stage in a fresh output directory to preserve archived data.

```sh
mkdir results_pardiso
python run_stage.py m4_1 results_pardiso --solver pardiso
python -m unittest -v test_igfem_solver test_tetra_projection test_igfem_cli
```

The same option applies to `main.py`, `strain_analysis.py`, `vp_from_strain.py`
and the strain and velocity stages in `pfc_pipeline.py`. In Python, use
`deformation_gradient(X0, X1, ele_id, solver="pardiso")` from `igfem_solver`.
The tests run on small synthetic arrays and temporary files. The CLI test
uses only the strain and velocity stages of the pipeline.

## Earlier measurements with SuperLU

The following measurements refer to the earlier implementation on a different
machine. They predate this solver selector. For a fresh comparison, hold the
mesh and displacement fixed and report assembly, solve and export separately.

Total discrete element particles         : 259,943

Total tetrahedral mesh elements          : 1,550,208 (1,469,046 after the
                                           sliver filter, see below)

RAM usage (peak)                         : 8.5 GB, whole pipeline including
                                           the .vtk export

Elapsed time (IG-FEM solving)            : 967 sec

Elapsed time (VTKUnstructuredConverter2) : 6 sec

The earlier implementation ran its element loops in Python. The batched
implementation now uses vectorized NumPy operations.

Earlier versions of this code needed ~17 GB to solve and ~35 GB to write the
.vtk, and were run on a 32-core Xeon workstation with 128 GB RAM. Both
figures were artefacts rather than requirements: the solve was assembling
nine redundant copies of the same system, and the writer buffered the entire
output file as a list of Python strings before writing it. The numbers above
were measured on an ordinary 4-core, 15 GB container.

# Sliver filtering

reshape_3D drops degenerate tetrahedra by the scale-invariant shape quality
q = 6*sqrt(2)*V / L_max^3 (1 for a regular tetrahedron, 0 for a sliver),
with a default threshold of q_min = 0.05. The previous test was on absolute
volume (< 1e-6), which is scale dependent and removed 0 of the 1,550,208
elements of this mesh even though ~5% of them are slivers. Those slivers are
where the recovered deformation gradient blows up: without the filter, vol
ranged from -392 to +211 against a median of -0.07. See the docstring in
preprocessing3.py for the threshold sweep.

# What is in results/

Most of `results/` is ignored, because three of the grid-based `.npz`
files are 192-293 MB and GitHub rejects anything over 100 MB. What is
committed is the set that is small and expensive to recompute:

| file | size | what it is | cost to regenerate |
|---|---|---|---|
| `vol_m1_1.npy` … `vol_m5_1.npy` | 2 MB each | IG-FEM volumetric strain, An & So (2026) models M1-M5 at the first extension stage, 259,943 particles, sliver filter q >= 0.05 | 22 min each |
| `strain_model3.npz` | 7.2 MB | full strain tensor of the strike-slip run: F, E, principal strains, max shear, polar-decomposition rotation | 2 min |
| `vp_model3.npz` | 4.5 MB | Vp/Vs/rho of the strike-slip run, all 52,995 particles | 2 min |
| `vp_model3_nocap.npz` | 4.1 MB | the same with the bulking cap layer cut from the mesh (47,802 particles) | 2 min |
| `trace_nocap.npy`, `fault_trace_model3.npy` | < 0.1 MB | the picked fault trace and its half-width per x-column | seconds |

`vol_m4_1.npy` is the one that matters most: it is byte-for-byte the
`vol` field of the 93.6 MB `results/80-3.vtk` that `main.py` writes
(verified to 1.9e-15), so every downstream script can take it directly
and skip both the 16-minute solve and the large .vtk:

```
python3 compare_3d.py --igfem-vol results/vol_m4_1.npy
```

## Regenerating the files that are not committed

All of them are fast once `vol_m4_1.npy` is in place:

```
python3 compare_3d.py --igfem-vol results/vol_m4_1.npy   # compare_3d.npz,  293 MB, 116 s
python3 plausibility_3d.py                                # plausibility_3d.npz, 192 MB
python3 paper_calibration.py                              # paper_calibration.npz, 280 MB
python3 main.py                                           # results/80-3.vtk, 94 MB, 967 s
```

`main.py` is only needed for the .vtk itself; nothing else in the
repository reads it.

The strike-slip inputs are in `txt_strikeslip/` (22 MB); see the README
there for the layer structure, the deformation style, and the two known
problems with that run.

```
python3 vp_from_strain.py --init txt_strikeslip/init_pos3.txt \
    --pos txt_strikeslip/pos_3.txt --density txt_strikeslip/density_3.txt \
    --alpha 125 --zmax -100 --out results/vp_model3_nocap.npz
```

# PFC3D pipeline

`pfc_pipeline.py` runs the whole chain in one command, replacing the
manual loop of running PFC in the GUI, exporting a point .vtk, opening
ParaView, applying Delaunay3D, saving a .vtu, and then running the
analysis by hand.

```
python3 pfc_pipeline.py model.py --stem runs/ss01 --alpha 125 --zmax -100
```

| stage | what it runs |
|---|---|
| `pfc` | `model.py` inside PFC in batch; that script calls `pfc_export.export()` |
| `mesh` | `make_mesh.py` — Qhull, not ParaView's Delaunay3D |
| `strain` | `strain_analysis.py` — the full tensor |
| `vp` | `vp_from_strain.py` — Vp, Vs, rho |
| `seismic` | `seismic_section.py` — velocity sections and the synthetic section |

Each stage is skippable (`--skip pfc`, `--only vp seismic`) so a failed
run resumes rather than restarts. Stages 2-5 are tested end to end: run
on the strike-slip export they reproduce `results/vp_model3_nocap.npz`
exactly.

The mesh stage is verified against the ParaView mesh this repository has
always used. Solving the full IG-FEM problem on both, same
displacements, 259,943 particles: 1,469,045 elements against 1,469,046,
identical mean and median volumetric strain, correlation 0.9999999986,
and a largest single-particle difference of 5.4e-3 against a spread of
0.186. `results/vol_m4_1_qhull.npy` holds the Qhull-mesh field next to
`results/vol_m4_1.npy` from the ParaView mesh, so the comparison can be
rerun. **ParaView is not needed in this workflow.**

`pfc_export.py` runs INSIDE PFC and writes the five text files this
repository reads. Call it twice in a model script: once on the
equilibrated pack with `reference=True`, once at the end.

```python
import sys; sys.path.append(r"C:\path\to\3D_IG-FEM")
import pfc_export
it.command("model solve ratio 1e-5")     # equilibrate under gravity
pfc_export.export("runs/ss01", reference=True)
it.command("model solve time 10.0")      # deform
pfc_export.export("runs/ss01")
```

## The two things that depend on your installation

**Launching PFC in batch.** The executable name and its batch arguments
differ across PFC 6, 7 and 8. Record what works once, in
`pfc_pipeline.json` next to the script:

```json
{"pfc_exe": "C:/Program Files/Itasca/PFC700/exe64/pfc3d700.exe",
 "batch_args": ["call", "{script}"]}
```

or pass `--pfc-exe`, or set `PFC_EXE`.

**The itasca accessors.** `pfc_export.py` reads positions, radii,
densities and contact forces through `itasca.ballarray` where it exists
and a per-ball loop otherwise. It has not been run against a PFC
installation. If a getter raises, it names what it tried; run
`help(itasca.ballarray)` inside PFC and fix that one function.
