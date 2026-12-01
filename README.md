# Three-dimensional strain analysis with IG-FEM

This repository calculates strain from the motion of individual particles in a discrete element model. In the horst-and-graben example, the strain field shows where deformation concentrates as the basin extends.

<img width="1353" height="1250" alt="Image" src="https://github.com/user-attachments/assets/71644e9b-10cc-46df-9956-970df1b96dbe" />

## Run the example

From the repository root, check the paths in [main.py](main.py). The example expects initial and deformed coordinates (`txt/init_pos.txt`, `txt/m4_1_pos.txt`), contact forces (`txt/m4_1_contactF.txt`), radii (`txt/init_rad.txt`), and a tetrahedral mesh (`txt/tetrahedrone.vtu`). To prepare a mesh for a new case, use Delaunay 3D in [ParaView](https://www.paraview.org/) and preserve the correspondence between mesh points and particle coordinates.

Create the `results` directory if needed, then run:

```sh
python -m pip install numpy scipy matplotlib pypardiso vtk
python main.py
```

Open `results/80-3.vtk` in ParaView to inspect the strain field. The output path is set in `main.py`.

## Research and next steps

[An, So and Kim (2023)](https://doi.org/10.1029/2023EA002984) describe the particle-wise strain method. [An and So (2026)](https://doi.org/10.1038/s43247-026-03411-4) investigate how crustal strength controls fault geometry in extensional basins. My current work on synthetic reflections asks how modeled deformation appears in seismic data. The related [HM_DEM](https://github.com/Soo-jung-AN/HM_DEM) repository compares ways to estimate seismic velocities from a particle model.

A comparison I would like to make is to run an extensional basin model in ASPECT under comparable boundary conditions and examine strain localization and central horst subsidence at the same bulk extension.

## Example runtime

The original case contained 259,943 particles and 1,550,208 mesh elements. The CPU solve with Intel MKL PARDISO through PyPardiso took 349.10 s and used up to 17 GB of RAM. Writing the visualization file took 350.70 s and used up to 35 GB. The workstation ran Ubuntu 22.04 with a 32-core Intel Xeon CPU, 128 GB of RAM and an NVIDIA RTX 6000 Ada GPU.
