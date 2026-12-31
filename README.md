# 3D IG-FEM

3D IG-FEM recovers the deformation gradient **F** from the motion of discrete particles.
The same six strain components reveal steep normal faults, shallow reverse faults and
nearly vertical strike-slip shear zones.

[Fault models](#fault-models) · [Nankai wedge](#nankai-wedge) · [Published Figure 2](#published-figure-2) · [Run an example](#run-an-example) · [Citations](#citations)

![Rotating views of the deviatoric strain invariant in the normal, reverse and strike-slip fault cores.](docs/gallery/fault-orbit.gif)

**The dark bands mark high J₂.** Only the camera moves. Each view spans a 270 × 70 × 270 m
window centered 300 m below the surface. The spheres retain their reference positions and radii.

## Fault models

![Figure 1. I₁ and J₂ on three 3D particle slabs with a four-stage timing breakdown for the strike-slip model.](docs/gallery/fault-overview.png)

**Figure 1.** The largest J₂ values follow an inclined band in the normal and reverse
models and a near-vertical band in the strike-slip model. The first row shows the
strain trace I₁ on a linear scale. The second shows J₂ on a logarithmic scale.
The three models reached imposed displacements of 30.34, 30.29 and 30.45 m, respectively.

Panel (g) shows the mean time for the **24,305-particle strike-slip model** over three
warmed runs with one numerical thread. The **4.23 s** include reading and meshing the
snapshots, assembling the system, solving with PARDISO and recovering shear, then
rendering and saving one 828 × 564 px view.

### Normal components

![Rows show the Green–Lagrange strains E_xx, E_yy and E_zz for each fault type.](docs/gallery/fault-normal.png)

**The strongest positive normal strain changes direction between models.**
The normal fault shows a narrow red band in E<sub>xx</sub> (a), while the reverse
fault shows one in E<sub>zz</sub> (h). The x axis crosses strike, y follows strike and z points up.

<a name="tensor-correction-and-strike-slip-shear"></a>

### Shear components

![Rows show the tensor shears E_xy, E_xz and E_yz. The strike-slip model has a vertical band of positive E_xy.](docs/gallery/fault-shear.png)

**Positive E<sub>xy</sub> concentrates along the strike-slip fault** (c).
The median is **0.674** within 7.5 m of x = 0 and **0.000024** at distances of 50 m or more.
Both estimates use the same 70 m slab and determinant screen.
[Strike-slip statistics](docs/gallery/strike-slip-xy.csv) · [All fault fields](docs/gallery/fault-fields.csv)

<details>
<summary>How to read the tensors, colors and particle masks</summary>

The three models contain 82,564 particles after removing the driven shells.
The overview and component panels show 40,945 of them in the window
`−600 ≤ x ≤ 600 m`, `25 < y < 95 m`, `−600 ≤ z ≤ 0 m`. The calculation uses the
initial and final unwrapped particle coordinates. Gray marks particles outside
`0 < det(F) < 2`. The statistics exclude these particles.

For the fault models, **E = (FᵀF − Id) / 2** is the Green–Lagrange strain and **Id**
is the identity matrix. The symmetric tensor has six independent entries.
The off-diagonal values are tensor shears, with xy = yx, xz = zx and yz = zy.
All six maps use the same dimensionless scale and saturate at ±1.

For either strain tensor **A** used here, the first invariant is **I₁ = tr(A)**.
Subtracting **I₁ Id / 3** gives the deviator **D**. The second deviatoric invariant
**J₂ = ½ Σᵢⱼ Dᵢⱼ²** includes both entries of each shear pair. We checked both
invariants against the principal strains. The fractional volume change is **det(F) − 1**.

</details>

## Nankai wedge

![37 saved 3D stages of marker beds and the second deviatoric invariant during shortening of the Nankai wedge.](docs/gallery/nankai-evolution.gif)

**Folded beds and high J₂ extend seaward as shortening increases.**
The upper view tracks marker beds. The lower view shows distortion in the same
particles. Landward is left. The 37 saved stages span **1.092–39.969 km** of
shortening, with no vertical exaggeration. Dividing by the assumed convergence
rate of 42 km/Myr gives **0.026–0.952 Myr** of equivalent model time.

### Six components through time

![Three normal and three shear components of cumulative Hencky strain through all 37 stages.](docs/gallery/nankai-components.gif)

**Inclined bands are clearest in h<sub>xz</sub>** (d). The left column shows the
normal components and the right shows the shear components of cumulative
Hencky strain **h = ½ ln(FFᵀ)**. Each scale spans −1 to +1.
[Full-resolution final stage](docs/gallery/nankai-tensor.png)

### Invariants through time

![Mean I₁ and J₂ with particle percentiles over 37 stages. Dotted lines mark the particle addition at 29.510 km.](docs/gallery/nankai-invariants.png)

**Mean J₂ drops from 1.69 to 1.22 when new particles enter at 29.510 km.**
The tracked population grows from 27,571 to 37,424, with new particles starting
at zero strain. The drop alone cannot establish unloading. Points show particle
means and shading spans the 10th–90th percentiles. At 39.969 km, the means
are **I₁ = 0.0569** and **J₂ = 1.778**.
[Download all 37 stages and particle counts](docs/gallery/nankai-fields.csv)

<details>
<summary>Which particles enter the animations and the statistics?</summary>

The animations use the saved 3D particle renders from the Nankai PFC model
(`run25cg`). Each frame fits the current particle extent. Gray in the strain views
marks a missing field or a failed incremental check, which requires
`0 < det(F_increment) < 2` throughout the particle history.
The distortion colors use the exact conversion **J₂ = ¾ d²** from the saved
equivalent Hencky strain **d**. We verified it against all six components at each stage.

We computed I₁ and J₂ directly from the six saved components for the curves and CSV.
Those statistics also require a positive cumulative determinant and agreement between
I₁ and ln det(F) within `3 × 10⁻⁶ + 10⁻⁵ |I₁|`. At the last stage 31,368 of 36,482
particles pass the history check. The additional check excludes 101, including 11
with nonpositive cumulative determinants, leaving **31,267** for the statistics.

</details>

### A separate wedge experiment

![All six components, I₁ and J₂ from the settled and converged positions of 9,198 matched particles in a second wedge model.](docs/gallery/nankai-pair.png)

**The landward end shows negative E<sub>xx</sub> and high J₂.**
This independent run compares the settled and converged positions of **9,198 matched
particles** on 48,921 reference tetrahedra. We unwrapped lateral motion across
the 1.6 km periodic boundary. These eight views use Green–Lagrange strain in the
model frame and share the settled geometry. The signed scale spans ±0.002 and
J₂ uses a logarithmic scale.

## Published Figure 2

![An and So (2026), Figure 2. Shear strain in x–z sections through three rift models at three stages of extension.](docs/gallery/cee-figure-2.png)

**[Figure 2 from An and So (2026)](https://www.nature.com/articles/s43247-026-03411-4/figures/2).**
The published rift models M1, M3 and M5 show E<sub>xz</sub> on x–z sections at
y = 15 km for stretching factors β = 1.14, 1.27 and 1.40.

© The Author(s) 2026. Reproduced unchanged for noncommercial research from
[Communications Earth & Environment](https://doi.org/10.1038/s43247-026-03411-4)
under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
This figure retains its publication license.

## Run an example

The [included strike-slip example](txt_strikeslip/README.md) contains 52,995
particles. It is a separate dataset from the research models above.

```bash
python -m pip install numpy scipy matplotlib vtk
python strain_analysis.py --init txt_strikeslip/init_pos3.txt --pos txt_strikeslip/pos_3.txt --alpha 125 --q-min 0.05 --solver auto --out strain.npz
```

[The strain analysis](strain_analysis.py) writes **F**, **E**, principal strains
and volume change to `strain.npz`. To compute the two invariants from that file, use

```python
import numpy as np

with np.load("strain.npz") as result:
    E = result["E"].astype(float)
I1 = np.trace(E, axis1=1, axis2=2)
D = E - I1[:, None, None] * np.eye(3) / 3
J2 = 0.5 * np.sum(D**2, axis=(1, 2))
```

<details>
<summary>Solver options and related workflows</summary>

[The solver](igfem_solver.py) factors one scalar mass matrix for all nine
components of **F**. For PARDISO, install `pypardiso==0.4.6` with a compatible
Intel MKL runtime. The default `--solver auto` uses PARDISO when available and
SciPy SuperLU otherwise. Select either explicitly with `--solver pardiso` or
`--solver superlu`.

[Build a tetrahedral mesh](make_mesh.py) · [Process PFC exports](pfc_pipeline.py) ·
[Compute seismic velocities](vp_from_strain.py) · [Generate a synthetic section](seismic_section.py)

</details>

## Citations

- **Method** · Soojung An, Byung-Dal So and Hyun Na Kim (2023).
  [New Particle-Wise Finite Element Strain Analysis for Discrete Displacement of Fold-And-Thrust Belt and Horst-And-Graben Models](https://doi.org/10.1029/2023EA002984).
  *Earth and Space Science*, **10**(10), e2023EA002984.
- **3D application** · Soojung An and Byung-Dal So (2026).
  [Discrete element modeling reveals crustal strength control on fault architecture with global hydrocarbon distribution implications](https://doi.org/10.1038/s43247-026-03411-4).
  *Communications Earth & Environment*, **7**, 405.
