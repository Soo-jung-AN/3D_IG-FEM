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

![Nankai wedge at 37 shortening stages. Each frame compares marker beds, signed xz shear, J₂ and a synthetic reflection section.](docs/gallery/nankai-evolution.gif)

**High strain follows the folds toward the trench.** Read each frame from top to bottom
to compare marker beds, signed shear, distortion and synthetic reflections.
Landward (+x) is **left**, seaward (−x) is **right**, and z points up.

We used the corrected IG-FEM solver on 38 saved PFC particle configurations from
`run25cg`. The 37 increments span **1.092–39.969 km** of shortening.
An assumed convergence rate of 42 km/Myr gives **0.026–0.952 Myr** of equivalent
model time. The first three views show particles in 3D. The bottom section
projects the slab onto the x–z plane. All frames have the same horizontal extent.

### Shear and relative motion

![Cumulative and incremental signed shear above the horizontal displacement contrast and measured relative displacement arrows.](docs/gallery/nankai-shear.png)

**In the final increment, negative shear concentrates along the base and turns
upward near the wedge front.** The cumulative field retains several dipping bands
farther landward.
Panel (a) shows cumulative Hencky shear h<sub>xz</sub>. Panel (b) shows shear
computed from the last two snapshots at 38.924 and 39.969 km of shortening.
Both use the same scale. In simple shear, blue (negative) means the upper
material moves seaward relative to the lower material. Red (positive) means
landward motion. Rotation and inclined structures can complicate this interpretation.

**Panel (c) checks direction directly from particle motion.** At x = 38.5 km
and midpoint z = −0.25 km, the upper group moved **429 m seaward and 474 m upward**
relative to the lower group. Arrows show the median
displacement of the upper group minus that of the lower group over the final
increment. Color shows its horizontal component in meters. Each pair occupies the
same 1 km interval in x, with 0.5 km tall bins centered 1 km apart in z.
Each bin contains at least six matched particles. For clarity, arrows appear
on alternate rows for vectors of at least 50 m. These contrasts include distributed
deformation and do not measure slip on an individual fault.
[Displacement contrasts](docs/gallery/nankai-motion.csv)

### Strain to synthetic seismic

![Zero-offset synthetic reflection section, reference section and their difference at 39.969 km of shortening.](docs/gallery/nankai-reflections.png)

**The deformed layering produces reflections even with the strain response switched off.**
At 39.969 km of shortening, the two sections have a correlation of **0.772**.
The root-mean-square amplitude of their difference is **0.637**
times that of panel (a), evaluated across the full section on common finite samples.

The strain-to-synthetic seismic (StoS) calculation applies the volume change
det(F) − 1 to P-wave speed and density. The reference section uses the same
deformed geometry and wavelet with the reference material properties.
Both sections use normal-incidence reflectivity and a Ricker wavelet
(3.05 Hz at the last stage). Shear and J₂ serve as structural
comparisons. The wavelet acts on impedance contrasts in two-way time, and
the panels show the result in depth coordinates.
[All 37 calculations, frequencies and grid sizes](docs/gallery/nankai-stos.csv)

### Tensor components and invariants

![All six signed components of Hencky strain, its trace I₁ and the deviatoric invariant J₂ over 37 stages.](docs/gallery/nankai-components.gif)

**The x–z shear component reveals the sign of deformation across the dipping bands.**
Panels (a–f) pair the three normal strains with the three tensor shears.
Panels (g) and (h) show I₁ and J₂. All signed maps saturate at ±1.
J₂ uses a logarithmic scale from 0.0001 to 10.
[Full-resolution final stage](docs/gallery/nankai-tensor.png)

![Particle means and 10th–90th percentiles of I₁ and J₂. A dotted line marks the addition of new particles.](docs/gallery/nankai-invariants.png)

**Mean J₂ falls from 1.82 to 1.34 when new particles enter at 29.510 km.**
The tracked population grows from 27,571 to 37,424. Newly introduced particles
start at zero strain, so the drop alone cannot establish unloading.
Points show means and shading spans the 10th–90th percentiles. At the last
stage, **mean I₁ is 0.0409 and mean J₂ is 2.045**.
[Strain statistics and particle counts](docs/gallery/nankai-fields.csv)

<details>
<summary>Particle selection and calculation details</summary>

The model has frictionless side walls 800 m apart. We match particles by ID,
exclude the rigid belt and build a new reference mesh for each increment.
We compose the incremental deformation gradients in double precision and
rotate the result into the geographic frame using the model tilt of 2.5°.
The singular values and left singular vectors give the spatial Hencky
strain **h = ½ ln(FFᵀ)**. The incremental map applies the same definition
to the last increment alone.

We require `0 < det(F_increment) < 2` at each step of a particle's history.
The cumulative maps and statistics also require a positive determinant and
agreement between I₁ and ln det(F) within `3 × 10⁻⁶ + 10⁻⁵ |I₁|`.
Gray marks flagged strain values. At the final stage **31,368 of 36,482**
particles pass both checks. For the synthetic sections, flagged particles
retain their reference properties. Motion estimates use matched positions
independently of the strain screen.

The section combines all particles across the slab using the eight nearest
projected centers and inverse squared distance weights. The separate 3D
calculation retains the cross-slab coordinate and computes a trace for each
horizontal grid location. Each stage uses the median P-wave speed divided by
four median particle diameters as the wavelet frequency. The reference and
strain-dependent calculations include the same seawater layer.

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

<details>
<summary>Horst-and-graben example and related work</summary>

From the repository root, [main.py](main.py) reads the reference and deformed
coordinates, contact forces, radii and tetrahedral mesh in [txt](txt).
Run `python main.py` and open `results/80-3.vtk` in ParaView.
Keep mesh points in the same order as the particle coordinates for new models.

[HM_DEM](https://github.com/Soo-jung-AN/HM_DEM) compares methods for estimating
seismic velocities from particle models. A planned comparison with ASPECT
will examine strain localization and central horst subsidence at equal bulk extension.

</details>

## Citations

- **Method** · Soojung An, Byung-Dal So and Hyun Na Kim (2023).
  [New Particle-Wise Finite Element Strain Analysis for Discrete Displacement of Fold-And-Thrust Belt and Horst-And-Graben Models](https://doi.org/10.1029/2023EA002984).
  *Earth and Space Science*, **10**(10), e2023EA002984.
- **3D application** · Soojung An and Byung-Dal So (2026).
  [Discrete element modeling reveals crustal strength control on fault architecture with global hydrocarbon distribution implications](https://doi.org/10.1038/s43247-026-03411-4).
  *Communications Earth & Environment*, **7**, 405.
