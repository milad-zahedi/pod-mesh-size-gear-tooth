# Experiment log

Every run, including the improvement re-run. All runs on a 2017 dual-core laptop, CPU only.
Software: Python 3.9.6, scikit-fem 11.0, gmsh 4.15, SciPy 1.13, NumPy 2.0.

## Model (fixed for all runs)
- **Gear:** spur gear, m = 4 mm, z = 20, α = 20°, addendum 1.0 m, dedendum 1.25 m, rack tip radius ρ = 0.38 m = 1.52 mm, no shift.
- **Profile:** a true involute flank. The root fillet is the exact trochoid envelope of the rounded rack tip (`gear_geom.py`).
- **Geometry check:** the gap at the fillet/involute junction is 2e-8 mm, with a 0.44° kink from sampling the curve. Form radius 37.64 mm (base radius 37.59 mm). Minimum fillet curvature radius 1.788 mm.
- **Domain:** a 3-tooth sector (±27°), rim down to r_i = 23 mm, inner arc clamped. Plane stress, unit thickness, E = 210 GPa, ν = 0.3, P2 triangles.
- **Load:** an elliptic pressure patch on the right flank of the middle tooth. Half-width 1 mm along the involute arc length, total 100 N/mm, tilt β from the flank normal.
- **Stress:** L2-projected nodal values. Peak = max σ1 on the tension-side (loaded side) fillet nodes of the middle tooth.

## Runs

| # | Script | What / why | Inputs | Runtime | Result |
|---|---|---|---|---|---|
| 1 | 01_convergence.py | Mesh convergence, first try | tip load s0 = 5.66 mm, β = 0; h = m/2 … m/80 | ~8 s | Peaks 71.8 / 85.7 / 85.7 / 85.5 / 85.6 / 85.5 MPa. The applied resultant varied 99.6–104.2 N/mm with the mesh. |
| 2 | 02_snapshots.py | 30 training cases (scrambled Halton, seed 0) + 10 test cases (seed 1) on 4 mesh levels, interpolated to the fine mesh | s0 ∈ [1.35, 5.66] mm, β ∈ ±10° | ~6 s | Tip deflection on the medium mesh differed by ~1 % from the fine mesh, traced to the mesh-dependent load resultant. Superseded by run 4. |
| 3 | 03_pod.py | POD, first try | 5 scenarios | 16 s | Superseded by run 4. |
| 4 | gear_fea.py fix, then runs 1–3 again | **Improvement:** the load vector is scaled so that the resultant is exactly 100 N/mm on every mesh, as an FEA user specifies a total force. The raw resultant was mesh-dependent by up to 4 % (m/2). | same as runs 1–3 | ~30 s | Valid set, below. |
| 5 | 04_robustness.py | Does the mixed-mesh result depend on luck, i.e. on which case gets which mesh? 20 random assignments (10/10/10). | B and D, σ1 POD-RBF at 99.99 % energy | ~20 s | B: mean peak error 1.07–2.55 % (median 2.01 %). D: 3.76–11.5 % (median 8.70 %). |
| 6 | make_figures.py | Figures | results/ | ~20 s | figures/ |
| 7 | 03_pod.py, 04_robustness.py again | **Improvement:** both steps now read the mesh saved by step 2 instead of meshing again. New metric: relative σ1 error over all nodes of the tension-side fillet, not only the peak. The list of fillet nodes no longer contains the four nodes on the clamped inner arc (they never held the peak). `meshio` added to the requirements (gmsh import needs it). | results/ | ~20 s each | All earlier numbers unchanged (differences below 1e-10). New table below. |

## Results (run 4)

### Convergence (tip load, β = 0)

| level | h at fillet | DOFs | peak σ1 [MPa] | vs m/80 |
|---|---|---|---|---|
| m/2 | 2.0 mm | 1,524 | 68.94 | −19.4 % |
| m/5 | 0.8 mm | 2,504 | 85.03 | −0.6 % |
| m/10 | 0.4 mm | 4,138 | 86.08 | +0.6 % |
| m/20 | 0.2 mm | 8,962 | 85.62 | +0.1 % |
| m/40 | 0.1 mm | 23,882 | 85.56 | +0.04 % |
| m/80 | 0.05 mm | 72,464 | 85.53 | ref |

Tip deflection: 7.06 / 7.29 / 7.32 / 7.33 / 7.33 / 7.34 µm (monotone).

### Discretisation error on the 10 test cases (own mesh vs fine)

| level | peak σ1 error | tip deflection error |
|---|---|---|
| medium | +0.3 % mean | −0.1 % |
| coarse | −1.1 … −3.7 % (mean −2.3 %) | −0.4 … −0.9 % |
| very coarse | −17 … −22 % | −3 … −4 % |

### Interpolation only (no POD)
Each test case is mapped to the fine reference mesh, and the peak σ1 is read from the interpolated nodal σ1.
- **Coarse:** −4.6 % (vs −2.3 % on its own mesh). Interpolation roughly doubles the peak error.
- **Medium:** −0.4 %.
- **Very coarse:** −20.9 %.

Of the 4,481 reference nodes, 174 / 177 / 178 lie outside the coarse / medium / very coarse mesh. The cause is that straight element edges cut the curved boundary. These nodes are extrapolated from the nearest element.

### POD (10 unseen test cases; truth = fine-mesh FEA; modes at 99.99 % energy)

| scenario | σ1 modes 99.9 / 99.99 % | POD-RBF σ1 field L2 | POD-RBF peak error, mean (max) | U modes 99.99 % | POD-Galerkin peak |
|---|---|---|---|---|---|
| A one mesh (fine) | 9 / 18 | 2.41 % | **0.08 %** (0.37 %) | 4 | 0.70 % |
| B mixed c/m/f (10/10/10) | 9 / 19 | 2.67 % | **1.13 %** (3.80 %) | 4 | 0.88 % |
| C all coarse | 7 / 12 | 3.28 % | 4.45 % (5.35 %) | 4 | 1.60 % |
| D mixed very coarse/m/f | 11 / 20 | 3.91 % | 4.99 % (19.6 %) | 4 | 2.58 % |
| E all very coarse | 6 / 9 | 10.0 % | 20.95 % (23.6 %) | 4 | 4.05 % |

- **Displacement POD:** 2 / 4 modes at 99.9 / 99.99 % in every scenario. Displacement hardly notices the mesh; stress does.
- **"More modes" hypothesis:**
  - weak for c/m/f: 9 vs 9 modes at 99.9 %, 19 vs 18 at 99.99 %;
  - mild with a very coarse mesh in the mix: 11 vs 9.
- **All-coarse sets need fewer modes** (7 and 6), because coarse meshes smooth out the detail. Fewer modes there does not mean a better model.
- **Error vs modes kept (`pod_curves.npz`):** the mean peak error flattens from about 9–12 modes on. At 30 modes it is 0.09 / 1.16 / 5.04 % (A / B / D), so more modes do not remove the error.
- **POD-Galerkin** uses the true stiffness and load on the reference mesh. Its peak error is less sensitive to the mesh than that of the data-driven POD-RBF on stress. Over the whole fillet it is not better in the mixed sets (B and D, see run 7).

### Whole fillet, not only the peak (run 7)
Mean of the 10 test cases, modes at 99.99 % energy.

| scenario | POD-RBF on σ1: peak / whole fillet | POD-RBF on displacement: peak / whole fillet | POD-Galerkin: peak / whole fillet |
|---|---|---|---|
| A | 0.08 % / 0.17 % | 0.38 % / 0.88 % | 0.70 % / 1.62 % |
| B | 1.13 % / 1.33 % | 0.98 % / 2.41 % | 0.88 % / 2.70 % |
| C | 4.45 % / 4.54 % | 1.29 % / 4.75 % | 1.60 % / 4.78 % |
| D | 4.99 % / 5.04 % | 2.49 % / 8.98 % | 2.58 % / 8.17 % |
| E | 20.95 % / 21.9 % | 1.18 % / 20.5 % | 4.05 % / 19.6 % |

- When the stress is recomputed from a displacement model on the fine mesh, the peak can land close to the right value (E: 1.18 % and 4.05 %) while the stress over the whole fillet is still about 20 % off.
- A small peak error alone does not show that the model is good.
