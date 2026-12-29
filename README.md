[![Three meshes of one gear tooth: can they go into one POD model?](figures/cover.png)](https://youtu.be/U1KxC7GLwcg)

# POD on FEA snapshots: does the mesh size matter?

**Can FEA results computed on different mesh sizes go into one POD reduced-order model, and what does it cost?**

This is a small, fully reproducible study on a spur gear tooth with a root fillet. It was run on a laptop CPU in a few minutes.

**▶ [Watch the 6-minute video](https://youtu.be/U1KxC7GLwcg):** what POD is, step by step, and what happened when I mixed three meshes.

> **Scope.** A small 2D plane-stress test, not a general verdict.
> One gear tooth, one material, two load parameters, 30 training snapshots, simulated data only.
> The numbers show what happened on this problem. Other geometries, fields, ROM types or data sizes can behave differently.

![Fillet peak stress error per scenario](figures/3_results/peak_error_by_scenario.png)

## Question

POD (Proper Orthogonal Decomposition) builds a reduced-order model from a set of FEA results:
1. Every result (snapshot) becomes one column of a matrix X.
2. The SVD X = U Σ Vᵀ gives the dominant spatial patterns (modes).
3. A new load case is predicted as a weighted sum of a few modes, without a new FEA run.

Step 1 only works if every column has the same length, which means every snapshot is on the same mesh.
In practice, FEA results often come from different meshes. The usual workaround is to interpolate every snapshot onto one reference mesh.

**This study compares two cases:**
- (A) all snapshots on one mesh;
- (B–E) snapshots on mixed mesh sizes, interpolated onto one reference mesh.

It then measures the effect on the modes and on the predicted peak stress.

## Model

| item | value |
|---|---|
| gear | spur gear, module m = 4 mm, z = 20, pressure angle 20°, addendum 1.0 m, dedendum 1.25 m, no profile shift |
| tooth shape | true involute flank; the root fillet is the exact trochoid cut by the rounded rack tip (ρ = 0.38 m) |
| FEA domain | 3-tooth sector (±27°), rim to r = 23 mm, inner arc clamped |
| analysis | 2D plane stress, unit thickness, steel E = 210 GPa, ν = 0.3 |
| elements | P2 (6-node) triangles; gmsh mesh, scikit-fem solver; nodal stresses by L2 projection |
| load | elliptic pressure patch on the right flank of the middle tooth, half-width 1 mm, resultant exactly 100 N/mm on every mesh |
| parameters | load position s0 along the involute (1.35–5.66 mm) and load tilt β (±10°) |
| data | 30 training cases (scrambled Halton), 10 unseen test cases (random); every case solved on 4 meshes |
| quantity of interest | peak max-principal stress σ1 at the tension-side root fillet of the middle tooth |

### Mesh levels (element size h at the fillet and the loaded flank)

| level | h | P2 nodes | DOFs | fillet peak σ1, tip load | vs m/80 |
|---|---|---|---|---|---|
| very coarse | m/2 = 2.0 mm | 762 | 1,524 | 68.94 MPa | −19.4 % |
| coarse | m/5 = 0.8 mm | 1,252 | 2,504 | 85.03 MPa | −0.6 % |
| medium | m/10 = 0.4 mm | 2,069 | 4,138 | 86.08 MPa | +0.6 % |
| fine (reference) | m/20 = 0.2 mm | 4,481 | 8,962 | 85.62 MPa | +0.1 % |
| convergence check | m/40, m/80 | | 23,882 / 72,464 | 85.56 / 85.53 MPa | ref |

## Method

- **POD-RBF (non-intrusive):**
  - Plain SVD of the snapshot matrix (no mean subtraction).
  - The modal coefficients are interpolated over the normalised (s0, β) with a thin-plate-spline RBF.
  - Applied to the nodal σ1 field and to displacement.
- **POD-Galerkin (intrusive check):** reduced stiffness and load on the reference mesh, displacement only.
- **Interpolation:** every coarser snapshot is mapped onto the fine reference mesh. About 175 of the 4,481 reference nodes lie just outside each coarser mesh, because straight element edges cut the curved boundary. Those nodes are extrapolated from the nearest element.
- **Modes:** chosen at 99.99 % singular-value energy. Truth = fine-mesh FEA of the 10 unseen test cases.

| scenario | training snapshots (30) |
|---|---|
| A | all on the fine mesh (one mesh) |
| B | 10 coarse + 10 medium + 10 fine, interpolated |
| C | all coarse, interpolated (control: coarse error without mixing) |
| D | 10 very coarse + 10 medium + 10 fine, interpolated |
| E | all very coarse, interpolated |

## Results (10 unseen test cases)

| scenario | σ1 modes 99.9 / 99.99 % | POD-RBF peak σ1 error, mean (worst) | σ1 field L2 error | POD-Galerkin peak error |
|---|---|---|---|---|
| A one mesh | 9 / 18 | **0.08 %** (0.37 %) | 2.41 % | 0.70 % |
| B mixed c/m/f | 9 / 19 | **1.13 %** (3.80 %) | 2.67 % | 0.88 % |
| C all coarse | 7 / 12 | 4.45 % (5.35 %) | 3.28 % | 1.60 % |
| D mixed vc/m/f | 11 / 20 | **4.99 %** (19.6 %) | 3.91 % | 2.58 % |
| E all very coarse | 6 / 9 | 20.95 % (23.6 %) | 10.0 % | 4.05 % |

**Robustness:** 20 random assignments of which training case gets which mesh. The mean peak error ranges over:
- B: 1.07–2.55 % (median 2.01 %);
- D: 3.76–11.5 % (median 8.70 %).

**Interpolation alone (no POD):** test cases mapped to the reference mesh, peak σ1 error.
- coarse: −4.6 %, against −2.3 % on its own mesh;
- medium: −0.4 %;
- very coarse: −20.9 %.

### Findings
1. **On one mesh, POD is almost exact.** The peak stress of unseen load cases is within 0.08 % on average.
2. **Mixed meshes cannot be stacked directly.** The stress columns have 1,252, 2,069 and 4,481 entries (one per node), the displacement columns twice as many. Interpolation onto one reference mesh makes the matrix possible, but it does not make the data accurate.
3. **The model inherits the error of its coarsest snapshots.** Mixed meshes cost about 1 % at the peak on average. With a very coarse mesh in the mix the cost is about 5 %, and almost 20 % in the worst case.
4. **More modes do not fix it.** The error curves flatten after about 9–12 modes. At 30 modes they read 0.09 / 1.16 / 5.04 % (A / B / D).
5. **Nothing warns you.** The singular-value decay of A, B and D looks almost the same, and the mode count changes only a little. In the all-coarse sets it even drops, because a coarse mesh smooths out detail.
6. **Displacement hardly notices the mesh. Stress does.** Displacement POD needs 2 / 4 / 6 modes (99.9 / 99.99 / 99.999 %) in every scenario. (All very coarse needs 5 at 99.999 %.)

**Lesson:** a POD model cannot be more accurate than the FEA it learns from. Fix one converged mesh before generating snapshots, and check the peak of a few cases against a full FEA run.

Full details of every run are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Figures

### 1. Problem
| | |
|---|---|
| ![gear and model](figures/1_problem/gear_and_model.png) | ![tooth stress](figures/1_problem/tooth_stress.png) |
| Spur gear z = 20 and the modelled 3-tooth sector | Von Mises field, load near the tip. The study tracks the max-principal peak at the tension-side (right) fillet. The compression-side fillet shows a higher von Mises value. |

![Three mesh sizes for the same tooth](figures/1_problem/three_meshes.png)

### 2. Method
| | |
|---|---|
| ![cannot stack](figures/2_method/cannot_stack.png) | ![mesh convergence](figures/1_problem/mesh_convergence.png) |
| Snapshot vectors of different length cannot form one matrix | Mesh convergence of the fillet peak, m/2 to m/80 |

![First four POD modes of the stress snapshots](figures/2_method/pod_modes.png)

### 3. Results
![One load case on the very coarse and the fine mesh](figures/3_results/coarse_vs_fine_stress.png)

| | |
|---|---|
| ![error vs modes](figures/3_results/error_vs_modes.png) | ![singular values](figures/3_results/singular_values.png) |
| More modes do not remove the mesh error | Singular-value decay looks almost the same: no warning sign |

## Repository layout

```
src/
  gear_geom.py         involute flank + exact trochoid root fillet (geometry library)
  gear_fea.py          gmsh sector mesh, P2 plane-stress model, pressure load, stress recovery, mesh-to-mesh interpolation
  01_convergence.py    mesh convergence m/2 ... m/80             -> results/convergence.json
  02_snapshots.py      30 train + 10 test cases on 4 mesh levels  -> results/snapshots.npz, snapshots_meta.json, meshes.npz
  03_pod.py            scenarios A-E, POD-RBF + POD-Galerkin       -> results/pod_results.json, pod_curves.npz
  04_robustness.py     20 random mesh assignments for B and D     -> results/robustness.json
  make_figures.py      rebuilds every figure in figures/ (except cover.png) from the files in this repository
results/               all outputs used in this README
figures/               cover.png (from the video), 1_problem, 2_method, 3_results
docs/EXPERIMENTS.md    run log
```

## Reproduce

```bash
pip install -r requirements.txt
python src/01_convergence.py     # ~10 s
python src/02_snapshots.py       # ~6 s
python src/03_pod.py             # ~16 s
python src/04_robustness.py      # ~20 s
python src/make_figures.py       # ~20 s
```

Scripts can be run from any folder: they read and write `results/` and `figures/` at the repository root.
- The shipped `results/` let you run `make_figures.py` alone.
- Seeds are fixed.
- Timings are from a 2017 dual-core laptop CPU.

## References

- S. Ullmann, M. Rotkvic, J. Lang, *POD-Galerkin reduced-order modeling with adaptive finite element snapshots*, Journal of Computational Physics (2016), https://doi.org/10.1016/j.jcp.2016.08.018
- C. Gräßle, M. Hinze, *POD reduced order modeling for evolution equations utilizing arbitrary finite element discretizations*, arXiv:1701.05054 (2017)
- C. Geuzaine, J.-F. Remacle, *Gmsh: a 3-D finite element mesh generator*, IJNME 79 (2009), https://gmsh.info
- T. Gustafsson, G. D. McBain, *scikit-fem: a Python package for finite element assembly*, JOSS 5 (2020), https://github.com/kinnala/scikit-fem

## Author

Milad Zahedi. MIT License, see [LICENSE](LICENSE).
