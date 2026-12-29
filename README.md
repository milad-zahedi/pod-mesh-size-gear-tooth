[![Three meshes of one gear tooth: can they go into one POD model?](figures/cover.png)](https://youtu.be/U1KxC7GLwcg)

# POD on FEA snapshots: does the mesh size matter?

**Can FEA results computed on different mesh sizes go into one POD reduced-order model, and what does it cost?**

This is a small, fully reproducible study on a spur gear tooth with a root fillet. It was run on a laptop CPU in a few minutes.

**▶ [Watch the 6-minute video](https://youtu.be/U1KxC7GLwcg):** what POD is, step by step, and what happened when I mixed three meshes.

> **Scope.** A small 2D plane-stress test, not a general verdict.
> One gear tooth, one material, two load parameters, 30 training snapshots, simulated data only.
> The numbers show what happened on this problem. Other geometries, fields, ROM types or data sizes can behave differently.

**The result in one picture:**

![Mean error of the fillet peak: one mesh 0.08 %, mixed meshes 1.1 %, very coarse in the mix 5.0 %, with 20 random shuffles](figures/video/shuffles.jpg)

The images on this page are scenes from the video, drawn from the data of this study (see [`results/`](results)).
In the images, a *hidden load* is an unseen test case and a *pattern* is a POD mode.

## What is POD?

POD (Proper Orthogonal Decomposition) builds a reduced-order model from a set of FEA results:
1. Every result (snapshot) becomes one column of a matrix X.
2. The SVD X = U Σ Vᵀ gives the dominant spatial patterns (modes).
3. A new load case is predicted as a weighted sum of a few modes, without a new FEA run.

![One FEA result written as a weighted sum of patterns: 18 weights replace 4,481 stress values](figures/video/recipe.jpg)

![POD in four steps: solve, stack, find the modes, read the weights](figures/video/four_steps.jpg)

## Question

Step 1 only works if every column has the same length, which means every snapshot is on the same mesh.
In practice, FEA results often come from different meshes. The usual workaround is to interpolate every snapshot onto one reference mesh.

![The same gear tooth with a coarse, a medium and a fine mesh](figures/video/three_meshes.jpg)

**This study compares two cases:**
- (A) all snapshots on one mesh;
- (B–E) snapshots on mixed mesh sizes, interpolated onto one reference mesh.

It then measures the effect on the modes and on the predicted peak stress.

## Model

| | |
|---|---|
| ![FEA model: three teeth, clamped at the rim](figures/video/gear_model.jpg) | ![Stress is highest at the root fillet](figures/video/fillet_peak.jpg) |
| Three-tooth sector, clamped at the rim, pressure patch on the middle tooth | The load bends the tooth. The peak sits in the root fillet. |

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

![Mesh convergence of the fillet peak from 2 mm to 0.05 mm](figures/video/mesh_convergence.jpg)

## Method

### POD on one mesh

| | |
|---|---|
| ![30 runs build the model, 10 stay hidden](figures/video/training_data.jpg) | ![Snapshot matrix with 30 columns](figures/video/snapshot_matrix.jpg) |
| 30 load cases build the model, 10 unseen cases test it | 30 results side by side: the snapshot matrix |

![SVD takes out the strongest pattern, then looks again](figures/video/svd.jpg)

![First four POD modes of the stress snapshots](figures/video/modes.jpg)

![Share of the energy still missing against the number of patterns kept](figures/video/modes_to_keep.jpg)

The weights for a new load come from a smooth surface through the 30 known weights, one surface per mode:

| | |
|---|---|
| ![Surface through the 30 known weights of mode 1](figures/video/weight_surface.jpg) | ![One surface per mode gives the full stress field](figures/video/new_load.jpg) |
| Read the weight of mode 1 for a load that was never run | Weights × modes give the full stress field |

- **POD-RBF (non-intrusive):**
  - Plain SVD of the snapshot matrix (no mean subtraction).
  - The modal coefficients are interpolated over the normalised (s0, β) with a thin-plate-spline RBF.
  - Applied to the nodal σ1 field and to displacement.
- **POD-Galerkin (intrusive check):** reduced stiffness and load on the reference mesh, displacement only.
- **Modes:** chosen at 99.99 % singular-value energy. Truth = fine-mesh FEA of the 10 unseen test cases.

### Snapshots on different meshes

![Different meshes give columns of different length](figures/video/column_length.jpg)

| | |
|---|---|
| ![Node 60 is a different point on every mesh](figures/video/node_60.jpg) | ![The usual fix: map every result onto one mesh](figures/video/usual_fix.jpg) |
| The same node number is a different point on every mesh | The usual fix: interpolate everything onto the finest mesh |

![Some reference nodes fall outside the coarse mesh](figures/video/nodes_outside.jpg)

- **Interpolation:** every coarser snapshot is mapped onto the fine reference mesh. About 175 of the 4,481 reference nodes lie just outside each coarser mesh, because straight element edges cut the curved boundary. Those nodes are extrapolated from the nearest element.

| scenario | training snapshots (30) |
|---|---|
| A | all on the fine mesh (one mesh) |
| B | 10 coarse + 10 medium + 10 fine, interpolated |
| C | all coarse, interpolated (control: coarse error without mixing) |
| D | 10 very coarse + 10 medium + 10 fine, interpolated |
| E | all very coarse, interpolated |

## Results (10 unseen test cases)

![One hidden load: 1 mode, 2 modes, all 18 modes and the FEA result](figures/video/hidden_load.jpg)

| scenario | σ1 modes 99.9 / 99.99 % | POD-RBF peak σ1 error, mean (worst) | σ1 field L2 error | POD-Galerkin peak error |
|---|---|---|---|---|
| A one mesh | 9 / 18 | **0.08 %** (0.37 %) | 2.41 % | 0.70 % |
| B mixed c/m/f | 9 / 19 | **1.13 %** (3.80 %) | 2.67 % | 0.88 % |
| C all coarse | 7 / 12 | 4.45 % (5.35 %) | 3.28 % | 1.60 % |
| D mixed vc/m/f | 11 / 20 | **4.99 %** (19.6 %) | 3.91 % | 2.58 % |
| E all very coarse | 6 / 9 | 20.95 % (23.6 %) | 10.0 % | 4.05 % |

The stress along the root fillet, for the unseen case with the largest error:

![Stress along the fillet: one mesh follows the FEA curve, mixed meshes are slightly lower](figures/video/curve_one_vs_mixed.jpg)

![Stress along the fillet with a very coarse mesh in the mix: the peak drops from 84.1 to 67.6 MPa](figures/video/curve_very_coarse.jpg)

**Robustness:** 20 random assignments of which training case gets which mesh. The mean peak error ranges over:
- B: 1.07–2.55 % (median 2.01 %);
- D: 3.76–11.5 % (median 8.70 %).

**Interpolation alone (no POD):** test cases mapped to the reference mesh, peak σ1 error.
- coarse: −4.6 %, against −2.3 % on its own mesh;
- medium: −0.4 %;
- very coarse: −20.9 %.

![Interpolation alone lowers the peak, before any POD](figures/video/interpolation.jpg)

### Findings
1. **On one mesh, POD is almost exact.** The peak stress of unseen load cases is within 0.08 % on average.
2. **Mixed meshes cannot be stacked directly.** The stress columns have 1,252, 2,069 and 4,481 entries (one per node), the displacement columns twice as many. Interpolation onto one reference mesh makes the matrix possible, but it does not make the data accurate.
3. **The model inherits the error of its coarsest snapshots.** Mixed meshes cost about 1 % at the peak on average. With a very coarse mesh in the mix the cost is about 5 %, and almost 20 % in the worst case.
4. **More modes do not fix it.** The error curves flatten after about 9–12 modes. At 30 modes they read 0.09 / 1.16 / 5.04 % (A / B / D).
5. **Nothing warns you.** The singular-value decay of A, B and D looks almost the same, and the mode count changes only a little. In the all-coarse sets it even drops, because a coarse mesh smooths out detail.
6. **Displacement hardly notices the mesh. Stress does.** Displacement POD needs 2 / 4 / 6 modes (99.9 / 99.99 / 99.999 %) in every scenario. (All very coarse needs 5 at 99.999 %.)

![More modes do not fix the error](figures/video/more_modes.jpg)

![Displacement hardly notices the mesh, stress does](figures/video/displacement_vs_stress.jpg)

| | |
|---|---|
| ![18, 19 or 20 modes: nothing warns you](figures/video/nothing_warns.jpg) | ![A POD model is never more accurate than its FEA](figures/video/never_more_accurate.jpg) |
| The mode count gives no warning (finding 5) | All snapshots very coarse: POD copies the FEA error |

![Three rules before running the snapshots](figures/video/three_rules.jpg)

**Lesson:** a POD model cannot be more accurate than the FEA it learns from. Fix one converged mesh before generating snapshots, and check the peak of a few cases against a full FEA run.

Full details of every run are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

Plain versions of the plots, rebuilt from the data by `src/make_figures.py`, are in [figures/1_problem](figures/1_problem), [figures/2_method](figures/2_method) and [figures/3_results](figures/3_results).

## Repository layout

```
src/
  gear_geom.py         involute flank + exact trochoid root fillet (geometry library)
  gear_fea.py          gmsh sector mesh, P2 plane-stress model, pressure load, stress recovery, mesh-to-mesh interpolation
  01_convergence.py    mesh convergence m/2 ... m/80             -> results/convergence.json
  02_snapshots.py      30 train + 10 test cases on 4 mesh levels  -> results/snapshots.npz, snapshots_meta.json, meshes.npz
  03_pod.py            scenarios A-E, POD-RBF + POD-Galerkin       -> results/pod_results.json, pod_curves.npz
  04_robustness.py     20 random mesh assignments for B and D     -> results/robustness.json
  make_figures.py      rebuilds the plain plots in figures/1_problem, 2_method, 3_results
results/               all outputs used in this README
figures/               video/ and cover.png (scenes from the video); 1_problem, 2_method, 3_results (plain plots)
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
