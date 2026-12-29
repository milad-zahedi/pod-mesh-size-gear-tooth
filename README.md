[![Three meshes of one gear tooth: can they go into one POD model?](figures/cover.png)](https://youtu.be/U1KxC7GLwcg)

# POD on FEA snapshots: does the mesh size matter?

**Can FEA results computed on different mesh sizes go into one POD reduced-order model, and what does it cost?**

This is a small, fully reproducible study on a spur gear tooth with a root fillet. It was run on a laptop CPU in a few minutes.

**▶ [Watch the 6-minute video](https://youtu.be/U1KxC7GLwcg):** what POD is, step by step, and what happened when I mixed three meshes.

> **Scope.** A small 2D plane-stress test, not a general verdict.
> One gear tooth, one material, two load parameters, 30 training snapshots, simulated data only.
> The numbers show what happened on this problem. Other geometries, fields, ROM types or data sizes can behave differently.

## Result

![Stress field of one unseen load, and the error of three POD models: one mesh 0.08 %, mixed meshes 1.1 %, very coarse in the mix 5.0 % mean peak error](figures/study/error_maps.jpg)

The first tooth is the FEA stress field of one unseen load, the worst of the ten for the mixed sets. The other three show how far each POD model is off, node by node. The palest colour means below 2 MPa.

- **One mesh for all snapshots:** the peak stress of unseen loads is 0.08 % off on average.
- **Mixed meshes:** about 1 % off. With a very coarse mesh in the mix: about 5 % off, and almost 20 % in the worst case.
- **More modes do not fix it,** and the number of modes gives no warning.

The figures on this page are drawn from the data in [`results/`](results).

## Quick start

Needs Python 3.9 or newer (tested on 3.9 and 3.13). No GPU.

```bash
git clone https://github.com/milad-zahedi/pod-mesh-size-gear-tooth.git
cd pod-mesh-size-gear-tooth
pip install -r requirements.txt
python examples/minimal_pod.py
```

This is the whole POD model of [`examples/minimal_pod.py`](examples/minimal_pod.py), built from the stored FEA results:

```python
import numpy as np
from scipy.interpolate import RBFInterpolator

# One FEA run = one row of parameters and one column of nodal stress. Every column: same mesh, same node order.
d = np.load("results/snapshots.npz")
params, S = d["params"], d["S1ref_fine"]             # shapes (40 runs, 2 parameters) and (4481 nodes, 40 runs)
train, test = np.arange(30), np.arange(30, 40)

lo, hi = params[train].min(0), params[train].max(0)
x = (params - lo) / (hi - lo)                        # scale the parameters to 0..1

U, s, _ = np.linalg.svd(S[:, train], full_matrices=False)
energy = np.cumsum(s**2) / np.sum(s**2)
r = np.searchsorted(energy, 0.9999) + 1              # number of modes for 99.99 % of the energy
modes = U[:, :r]
weights = modes.T @ S[:, train]                      # one column of weights per run

surface = RBFInterpolator(x[train], weights.T, kernel="thin_plate_spline")
S_new = modes @ surface(x[test]).T                   # full stress field for loads that were not in the training runs

error = np.linalg.norm(S_new - S[:, test], axis=0) / np.linalg.norm(S[:, test], axis=0)
print(f"{r} modes, mean stress field error {100 * error.mean():.1f} %")   # every node counts the same
```

It prints `18 modes, mean stress field error 5.4 %`. Here every node counts the same, so the many small elements at the load and the fillet weigh more. Weighted by area, as in the results table below, the same model gives 2.4 %.

**To use it on your own data,** replace `params` and `S`:
- `params`: one row per FEA run, one column per input parameter.
- `S`: one column per FEA run, one row per node. All runs on **the same mesh, with the same node order**.
- Keep some runs out of the training, and compare them with the prediction before you trust it.
- Predict only inside the range of the training parameters.

## What is POD?

POD (Proper Orthogonal Decomposition) builds a reduced-order model from a set of FEA results:
1. Every result (snapshot) becomes one column of a matrix X.
2. The SVD X = U Σ Vᵀ gives the dominant spatial patterns (modes).
3. A new load case is predicted as a weighted sum of a few modes, without a new FEA run.

![The POD model step by step: 30 FEA runs, snapshot matrix, modes, weights; then a new load, its 18 weights, and the full stress field](figures/study/pod_steps.jpg)

![The first eight POD modes of the stress snapshots with their share of the energy](figures/study/modes.jpg)

## Question

Step 1 only works if every column has the same length, which means every snapshot is on the same mesh.
In practice, FEA results often come from different meshes. The usual workaround is to interpolate every snapshot onto one reference mesh.

![Different meshes do not stack: lists of different length, nodes that must be mapped, and nodes that fall outside](figures/study/mapping.jpg)

**This study compares two cases:**
- (A) all snapshots on one mesh;
- (B–E) snapshots on mixed mesh sizes, interpolated onto one reference mesh.

It then measures the effect on the modes and on the predicted peak stress.

## Model

![The model: spur gear, load position and angle on the flank, and the 40 load cases](figures/study/model_and_loads.jpg)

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

![The four mesh levels at the root fillet with their stress field: peak 67.4, 83.0, 84.5 and 84.1 MPa for the same load](figures/study/mesh_levels.jpg)

| level | h | P2 nodes | DOFs | fillet peak σ1, tip load | vs m/80 |
|---|---|---|---|---|---|
| very coarse | m/2 = 2.0 mm | 762 | 1,524 | 68.94 MPa | −19.4 % |
| coarse | m/5 = 0.8 mm | 1,252 | 2,504 | 85.03 MPa | −0.6 % |
| medium | m/10 = 0.4 mm | 2,069 | 4,138 | 86.08 MPa | +0.6 % |
| fine (reference) | m/20 = 0.2 mm | 4,481 | 8,962 | 85.62 MPa | +0.1 % |
| convergence check | m/40, m/80 | | 23,882 / 72,464 | 85.56 / 85.53 MPa | ref |

![Mesh convergence: stress along the fillet for six meshes, and peak stress against element size](figures/study/mesh_convergence.jpg)

## Method

- **POD-RBF (non-intrusive):**
  - Plain SVD of the snapshot matrix (no mean subtraction).
  - The modal coefficients are interpolated over the normalised (s0, β) with a thin-plate-spline RBF.
  - Applied to the nodal σ1 field and to displacement.
- **POD-Galerkin (intrusive check):** reduced stiffness and load on the reference mesh, displacement only.
- **Modes:** chosen at 99.99 % singular-value energy. Truth = fine-mesh FEA of the 10 unseen test cases.

### Snapshots on different meshes

- **Interpolation:** every coarser snapshot is mapped onto the fine reference mesh. About 175 of the 4,481 reference nodes lie just outside each coarser mesh, because straight element edges cut the curved boundary. Those nodes are extrapolated from the nearest element.

| scenario | training snapshots (30) |
|---|---|
| A | all on the fine mesh (one mesh) |
| B | 10 coarse + 10 medium + 10 fine, interpolated |
| C | all coarse, interpolated (control: coarse error without mixing) |
| D | 10 very coarse + 10 medium + 10 fine, interpolated |
| E | all very coarse, interpolated |

## Results (10 unseen test cases)

All errors are against the fine-mesh FEA.
*Peak* is the highest σ1 in the tension-side fillet, mean of the ten cases, with the worst case in brackets.
*Whole fillet* is the relative error of σ1 over all nodes of that fillet.

| scenario | σ1 modes 99.9 / 99.99 % | POD-RBF peak, mean (worst) | POD-RBF whole fillet | POD-RBF σ1 field L2 | POD-Galerkin peak | POD-Galerkin whole fillet |
|---|---|---|---|---|---|---|
| A one mesh | 9 / 18 | **0.08 %** (0.37 %) | 0.17 % | 2.41 % | 0.70 % | 1.62 % |
| B mixed c/m/f | 9 / 19 | **1.13 %** (3.80 %) | 1.33 % | 2.67 % | 0.88 % | 2.70 % |
| C all coarse | 7 / 12 | 4.45 % (5.35 %) | 4.54 % | 3.28 % | 1.60 % | 4.78 % |
| D mixed vc/m/f | 11 / 20 | **4.99 %** (19.6 %) | 5.04 % | 3.91 % | 2.58 % | 8.17 % |
| E all very coarse | 6 / 9 | 20.95 % (23.6 %) | 21.9 % | 10.0 % | 4.05 % | 19.6 % |

**Read the POD-Galerkin peak with care.** In row E it is only 4.05 % off, while the very coarse FEA itself misses the peak by 20.5 %. That does not make it a better model: over the whole fillet it is still 19.6 % off. The highest value lands close, the stress around it does not. So compare the stress along the fillet, not only one number.

![POD-Galerkin on very coarse snapshots: the peak is close, the rest of the fillet is not](figures/study/peak_vs_fillet.jpg)

The stress along the root fillet for all ten unseen loads. The mix with very coarse snapshots is worst for loads 5, 9 and 10. These are the only loads with a very coarse run among their two nearest training runs:

![Stress along the root fillet for all ten unseen loads: FEA and three POD models](figures/study/all_ten_loads.jpg)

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

![Singular values look alike for the three data sets, but the peak errors are 0.08, 1.1 and 5.0 %](figures/study/modes_vs_error.jpg)

**Lesson:** a POD model does not repair the FEA it learns from. Fix one converged mesh before generating snapshots, and check a few cases, over the whole critical region, against a full FEA run.

Full details of every run are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Plain plots, rebuilt from the data by `src/make_figures.py`, are in [figures/1_problem](figures/1_problem), [figures/2_method](figures/2_method) and [figures/3_results](figures/3_results).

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
examples/minimal_pod.py  the POD core in about 20 lines, to copy for your own data
results/               all outputs used in this README
figures/               study/ and cover.png (the figures of this page); 1_problem, 2_method, 3_results (plain plots)
docs/EXPERIMENTS.md    run log
```

## Reproduce

```bash
python src/01_convergence.py     # ~10 s
python src/02_snapshots.py       # ~6 s
python src/03_pod.py             # ~16 s
python src/04_robustness.py      # ~20 s
python src/make_figures.py       # ~20 s
```

Scripts can be run from any folder: they read and write `results/` and `figures/` at the repository root.
- The shipped `results/` let you run `make_figures.py` alone.
- Seeds are fixed.
- Steps 3 and 4 read the mesh saved by step 2 and check that it matches the snapshots.
- Timings are from a 2017 dual-core laptop CPU.

## References

- S. Ullmann, M. Rotkvic, J. Lang, *POD-Galerkin reduced-order modeling with adaptive finite element snapshots*, Journal of Computational Physics (2016), https://doi.org/10.1016/j.jcp.2016.08.018
- C. Gräßle, M. Hinze, *POD reduced order modeling for evolution equations utilizing arbitrary finite element discretizations*, arXiv:1701.05054 (2017)
- C. Geuzaine, J.-F. Remacle, *Gmsh: a 3-D finite element mesh generator*, IJNME 79 (2009), https://gmsh.info
- T. Gustafsson, G. D. McBain, *scikit-fem: a Python package for finite element assembly*, JOSS 5 (2020), https://github.com/kinnala/scikit-fem

## Cite

Use the "Cite this repository" button on GitHub, or [CITATION.cff](CITATION.cff).

## Author

Milad Zahedi. MIT License, see [LICENSE](LICENSE).
