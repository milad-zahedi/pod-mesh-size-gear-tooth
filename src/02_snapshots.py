"""Step 2: FEA snapshots. 30 train (Halton) + 10 test (random) load cases on 4 mesh levels.
Levels: coarse m/5, medium m/10, fine m/20, plus very_coarse m/2 as a sensitivity check.
Every snapshot is also interpolated onto the fine reference mesh (displacement and nodal sigma1).
Output: results/snapshots.npz, results/snapshots_meta.json, results/meshes.npz
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # paths below are relative to the repo root

import json
import time
import numpy as np
from scipy.stats import qmc
import gear_fea as f
import gear_geom as g

N_TRAIN, N_TEST = 30, 10
LEVELS = {"very_coarse": g.M / 2, **f.LEVELS}
REF = "fine"

h = qmc.Halton(d=2, scramble=True, seed=0).random(N_TRAIN)
r = np.random.default_rng(1).random((N_TEST, 2))
U01 = np.vstack([h, r])
S0 = f.S0_MIN + U01[:, 0] * (f.S0_MAX - f.S0_MIN)
BETA = -f.BETA_MAX + U01[:, 1] * 2 * f.BETA_MAX
params = np.stack([S0, BETA], 1)

models = {}
t_build = {}
for name, hh in LEVELS.items():
    t0 = time.perf_counter()
    models[name] = f.Model(f.make_mesh(hh))
    t_build[name] = time.perf_counter() - t0
ref = models[REF]
out, meta = {}, {"levels": {}, "params": params.tolist(), "n_train": N_TRAIN, "n_test": N_TEST,
                 "param_names": ["s0_mm_along_involute", "beta_rad"], "ref": REF}
meshes = {}
for name, m in models.items():
    t0 = time.perf_counter()
    U = np.zeros((m.ndof, len(params)))
    for k, (s0, b) in enumerate(params):
        U[:, k] = m.solve(s0, b)[0]
    t_solve = time.perf_counter() - t0
    S1 = m.sigma1(U)
    peaks = S1[m.fil_dofs_R].max(axis=0)
    tips = np.array([m.tip_point_disp(U[:, k]) for k in range(len(params))])
    t1 = time.perf_counter()
    if name == REF:
        Uref, S1ref, outside = U.copy(), S1.copy(), 0
    else:
        P, bv = f.probe_matrix(m.sb, ref.sb.doflocs)
        Uref = np.zeros((ref.ndof, len(params)))
        ib = ref.basis.split_indices()
        ia = m.basis.split_indices()
        Uref[ib[0]] = P @ U[ia[0]]
        Uref[ib[1]] = P @ U[ia[1]]
        S1ref = P @ S1
        outside = int((bv < -1e-9).sum())
    t_int = time.perf_counter() - t1
    out[f"U_{name}"] = U
    out[f"Uref_{name}"] = Uref
    out[f"S1ref_{name}"] = S1ref
    out[f"S1own_{name}"] = S1
    out[f"peak_{name}"] = peaks
    out[f"tip_{name}"] = tips
    meshes[f"p_{name}"] = m.mesh.p
    meshes[f"t_{name}"] = m.mesh.t
    meta["levels"][name] = {"h_fillet_mm": LEVELS[name], "n_elem": int(m.mesh.nelements), "ndof": int(m.ndof),
                            "n_nodes_P2": int(m.sb.N), "t_build_s": t_build[name], "t_solve_all_s": t_solve,
                            "t_per_case_s": t_solve / len(params), "t_interp_s": t_int,
                            "ref_points_outside_src_mesh": outside}
    print(name, meta["levels"][name], "peak range", peaks.min().round(2), peaks.max().round(2))
np.savez_compressed("results/snapshots.npz", params=params, **out)
np.savez_compressed("results/meshes.npz", **meshes)
json.dump(meta, open("results/snapshots_meta.json", "w"), indent=1)
