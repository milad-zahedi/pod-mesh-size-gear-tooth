"""Step 4: robustness of the mixed-mesh result to WHICH training cases get which mesh.
20 random assignments (each level exactly 10 of the 30) for B (coarse/medium/fine) and D (very_coarse/medium/fine).
POD-RBF on sigma1, modes at 99.99 % energy. Output: results/robustness.json
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # paths below are relative to the repo root

import json
import numpy as np
from scipy.interpolate import RBFInterpolator
import gear_fea as f

d = np.load("results/snapshots.npz")
NT = 30
params = d["params"]
tr, te = np.arange(NT), np.arange(NT, len(params))
ref = f.Model(f.make_mesh(f.LEVELS["fine"]))
lo = np.array([f.S0_MIN, -f.BETA_MAX]); hi = np.array([f.S0_MAX, f.BETA_MAX])
X01 = (params - lo) / (hi - lo)
St = d["S1ref_fine"][:, te]
peak_t = St[ref.fil_dofs_R].max(0)


def run(levels):
    XS = np.stack([d[f"S1ref_{l}"][:, k] for k, l in zip(tr, levels)], 1)
    P, s, _ = np.linalg.svd(XS, full_matrices=False)
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    r9, r99 = int(np.searchsorted(e, 0.999) + 1), int(np.searchsorted(e, 0.9999) + 1)
    Pr = P[:, :r99]
    a = RBFInterpolator(X01[tr], (Pr.T @ XS).T, kernel="thin_plate_spline")(X01[te]).T
    Sp = Pr @ a
    pe = 100 * (Sp[ref.fil_dofs_R].max(0) / peak_t - 1)
    return r9, r99, float(np.mean(np.abs(pe))), float(np.max(np.abs(pe)))


rng = np.random.default_rng(7)
out = {}
for name, lv in {"B_mixed_c_m_f": ["coarse", "medium", "fine"], "D_mixed_vc_m_f": ["very_coarse", "medium", "fine"]}.items():
    rows = []
    for _ in range(20):
        assign = np.array(lv * 10)
        rng.shuffle(assign)
        rows.append(run(list(assign)))
    rows = np.array(rows)
    out[name] = {"modes_999": rows[:, 0].tolist(), "modes_9999": rows[:, 1].tolist(),
                 "peak_mean_abs_err_pct": rows[:, 2].tolist(), "peak_max_abs_err_pct": rows[:, 3].tolist(),
                 "summary": {"peak_mean_abs_err_pct_median": float(np.median(rows[:, 2])),
                             "peak_mean_abs_err_pct_min": float(rows[:, 2].min()),
                             "peak_mean_abs_err_pct_max": float(rows[:, 2].max()),
                             "modes_999_range": [int(rows[:, 0].min()), int(rows[:, 0].max())],
                             "modes_9999_range": [int(rows[:, 1].min()), int(rows[:, 1].max())]}}
    print(name, out[name]["summary"])
out["A_same_fine_reference"] = dict(zip(["modes_999", "modes_9999", "peak_mean_abs", "peak_max_abs"], run(["fine"] * NT)))
print(out["A_same_fine_reference"])
json.dump(out, open("results/robustness.json", "w"), indent=1)
