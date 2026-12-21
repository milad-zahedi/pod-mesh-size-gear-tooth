"""Step 1: mesh convergence of the root-fillet peak stress (load near the tip, beta = 0), h = m/2 ... m/80.
Output: results/convergence.json
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # paths below are relative to the repo root

import json
import time
import numpy as np
import gear_fea as f
import gear_geom as g

OUT = "results/convergence.json"
s0, beta = f.S0_MAX, 0.0

rows = []
H = {"m/2": g.M / 2, "m/5": g.M / 5, "m/10": g.M / 10, "m/20": g.M / 20, "m/40": g.M / 40, "m/80": g.M / 80}
for name, h in H.items():
    t0 = time.perf_counter()
    mesh = f.make_mesh(h, h_far=max(h, f.H_FAR))
    m = f.Model(mesh)
    u, Fv = m.solve(s0, beta)
    s1 = m.sigma1(u)
    i = m.fil_dofs_R[np.argmax(s1[m.fil_dofs_R])]
    xp = m.sb.doflocs[:, i]
    vm = m.von_mises(u)
    ib = m.basis.split_indices()
    rows.append({"level": name, "h_fillet_mm": h, "n_elem": int(mesh.nelements), "ndof": int(m.ndof),
                 "peak_sigma1_MPa": float(s1[i]), "peak_xy": xp.tolist(),
                 "peak_compressive_L_MPa": float(m.stresses(u)[1][m.fil_dofs_L].min()),
                 "max_vm_fillet_R": float(vm[m.fil_dofs_R].max()),
                 "tip_disp_um": [1000 * v for v in m.tip_point_disp(u)],
                 "F_applied": float(np.hypot(Fv[ib[0]].sum(), Fv[ib[1]].sum())),
                 "time_s": time.perf_counter() - t0})
    print(rows[-1])

ref = rows[-1]["peak_sigma1_MPa"]
for r in rows:
    r["err_vs_m80_pct"] = 100 * (r["peak_sigma1_MPa"] / ref - 1)

json.dump({"s0": s0, "beta": beta, "F_N_per_mm": f.F_TOT, "convergence": rows,
           "geometry": {"m": g.M, "z": g.Z, "alpha_deg": 20, "r_p": g.R_P, "r_b": g.R_B, "r_a": g.R_A,
                        "r_f": g.R_F, "r_i": g.R_I, "r_form": g.form_radius(), "rack_tip_radius": g.RHO,
                        "fillet_min_curvature_radius": g.fillet_min_curvature_radius(),
                        **g.check_junction()}}, open(OUT, "w"), indent=1)
