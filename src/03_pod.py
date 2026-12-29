"""Step 3: POD reduced-order models. Same-mesh baseline vs mixed meshes interpolated to the fine reference mesh.
Fields: displacement (U) and nodal max-principal stress sigma1 (S1). ROMs: POD-RBF (non-intrusive) and POD-Galerkin (U only).
Truth = fine-mesh FEA of the 10 test cases. Output: results/pod_results.json, results/pod_curves.npz
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # paths below are relative to the repo root

import json
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc
import gear_fea as f
import gear_geom as g

d = np.load("results/snapshots.npz")
meta = json.load(open("results/snapshots_meta.json"))
params = d["params"]
NT = meta["n_train"]
tr, te = np.arange(NT), np.arange(NT, len(params))
ref = f.Model(f.load_mesh("fine"))
assert ref.ndof == d["Uref_fine"].shape[0], "meshes.npz and snapshots.npz do not belong together: run 02_snapshots.py again"
assert np.allclose(ref.sigma1(d["Uref_fine"]), d["S1ref_fine"], atol=1e-6), "node order of the mesh and the snapshots differs"

# normalised parameters for RBF
lo = np.array([f.S0_MIN, -f.BETA_MAX]); hi = np.array([f.S0_MAX, f.BETA_MAX])
X01 = (params - lo) / (hi - lo)

cycle = lambda levels: [levels[k % len(levels)] for k in range(NT)]
SCEN = {
    "A_same_fine": ["fine"] * NT,
    "B_mixed_c_m_f": cycle(["coarse", "medium", "fine"]),
    "C_all_coarse": ["coarse"] * NT,
    "D_mixed_vc_m_f": cycle(["very_coarse", "medium", "fine"]),
    "E_all_very_coarse": ["very_coarse"] * NT,
}

# norms: mass-weighted L2 on the reference mesh
from skfem import BilinearForm, asm
@BilinearForm
def mass(u, v, w):
    return u * v
Ms = asm(mass, ref.sb)
ib = ref.basis.split_indices()


def nU(e):
    return np.sqrt(np.einsum("ik,ik->k", e[ib[0]], Ms @ e[ib[0]]) + np.einsum("ik,ik->k", e[ib[1]], Ms @ e[ib[1]]))


def nS(e):
    return np.sqrt(np.einsum("ik,ik->k", e, Ms @ e))


Ut, St = d["Uref_fine"][:, te], d["S1ref_fine"][:, te]


def fillet_err(S):
    """Relative error [%] of sigma1 over all nodes of the tension-side fillet, not only at the peak."""
    R = ref.fil_dofs_R
    return 100 * np.linalg.norm(S[R] - St[R], axis=0) / np.linalg.norm(St[R], axis=0)


peak_t = St[ref.fil_dofs_R].max(axis=0)
tip_t = np.array([ref.tip_point_disp(Ut[:, k]) for k in range(len(te))])
Ftest = np.stack([ref.load_vector(*params[k]) for k in te], 1)
Kc = ref.K.tocsr()
free = np.setdiff1d(np.arange(ref.ndof), ref.D)


def metrics(Up=None, Sp=None):
    out = {}
    if Up is not None:
        out["U_relL2_pct"] = 100 * nU(Up - Ut) / nU(Ut)
        tips = np.array([ref.tip_point_disp(Up[:, k]) for k in range(Up.shape[1])])
        out["tip_err_pct"] = 100 * (np.hypot(*tips.T) / np.hypot(*tip_t.T) - 1)
        Sfrom = ref.sigma1(Up)
        out["S1_fromU_relL2_pct"] = 100 * nS(Sfrom - St) / nS(St)
        out["peak_fromU_err_pct"] = 100 * (Sfrom[ref.fil_dofs_R].max(axis=0) / peak_t - 1)
        out["fillet_fromU_relL2_pct"] = fillet_err(Sfrom)
    if Sp is not None:
        out["S1_relL2_pct"] = 100 * nS(Sp - St) / nS(St)
        out["peak_err_pct"] = 100 * (Sp[ref.fil_dofs_R].max(axis=0) / peak_t - 1)
        out["fillet_relL2_pct"] = fillet_err(Sp)
    return out


def summ(m):
    return {k: {"mean_abs": float(np.mean(np.abs(v))), "max_abs": float(np.max(np.abs(v))), "mean": float(np.mean(v))}
            for k, v in m.items()}


def n_modes(sv, frac):
    e = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    return int(np.searchsorted(e, frac) + 1)


res = {"scenarios": {}, "interp_only": {}, "dof_counts": {k: v["ndof"] for k, v in meta["levels"].items()}}
curves = {}
# interpolation-only error (no POD): same test case, level -> reference
for lvl in ["very_coarse", "coarse", "medium"]:
    Ul, Sl = d[f"Uref_{lvl}"][:, te], d[f"S1ref_{lvl}"][:, te]
    m = metrics(Ul, Sl)
    m["peak_own_mesh_err_pct"] = 100 * (d[f"peak_{lvl}"][te] / d["peak_fine"][te] - 1)
    res["interp_only"][lvl] = summ(m)

R_LIST = list(range(1, NT + 1))
for sname, lv in SCEN.items():
    XU = np.stack([d[f"Uref_{l}"][:, k] for k, l in zip(tr, lv)], 1)
    XS = np.stack([d[f"S1ref_{l}"][:, k] for k, l in zip(tr, lv)], 1)
    PU, sU, _ = np.linalg.svd(XU, full_matrices=False)
    PS, sS, _ = np.linalg.svd(XS, full_matrices=False)
    curves[f"{sname}_svU"], curves[f"{sname}_svS"] = sU, sS
    r_U = {p: n_modes(sU, p) for p in (0.999, 0.9999, 0.99999)}
    r_S = {p: n_modes(sS, p) for p in (0.999, 0.9999, 0.99999)}
    sw = {"proj_U": [], "proj_S": [], "rbf_U": [], "rbf_S": [], "gal_U": [], "rbf_peakS": [], "gal_peak": [], "rbf_peakU": []}
    for r in R_LIST:
        Pu, Ps = PU[:, :r], PS[:, :r]
        sw["proj_U"].append(float(np.mean(100 * nU(Pu @ (Pu.T @ Ut) - Ut) / nU(Ut))))
        sw["proj_S"].append(float(np.mean(100 * nS(Ps @ (Ps.T @ St) - St) / nS(St))))
        aU = RBFInterpolator(X01[tr], (Pu.T @ XU).T, kernel="thin_plate_spline")(X01[te]).T
        aS = RBFInterpolator(X01[tr], (Ps.T @ XS).T, kernel="thin_plate_spline")(X01[te]).T
        Urb, Srb = Pu @ aU, Ps @ aS
        sw["rbf_U"].append(float(np.mean(100 * nU(Urb - Ut) / nU(Ut))))
        sw["rbf_S"].append(float(np.mean(100 * nS(Srb - St) / nS(St))))
        sw["rbf_peakS"].append(float(np.mean(np.abs(100 * (Srb[ref.fil_dofs_R].max(0) / peak_t - 1)))))
        sw["rbf_peakU"].append(float(np.mean(np.abs(100 * (ref.sigma1(Urb)[ref.fil_dofs_R].max(0) / peak_t - 1)))))
        Pg = Pu.copy(); Pg[ref.D] = 0.0
        Kr = Pg.T @ (Kc @ Pg); Fr = Pg.T @ Ftest
        Ug = Pg @ np.linalg.lstsq(Kr, Fr, rcond=None)[0]
        sw["gal_U"].append(float(np.mean(100 * nU(Ug - Ut) / nU(Ut))))
        sw["gal_peak"].append(float(np.mean(np.abs(100 * (ref.sigma1(Ug)[ref.fil_dofs_R].max(0) / peak_t - 1)))))
    for k, v in sw.items():
        curves[f"{sname}_{k}"] = np.array(v)
    # headline ROM at the 99.99 % energy mode count (and 99.9 %)
    head = {}
    for p in (0.999, 0.9999):
        rU, rS = r_U[p], r_S[p]
        Pu, Ps = PU[:, :rU], PS[:, :rS]
        aU = RBFInterpolator(X01[tr], (Pu.T @ XU).T, kernel="thin_plate_spline")(X01[te]).T
        aS = RBFInterpolator(X01[tr], (Ps.T @ XS).T, kernel="thin_plate_spline")(X01[te]).T
        Pg = Pu.copy(); Pg[ref.D] = 0.0
        Ug = Pg @ np.linalg.lstsq(Pg.T @ (Kc @ Pg), Pg.T @ Ftest, rcond=None)[0]
        head[str(p)] = {"r_U": rU, "r_S": rS,
                        "POD_RBF": summ(metrics(Pu @ aU, Ps @ aS)),
                        "POD_Galerkin": summ(metrics(Ug, None))}
    res["scenarios"][sname] = {"levels_used": {l: lv.count(l) for l in set(lv)}, "modes_U": r_U, "modes_S": r_S,
                               "sv_U_first10_rel": (sU[:10] / sU[0]).tolist(), "sv_S_first10_rel": (sS[:10] / sS[0]).tolist(),
                               "headline": head}
    print(sname, "modes U", r_U, "modes S", r_S)
    for p, hd in head.items():
        print("  ", p, "RBF S1 L2 %.3f peak %.3f | U L2 %.4f tip %.4f | Gal U %.4f peak %.3f" % (
            hd["POD_RBF"]["S1_relL2_pct"]["mean_abs"], hd["POD_RBF"]["peak_err_pct"]["mean_abs"],
            hd["POD_RBF"]["U_relL2_pct"]["mean_abs"], hd["POD_RBF"]["tip_err_pct"]["mean_abs"],
            hd["POD_Galerkin"]["U_relL2_pct"]["mean_abs"], hd["POD_Galerkin"]["peak_fromU_err_pct"]["mean_abs"]))
print(json.dumps(res["interp_only"], indent=0)[:3000])
np.savez("results/pod_curves.npz", R=np.array(R_LIST), **curves)
json.dump(res, open("results/pod_results.json", "w"), indent=1)
