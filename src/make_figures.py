"""Step 5: rebuild every figure in figures/ (except video/ and cover.png) from the files in this repository (results/ + the FEA code in src/).
Run: python src/make_figures.py   (about 1 min on a laptop CPU; three small FEA solves are repeated for the field plots)
"""
import json
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # paths below are relative to the repo root
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation
import gear_fea as f
import gear_geom as g

DIRS = {k: f"figures/{k}" for k in ("1_problem", "2_method", "3_results")}
for v in DIRS.values():
    os.makedirs(v, exist_ok=True)
NAVY, BLUE = "#0B3D91", "#1E6FFF"
GREY, LIGHT = "#6B7280", "#E8EEF8"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": "#1F2937",
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False})
BRAND = LinearSegmentedColormap.from_list("brand", ["#F5F8FD", "#BFD5FF", BLUE, NAVY, "#06204D"])
DPI = 200


def p2_tri(model):
    """Triangulation of P2 dofs (each element split into 4)."""
    ed = model.sb.element_dofs
    v0, v1, v2, e0, e1, e2 = ed
    T = np.hstack([np.stack([v0, e0, e2]), np.stack([e0, v1, e1]), np.stack([e2, e1, v2]), np.stack([e0, e1, e2])]).T
    X = model.sb.doflocs
    return Triangulation(X[0], X[1], T)


def title(ax, txt, sub=None):
    ax.set_title(txt, loc="left", fontweight="bold", color=NAVY, fontsize=14, pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.01, sub, transform=ax.transAxes, color=GREY, fontsize=10, va="bottom")


def head(fig, txt, sub):
    """Left-aligned title + subtitle for the wide multi-panel figures."""
    fig.text(0.02, 0.965, txt, ha="left", va="top", fontweight="bold", color=NAVY, fontsize=19)
    fig.text(0.02, 0.885, sub, ha="left", va="top", color=GREY, fontsize=12.5)


def field_axes(ax, name, val, half=9.0, y0=31.2, y1=45.0):
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-half, half); ax.set_ylim(y0, y1)
    ax.text(0.5, -0.03, name, transform=ax.transAxes, ha="center", va="top", color=NAVY, fontsize=14, fontweight="bold")
    ax.text(0.5, -0.115, val, transform=ax.transAxes, ha="center", va="top", color=GREY, fontsize=12.5)


# ---------------- 1. hero stress render (m/40 mesh, tip load, beta = 0) -----------------------------
m40 = f.Model(f.make_mesh(g.M / 40, h_far=f.H_FAR))
u, _ = m40.solve(f.S0_MAX, 0.0)
vm = m40.von_mises(u)
s1 = m40.sigma1(u)
tri = p2_tri(m40)
for cmap, tag in (("turbo", "turbo"),):
    fig, ax = plt.subplots(figsize=(7, 7.6))
    lev = np.linspace(0, 95, 60)
    cs = ax.tricontourf(tri, np.clip(vm, 0, 95), levels=lev, cmap=cmap)
    ax.plot(*g.full_gear_outline().T, color="none")
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-14, 14); ax.set_ylim(27, 45.5)
    i = m40.fil_dofs_R[np.argmax(s1[m40.fil_dofs_R])]
    xp = m40.sb.doflocs[:, i]
    ax.annotate(f"root fillet\nmax principal\n{s1[i]:.1f} MPa", xy=xp, xycoords="data", xytext=(1.03, 0.42), textcoords="axes fraction",
                color=NAVY, fontsize=10, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
    cb = fig.colorbar(cs, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, ticks=[0, 20, 40, 60, 80])
    cb.set_label("von Mises stress [MPa]   (F = 100 N/mm, load near the tip)", color=GREY, fontsize=9)
    cb.outline.set_visible(False)
    title(ax, "Spur gear tooth: stress", "m = 4 mm, z = 20, 20° pressure angle, involute flank + trochoid root fillet")
    fig.savefig(f"{DIRS['1_problem']}/tooth_stress.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ---------------- 2. full gear schematic -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 7.5))
o = g.full_gear_outline()
ax.fill(*o.T, color=LIGHT, zorder=1)
ax.plot(*np.vstack([o, o[:1]]).T, color=NAVY, lw=1.2, zorder=3)
th = np.linspace(0, 2 * np.pi, 400)
for R, lab, ls in ((g.R_P, "pitch circle", "--"), (g.R_B, "base circle", ":")):
    ax.plot(R * np.cos(th), R * np.sin(th), ls, color=GREY, lw=0.8, zorder=2)
ax.add_patch(plt.Circle((0, 0), 10, color="white", zorder=2)); ax.add_patch(plt.Circle((0, 0), 10, fill=False, color=NAVY, lw=1.2, zorder=3))
# modelled sector: outline points within +-a (ccw angle from +y), then down the edge, inner arc, back up
a = g.N_TEETH_MODEL * np.pi / g.Z
ang = np.arctan2(-o[:, 0], o[:, 1])
i0 = int(np.argmin(np.abs(ang - np.pi)))
oo, aa = np.roll(o, -i0, axis=0), np.roll(ang, -i0)
sel = oo[np.abs(aa) <= a]
tt = np.linspace(a, -a, 60)
inner = np.stack([-g.R_I * np.sin(tt), g.R_I * np.cos(tt)], 1)
edge_hi = np.array([[-g.R_F * np.sin(a), g.R_F * np.cos(a)]])
edge_lo = np.array([[g.R_F * np.sin(a), g.R_F * np.cos(a)]])
poly = np.vstack([edge_lo, sel, edge_hi, inner, edge_lo])
ax.fill(*poly.T, color=BLUE, alpha=0.12, zorder=3)
ax.plot(*poly.T, color=BLUE, lw=2.4, zorder=4)
ax.text(0, g.R_A + 2.5, "FEA model: 3-tooth sector", ha="center", color=BLUE, fontsize=11, fontweight="bold")
ax.text(0, -g.R_A - 4, "dashed: pitch circle d = 80 mm   ·   dotted: base circle d_b = 75.2 mm", color=GREY, fontsize=9, ha="center")
ax.set_aspect("equal"); ax.axis("off")
title(ax, "Spur gear, z = 20, m = 4 mm", "Involute flanks, rack-generated trochoid root fillets (ρ = 0.38 m)")
fig.savefig(f"{DIRS['1_problem']}/gear_and_model.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 3. three meshes ------------------------------------------------------------------
meta = json.load(open("results/snapshots_meta.json"))
NVAL = {l: meta["levels"][l]["ndof"] // 2 for l in ("coarse", "medium", "fine")}      # one stress value per P2 node
fig, axs = plt.subplots(1, 3, figsize=(13, 5.0))
fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.13, wspace=0.05)
for ax, lvl in zip(axs, NVAL):
    mesh = f.make_mesh(f.LEVELS[lvl])
    ax.tripcolor(mesh.p[0], mesh.p[1], mesh.t.T, np.zeros(mesh.t.shape[1]), cmap=LinearSegmentedColormap.from_list("l", [LIGHT, LIGHT]))
    ax.triplot(mesh.p[0], mesh.p[1], mesh.t.T, color=NAVY, lw=0.6)
    field_axes(ax, f"{lvl}:  h = m/{int(round(g.M / f.LEVELS[lvl]))} at the fillet", f"{NVAL[lvl]:,} nodes")
head(fig, "Same gear tooth. Same load. Three mesh sizes.", "Six-node triangles, refined at the root fillet and the loaded flank")
fig.savefig(f"{DIRS['1_problem']}/three_meshes.png", dpi=DPI, facecolor="white")
plt.close(fig)

# ---------------- 4. 'cannot stack' snapshot matrix --------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.0))
cols, top = {"coarse": "#8FB3FF", "medium": BLUE, "fine": NAVY}, NVAL["fine"]
for j in range(9):                                                                    # columns hang from the top, like a matrix
    l = list(NVAL)[j % 3]
    ax.bar(j, NVAL[l], width=0.86, color=cols[l])
    if NVAL[l] < top:
        ax.bar(j, top - NVAL[l], bottom=NVAL[l], width=0.86, facecolor="#FDF2F4", edgecolor="#C8102E", lw=1.2, ls="--")
        ax.text(j, (top + NVAL[l]) / 2, "?", ha="center", va="center", color="#C8102E", fontsize=20, fontweight="bold")
    if j < 3:
        ax.text(j, NVAL[l] - 110, f"{NVAL[l]:,}", ha="center", va="bottom", color=NAVY if l == "coarse" else "white", fontsize=11, fontweight="bold")
ax.set_ylim(top * 1.01, 0); ax.set_xlim(-0.6, 8.6)
ax.spines["bottom"].set_visible(False); ax.spines["top"].set_visible(False)
ax.set_xticks(range(9)); ax.set_xticklabels([list(NVAL)[j % 3] for j in range(9)], fontsize=10); ax.tick_params(axis="x", length=0)
ax.set_ylabel("stress values in the column (one per node)")
title(ax, "A POD snapshot matrix needs equal columns", "Each column is one FEA result. Different meshes give different lengths, so there is no matrix.")
fig.savefig(f"{DIRS['2_method']}/cannot_stack.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 5. singular value decay -----------------------------------------------------------
c = np.load("results/pod_curves.npz")
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for key, lab, col, ls in (("A_same_fine", "same mesh (fine)", NAVY, "-"), ("B_mixed_c_m_f", "mixed coarse/medium/fine, interpolated", BLUE, "--"),
                          ("D_mixed_vc_m_f", "mixed incl. very coarse (m/2), interpolated", "#93B4F5", "-."),
                          ("C_all_coarse", "all coarse, interpolated", GREY, ":")):
    sv = c[f"{key}_svS"]
    ax.semilogy(np.arange(1, len(sv) + 1), sv / sv[0], ls, color=col, lw=2, label=lab)
ax.set_xlabel("mode number"); ax.set_ylabel("singular value / first")
ax.legend(frameon=False, fontsize=9)
title(ax, "Singular-value decay of the stress snapshots", "30 load cases, max-principal stress field")
fig.savefig(f"{DIRS['3_results']}/singular_values.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 6. peak error per scenario (+ robustness range) -----------------------------------
res = json.load(open("results/pod_results.json"))
rob = json.load(open("results/robustness.json"))
names = [("A_same_fine", "same mesh\n(fine)"), ("B_mixed_c_m_f", "mixed\nc / m / f"), ("C_all_coarse", "all\ncoarse"),
         ("D_mixed_vc_m_f", "mixed incl.\nvery coarse"), ("E_all_very_coarse", "all very\ncoarse")]
vals = [res["scenarios"][k]["headline"]["0.9999"]["POD_RBF"]["peak_err_pct"]["mean_abs"] for k, _ in names]
fig, ax = plt.subplots(figsize=(8, 4.8))
bars = ax.bar(range(len(vals)), vals, color=[NAVY, BLUE, GREY, "#93B4F5", "#C9D6EE"])
for i, (k, _) in enumerate(names):
    if k in rob:
        s = rob[k]["summary"]
        ax.plot([i, i], [s["peak_mean_abs_err_pct_min"], s["peak_mean_abs_err_pct_max"]], color="#111827", lw=1.5)
    ax.text(i + (0.08 if k in rob else 0), vals[i] + 0.4, f"{vals[i]:.2f} %", ha="left" if k in rob else "center", color=NAVY, fontsize=10, fontweight="bold")
ax.set_xticks(range(len(vals))); ax.set_xticklabels([n for _, n in names])
ax.set_ylabel("mean |error| of root-fillet peak stress [%]")
title(ax, "POD-RBF on unseen load cases: fillet peak stress error", "vs fine-mesh FEA, 10 test cases; black line = range over 20 random mesh assignments")
fig.savefig(f"{DIRS['3_results']}/peak_error_by_scenario.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 7. first POD modes of the stress field (same mesh) --------------------------------
d = np.load("results/snapshots.npz")
ref = f.Model(f.make_mesh(f.LEVELS["fine"]))
XS = d["S1ref_fine"][:, :30]
P, s, _ = np.linalg.svd(XS, full_matrices=False)
trf = p2_tri(ref)
MODE = LinearSegmentedColormap.from_list("d", ["#374151", "#9CA3AF", "#F5F8FD", BLUE, NAVY])
fig, axs = plt.subplots(1, 4, figsize=(13, 4.3))
fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.13, wspace=0.05)
for k, ax in enumerate(axs):
    v = P[:, k] * np.sign(P[ref.fil_dofs_R, k].sum() or 1)
    lim = np.percentile(np.abs(v), 99)                                                # a few nodes under the load patch would wash out the rest
    ax.tricontourf(trf, np.clip(v / lim, -0.999, 0.999), levels=np.linspace(-1, 1, 41), cmap=MODE)
    field_axes(ax, f"mode {k + 1}", f"singular value {s[k] / s[0]:.2f} of the first" if k else "largest singular value")
cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-1, 1), MODE), cax=fig.add_axes([0.76, 0.91, 0.20, 0.03]), orientation="horizontal", ticks=[-1, 0, 1])
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=10)
head(fig, "First four POD modes of the stress snapshots", "One mesh. Each mode has its own scale, clipped at the 99th percentile")
fig.savefig(f"{DIRS['2_method']}/pod_modes.png", dpi=DPI, facecolor="white")
plt.close(fig)

# ---------------- 8. mesh convergence ---------------------------------------------------------------
cl = json.load(open("results/convergence.json"))
rows = cl["convergence"]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.semilogx([r["ndof"] for r in rows], [r["peak_sigma1_MPa"] for r in rows], "o-", color=NAVY, lw=2)
for r in rows:
    ax.annotate(f"{r['level']}\n{r['peak_sigma1_MPa']:.2f}", (r["ndof"], r["peak_sigma1_MPa"]), textcoords="offset points",
                xytext=(4, -24), fontsize=8.5, color=GREY)
ax.set_xlabel("DOFs"); ax.set_ylabel("root-fillet max principal stress [MPa]")
ax.set_ylim(60, 92)
title(ax, "Mesh convergence at the root fillet", f"P2 elements, element size h at the fillet = m/2 ... m/80; m/80 = {rows[-1]['peak_sigma1_MPa']:.2f} MPa")
fig.savefig(f"{DIRS['1_problem']}/mesh_convergence.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 8b. error vs number of modes kept ----------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.6))
Rm = c["R"]
for key, lab, col, ls in (("A_same_fine", "same mesh (fine)", NAVY, "-"), ("B_mixed_c_m_f", "mixed coarse/medium/fine", BLUE, "--"),
                          ("D_mixed_vc_m_f", "mixed incl. very coarse", "#93B4F5", "-.")):
    ax.semilogy(Rm, c[f"{key}_rbf_peakS"], ls, color=col, lw=2, label=lab)
ax.set_xlabel("number of POD modes kept"); ax.set_ylabel("mean |peak stress error| [%]")
ax.legend(frameon=False, fontsize=9)
title(ax, "More modes do not remove the mesh error", "POD-RBF, 10 unseen load cases, truth = fine-mesh FEA")
fig.savefig(f"{DIRS['3_results']}/error_vs_modes.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 9. coarse vs fine stress at the fillet (interpolation story) ----------------------
fig, axs = plt.subplots(1, 2, figsize=(13, 6.4))
fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.12, wspace=0.05)
k = 30                                                                                # first unseen test case
for ax, lvl in zip(axs, ["very_coarse", "fine"]):
    mm = f.Model(f.make_mesh({"very_coarse": g.M / 2, **f.LEVELS}[lvl]))
    cs = ax.tricontourf(p2_tri(mm), np.clip(d[f"S1own_{lvl}"][:, k], 0, 60), levels=np.linspace(0, 60, 13), cmap="turbo")
    ax.triplot(mm.mesh.p[0], mm.mesh.p[1], mm.mesh.t.T, color="white", lw=0.5, alpha=0.45)
    field_axes(ax, f"{lvl.replace('_', ' ')} mesh", f"fillet peak {d[f'peak_{lvl}'][k]:.1f} MPa")
cb = fig.colorbar(cs, cax=fig.add_axes([0.70, 0.925, 0.26, 0.025]), orientation="horizontal", ticks=[0, 20, 40, 60])
cb.outline.set_visible(False); cb.set_label("max principal stress [MPa], negative values shown as 0", color=GREY, fontsize=10.5)
head(fig, "Same load case, two meshes", "The very coarse mesh misses part of the peak at the root fillet")
fig.savefig(f"{DIRS['3_results']}/coarse_vs_fine_stress.png", dpi=DPI, facecolor="white")
plt.close(fig)
print("done:", {k: sorted(os.listdir(v)) for k, v in DIRS.items()})
