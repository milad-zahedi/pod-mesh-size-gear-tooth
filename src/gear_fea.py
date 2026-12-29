"""FEA of a spur gear tooth sector (3 teeth), plane stress, P2, gmsh + scikit-fem.

Middle tooth loaded on its right flank by an elliptic (Hertz-like) pressure patch of total F [N/mm].
Inner rim arc clamped. Units mm, N, MPa. Mesh and solver set-up follow the same gmsh + scikit-fem workflow as my earlier plate study.
"""
import os
import time
import tempfile
import numpy as np
import gmsh
import skfem
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from skfem import (Basis, FacetBasis, ElementTriP2, ElementVector, BilinearForm, LinearForm, asm, condense, solve)
from skfem.helpers import ddot, sym_grad, trace, eye
import gear_geom as g

E = 210000.0
NU = 0.3
F_TOT = 100.0           # N per mm face width
A_HALF = 0.25 * g.M     # half width of the pressure patch along the flank [mm]
H_FAR = 2.0             # element size away from the tooth [mm]
BETA_MAX = np.deg2rad(10.0)
S_FORM = float(g.involute_arclength(g.form_radius()))
S_TIP = float(g.involute_arclength(g.R_A))
S0_MIN = S_FORM + A_HALF + 0.3
S0_MAX = S_TIP - A_HALF - 0.3
LEVELS = {"coarse": g.M / 5, "medium": g.M / 10, "fine": g.M / 20}


def ccw_xy(R, a):
    return np.array([-R * np.sin(a), R * np.cos(a)])


def sector_outline():
    """Closed outline (list of segments) of the 3-tooth sector. Returns dict of named polylines."""
    fil, inv_pts = g.tooth_outline_right()
    a_root = np.arctan2(fil[0][0], fil[0][1])          # clockwise angle from +y of fillet root end
    half = np.pi / g.Z
    segs = []   # (name, kind, data)
    nt = g.N_TEETH_MODEL
    ks = list(range(nt // 2, -(nt // 2) - 1, -1))     # teeth from left (ccw +) to right
    # walk clockwise over the top: start at left sector edge (ccw angle +nt*half), go to the right
    for i, k in enumerate(ks):
        a = k * g.PITCH_ANG                               # ccw rotation of tooth k
        left_side = g.rot(g.mirror(np.vstack([fil, inv_pts])), a)   # root -> tip, left flank of tooth k
        right_side = g.rot(np.vstack([fil, inv_pts]), a)[::-1]       # tip -> root, right flank
        tag = "mid" if k == 0 else f"t{k}"
        # root arc before the left flank
        a_start = a + half                                # ccw angle of space centre on the left of tooth
        a_end = a + a_root                                # ccw angle of left fillet root end
        segs.append((f"root_L_{tag}", "arc", (g.R_F, ccw_xy(g.R_F, a_start), left_side[0])))
        nf = len(fil)
        segs.append((f"fil_L_{tag}", "spline", left_side[:nf]))
        segs.append((f"inv_L_{tag}", "spline", left_side[nf - 1:]))
        segs.append((f"tip_{tag}", "arc", (g.R_A, left_side[-1], right_side[0])))
        segs.append((f"inv_R_{tag}", "spline", right_side[: len(inv_pts)]))
        segs.append((f"fil_R_{tag}", "spline", right_side[len(inv_pts) - 1:]))
        segs.append((f"root_R_{tag}", "arc", (g.R_F, right_side[-1], ccw_xy(g.R_F, a - half))))
    return segs


def make_mesh(h_fine, h_far=H_FAR, path_out=None):
    """gmsh mesh of the sector. h_fine = size at the middle tooth fillets and flanks."""
    segs = sector_outline()
    nt = g.N_TEETH_MODEL
    half = np.pi / g.Z
    a_left = nt * half
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("gear")
    geo = gmsh.model.geo
    pt_cache = {}

    def P(xy):
        key = (round(float(xy[0]), 9), round(float(xy[1]), 9))
        if key not in pt_cache:
            pt_cache[key] = geo.addPoint(key[0], key[1], 0)
        return pt_cache[key]

    def xy_ccw(R, a):
        return np.array([-R * np.sin(a), R * np.cos(a)])

    centre = geo.addPoint(0, 0, 0)
    curves, names = [], []
    for name, kind, data in segs:
        if kind == "arc":
            R, xy1, xy2 = data
            if np.linalg.norm(np.asarray(xy1) - np.asarray(xy2)) < 1e-9:
                continue
            p1, p2 = P(xy1), P(xy2)
            curves.append(geo.addCircleArc(p1, centre, p2))
        else:
            pts = data
            tags = [P(pts[0])] + [geo.addPoint(*p, 0) for p in pts[1:-1]] + [P(pts[-1])]
            curves.append(geo.addSpline(tags))
        names.append(name)
    # close: right sector edge down, inner arc, left edge up
    p_r_top, p_r_bot = P(xy_ccw(g.R_F, -a_left)), P(xy_ccw(g.R_I, -a_left))
    p_l_top, p_l_bot = P(xy_ccw(g.R_F, a_left)), P(xy_ccw(g.R_I, a_left))
    curves += [geo.addLine(p_r_top, p_r_bot), geo.addCircleArc(p_r_bot, centre, p_l_bot), geo.addLine(p_l_bot, p_l_top)]
    names += ["edge_R", "inner", "edge_L"]
    loop = geo.addCurveLoop(curves)
    geo.addPlaneSurface([loop])
    geo.synchronize()
    fine = [c for c, n in zip(curves, names) if n.endswith("_mid") and (n.startswith("fil") or n.startswith("inv") or n.startswith("root"))]
    f = gmsh.model.mesh.field
    dist = f.add("Distance")
    f.setNumbers(dist, "CurvesList", fine)
    f.setNumber(dist, "Sampling", 600)
    thr = f.add("Threshold")
    f.setNumber(thr, "InField", dist)
    f.setNumber(thr, "SizeMin", h_fine)
    f.setNumber(thr, "SizeMax", h_far)
    f.setNumber(thr, "DistMin", 0.6)
    f.setNumber(thr, "DistMax", 6.0)
    f.setAsBackgroundMesh(thr)
    for k in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(k, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    fd, path = tempfile.mkstemp(suffix=".msh")
    os.close(fd)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.write(path)
    gmsh.finalize()
    mesh = skfem.Mesh.load(path)
    os.remove(path)
    # drop the unused centre point if present
    used = np.unique(mesh.t)
    if len(used) < mesh.p.shape[1]:
        remap = -np.ones(mesh.p.shape[1], int)
        remap[used] = np.arange(len(used))
        mesh = skfem.MeshTri(mesh.p[:, used], remap[mesh.t])
    return mesh


def load_mesh(level, path="results/meshes.npz"):
    """The exact mesh that step 2 used for the snapshots. Later steps read it instead of meshing again:
    another gmsh version or computer could number the nodes differently, and the rows of the snapshots would no longer match."""
    z = np.load(path)
    mesh = skfem.MeshTri(z[f"p_{level}"], z[f"t_{level}"])
    if not (np.array_equal(mesh.p, z[f"p_{level}"]) and np.array_equal(mesh.t, z[f"t_{level}"])):
        raise RuntimeError(f"mesh '{level}' was changed while loading")
    return mesh


class Model:
    """Assembled model on one mesh: stiffness, BCs, stress recovery operators."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.el = ElementTriP2()
        self.basis = Basis(mesh, ElementVector(self.el), intorder=4)
        self.sb = self.basis.with_element(self.el)          # scalar P2 basis
        mu = E / (2 * (1 + NU))
        lam = E * NU / (1 - NU ** 2)                         # plane stress
        self.mu, self.lam = mu, lam

        @BilinearForm
        def stiff(u, v, w):
            eu = sym_grad(u)
            return ddot(2 * mu * eu + lam * eye(trace(eu), 2), sym_grad(v))

        self.K = asm(stiff, self.basis)
        R = np.linalg.norm(mesh.p, axis=0)
        self.D = self.basis.get_dofs(lambda x: np.linalg.norm(x, axis=0) < g.R_I + 1e-6).all()
        self.ndof = self.basis.N
        # facets of the middle tooth right flank (load) — straight-sided facet midpoints
        bf = mesh.boundary_facets()
        mid = mesh.p[:, mesh.facets[:, bf]].mean(axis=1)
        Rm = np.linalg.norm(mid, axis=0)
        ang = np.arctan2(mid[0], mid[1])
        self.load_facets = bf[(mid[0] > 0) & (ang < np.pi / g.Z) & (Rm > g.form_radius() + 0.05)]
        self.fb = FacetBasis(mesh, ElementVector(self.el), facets=self.load_facets, intorder=8)
        # boundary dofs (scalar) in the fillets of the middle tooth
        X = self.sb.doflocs
        Rx = np.linalg.norm(X, axis=0)
        ax = np.arctan2(X[0], X[1])
        bd = np.unique(self.sb.get_dofs(facets=bf).flatten())
        in_fil = (Rx[bd] < g.form_radius() + 1e-6) & (Rx[bd] > (g.R_I + g.R_F) / 2) & (np.abs(ax[bd]) < np.pi / g.Z)   # not the clamped inner arc
        self.fil_dofs_R = bd[in_fil & (X[0, bd] > 0)]        # loaded side = tension side
        self.fil_dofs_L = bd[in_fil & (X[0, bd] < 0)]
        self._stress_ops()

    def _stress_ops(self):
        """Linear operators: displacement vector -> nodal (L2-projected) sxx, syy, sxy."""
        b, sb = self.basis, self.sb
        from skfem import BilinearForm as BF
        mu, lam = self.mu, self.lam

        @BF
        def mass(u, v, w):
            return u * v

        Ms = asm(mass, sb)

        def comp(i):
            @BF
            def op(u, v, w):
                g_ = u.grad
                exx, eyy, exy = g_[0, 0], g_[1, 1], 0.5 * (g_[0, 1] + g_[1, 0])
                if i == 0:
                    s = 2 * mu * exx + lam * (exx + eyy)
                elif i == 1:
                    s = 2 * mu * eyy + lam * (exx + eyy)
                else:
                    s = 2 * mu * exy
                return s * v
            return asm(op, b, sb)

        from scipy.sparse.linalg import splu
        self.Ms_lu = splu(Ms.tocsc())
        self.Bs = [comp(i) for i in range(3)]

    def stresses(self, u):
        """u: (ndof,) or (ndof, k). Returns sxx, syy, sxy nodal (scalar P2 dofs)."""
        return [self.Ms_lu.solve(B @ u) for B in self.Bs]

    def load_vector(self, s0, beta, F=F_TOT, a=A_HALF, normalise=True):
        q0 = 2 * F / (np.pi * a)

        @LinearForm
        def trac(v, w):
            x = w.x
            Rq = np.sqrt(x[0] ** 2 + x[1] ** 2)
            s = g.involute_arclength(Rq)
            q = q0 * np.sqrt(np.clip(1 - ((s - s0) / a) ** 2, 0, None))
            n = w.n
            tvec = np.array([-n[1], n[0]])                    # tangent (direction irrelevant for sign of beta convention)
            dirx = -(np.cos(beta) * n[0] + np.sin(beta) * tvec[0])
            diry = -(np.cos(beta) * n[1] + np.sin(beta) * tvec[1])
            # ds/dl along flank ~ 1 (facets follow the involute), so q is per unit boundary length
            return q * (dirx * v.value[0] + diry * v.value[1])

        Fv = asm(trac, self.fb)
        if normalise:
            # scale so the resultant equals exactly F (as an FEA user would specify a total force);
            # without this the polygonal flank gives a mesh-dependent resultant (up to ~1 %).
            ib = self.basis.split_indices()
            Fv *= F / np.hypot(Fv[ib[0]].sum(), Fv[ib[1]].sum())
        return Fv

    def solve(self, s0, beta):
        Fv = self.load_vector(s0, beta)
        u = solve(*condense(self.K, Fv, D=self.D))
        return u, Fv

    def sigma1(self, u):
        sxx, syy, sxy = self.stresses(u)
        return 0.5 * (sxx + syy) + np.sqrt((0.5 * (sxx - syy)) ** 2 + sxy ** 2)

    def von_mises(self, u):
        sxx, syy, sxy = self.stresses(u)
        return np.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3 * sxy ** 2)

    def split(self, u):
        """Vector P2 field -> (ux, uy) on scalar P2 dofs."""
        ib = self.basis.split_indices()
        return u[ib[0]], u[ib[1]]

    def tip_point_disp(self, u):
        P, _ = self.probe_matrix(np.array([[0.0], [g.R_A - 1e-3]]))
        ux, uy = self.split(u)
        return float((P @ ux)[0]), float((P @ uy)[0])

    def probe_matrix(self, pts):
        """Robust probe matrix (scalar P2): points outside the (polygonal) mesh use the nearest element (extrapolation)."""
        return probe_matrix(self.sb, pts)


def probe_matrix(sb, pts, k=12):
    mesh = sb.mesh
    p, t = mesh.p, mesh.t
    cen = p[:, t].mean(axis=1)
    tree = cKDTree(cen.T)
    _, cand = tree.query(pts.T, k=k)
    best = np.zeros(pts.shape[1], int)
    bestval = -np.inf * np.ones(pts.shape[1])
    for j in range(k):
        e = cand[:, j]
        A = p[:, t[0, e]]
        B = p[:, t[1, e]]
        C = p[:, t[2, e]]
        v0, v1, v2 = B - A, C - A, pts - A
        d00 = (v0 * v0).sum(0); d01 = (v0 * v1).sum(0); d11 = (v1 * v1).sum(0)
        d20 = (v2 * v0).sum(0); d21 = (v2 * v1).sum(0)
        den = d00 * d11 - d01 * d01
        l1 = (d11 * d20 - d01 * d21) / den
        l2 = (d00 * d21 - d01 * d20) / den
        l0 = 1 - l1 - l2
        mn = np.minimum(np.minimum(l0, l1), l2)
        better = mn > bestval
        best[better] = e[better]
        bestval[better] = mn[better]
    cells = best
    loc = sb.mapping.invF(pts[:, :, None], tind=cells)
    phis = np.array([sb.elem.gbasis(sb.mapping, loc, i, tind=cells)[0] for i in range(sb.Nbfun)]).flatten()
    P = coo_matrix((phis, (np.tile(np.arange(pts.shape[1]), sb.Nbfun), sb.element_dofs[:, cells].flatten())),
                   shape=(pts.shape[1], sb.N)).tocsr()
    return P, bestval


def interp_vector(src, u_src, dst, P=None):
    """Interpolate a displacement field from model src to model dst (P2 dofs). Returns u on dst ordering."""
    if P is None:
        P, _ = probe_matrix(src.sb, dst.sb.doflocs)
    ux, uy = src.split(u_src)
    out = np.zeros(dst.ndof)
    ib = dst.basis.split_indices()
    out[ib[0]] = P @ ux
    out[ib[1]] = P @ uy
    return out
