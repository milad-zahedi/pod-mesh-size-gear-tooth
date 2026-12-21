"""Spur gear tooth geometry: true involute flank + exact trochoidal root fillet (rack-generated).

Units: mm. Tooth of interest centred on the +y axis. Angles measured from +y, clockwise positive (x > 0 side).
Standard basic rack: pressure angle 20 deg, addendum 1.0 m, dedendum 1.25 m, rack tip radius 0.38 m, no shift.
"""
import numpy as np

M = 4.0            # module [mm]
Z = 20             # number of teeth
ALPHA = np.deg2rad(20.0)
HA = 1.0 * M       # addendum
HF = 1.25 * M      # dedendum
RHO = 0.38 * M     # rack tip (fillet generating) radius
RIM = 3.0 * M      # rim thickness below root circle
N_TEETH_MODEL = 3  # teeth in the modelled sector

R_P = M * Z / 2.0                  # pitch radius
R_B = R_P * np.cos(ALPHA)          # base radius
R_A = R_P + HA                     # tip radius
R_F = R_P - HF                     # root radius
R_I = R_F - RIM                    # inner rim radius
S_P = np.pi * M / 2.0              # tooth thickness on pitch circle
PITCH_ANG = 2 * np.pi / Z


def inv(a):
    return np.tan(a) - a


def involute_half_angle(R):
    """Half tooth angle (from tooth centreline) of the involute flank at radius R >= R_B."""
    aR = np.arccos(np.clip(R_B / R, -1, 1))
    return S_P / (2 * R_P) + inv(ALPHA) - inv(aR)


def involute_arclength(R):
    """Arc length along the involute from the base circle to radius R: s = rb * theta^2 / 2."""
    th = np.sqrt(np.maximum((R / R_B) ** 2 - 1.0, 0.0))
    return R_B * th ** 2 / 2.0


def radius_from_arclength(s):
    th = np.sqrt(2.0 * s / R_B)
    return R_B * np.sqrt(1.0 + th ** 2)


def fillet_right(n=400):
    """Exact generated fillet of the right side (x > 0) of the tooth: envelope of the rack tip circle.

    Rack frame: u along pitch line (u = 0 at tooth centre), v outward (v < 0 into the gear).
    Cutter tooth left flank: u = S_P/2 - v tan(alpha). Tip round centre (u_c, v_c) tangent to flank and tip line.
    Returns points ordered from root (space side) to the involute junction, plus the root-arc start angle.
    """
    v_c = -HF + RHO
    u_c = S_P / 2 - v_c * np.tan(ALPHA) + RHO / np.cos(ALPHA)
    phi0 = u_c / R_P
    phi = np.linspace(phi0, phi0 + 0.8, 20000)
    s, c = np.sin(phi), np.cos(phi)
    e_t = np.stack([c, -s], 1)          # rack u direction in gear frame
    e_v = np.stack([s, c], 1)           # rack v (outward)
    P = R_P * e_v + (u_c - R_P * phi)[:, None] * e_t + v_c * e_v   # trochoid of the tip-round centre
    dP = np.gradient(P, phi, axis=0)
    T = dP / np.linalg.norm(dP, axis=1, keepdims=True)
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    # sign: at phi0 the generated point is the root bottom (smaller radius than the centre)
    sgn = -1.0 if np.linalg.norm(P[0] + RHO * N[0]) > np.linalg.norm(P[0]) else 1.0
    K = P + sgn * RHO * N
    d = (K - P) / RHO
    du = np.einsum("ij,ij->i", d, e_t)
    dv = np.einsum("ij,ij->i", d, e_v)
    ang = np.arctan2(dv, du)
    valid = (ang <= -np.pi / 2 + 1e-9) & (ang >= -np.pi + ALPHA - 1e-9)
    idx = np.where(valid)[0]
    # contiguous run starting at phi0
    stop = idx[np.argmax(np.diff(np.r_[idx, idx[-1] + 2]) > 1)] if len(idx) else 0
    Kf = K[: stop + 1]
    # convert to (R, half-angle) and resample evenly along arc length
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Kf, axis=0), axis=1))]
    t = np.linspace(0, L[-1], n)
    pts = np.stack([np.interp(t, L, Kf[:, 0]), np.interp(t, L, Kf[:, 1])], 1)
    return pts


def form_radius():
    f = fillet_right()
    return float(np.linalg.norm(f[-1]))


def tooth_outline_right(n_inv=120, n_fil=80):
    """Right half of the tooth: root arc start angle, fillet points, involute points (root -> tip)."""
    fil = fillet_right(n_fil)
    a0 = np.arctan2(fil[0][0], fil[0][1])
    fil[0] = [R_F * np.sin(a0), R_F * np.cos(a0)]          # snap root end exactly onto the root circle (error ~5e-8 mm)
    r_form = np.linalg.norm(fil[-1])
    R = np.linspace(r_form, R_A, n_inv)
    psi = involute_half_angle(R)
    inv_pts = np.stack([R * np.sin(psi), R * np.cos(psi)], 1)
    return fil, inv_pts


def rot(pts, a):
    """Rotate points by angle a about the origin (counter-clockwise positive)."""
    c, s = np.cos(a), np.sin(a)
    return pts @ np.array([[c, s], [-s, c]])


def mirror(pts):
    return pts * np.array([-1.0, 1.0])


def check_junction():
    fil, inv_pts = tooth_outline_right()
    gap = np.linalg.norm(fil[-1] - inv_pts[0])
    t1 = fil[-1] - fil[-2]
    t2 = inv_pts[1] - inv_pts[0]
    kink = np.degrees(np.arccos(np.dot(t1, t2) / np.linalg.norm(t1) / np.linalg.norm(t2)))
    # root end of fillet: radius and angle
    r0 = np.linalg.norm(fil[0])
    a0 = np.arctan2(fil[0][0], fil[0][1])
    return {"gap_mm": float(gap), "kink_deg": float(kink), "r_form": float(np.linalg.norm(fil[-1])),
            "fillet_root_radius": float(r0), "fillet_root_angle_deg": float(np.degrees(a0)),
            "space_centre_angle_deg": float(np.degrees(np.pi / Z))}


def fillet_min_curvature_radius():
    f = fillet_right(2000)
    d1 = np.gradient(f, axis=0)
    d2 = np.gradient(d1, axis=0)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
    return float(1.0 / k[5:-5].max())


def full_gear_outline(n_inv=60, n_fil=40):
    """Closed outline of the whole gear (for the schematic render), counter-clockwise."""
    fil, inv_pts = tooth_outline_right(n_inv, n_fil)
    a_root0 = np.arctan2(fil[0][0], fil[0][1])        # clockwise angle (from +y) of the fillet root end
    right = np.vstack([fil, inv_pts])                 # root -> tip, x > 0
    a_tip = np.arctan2(right[-1][0], right[-1][1])
    tip = np.array([[R_A * np.sin(a), R_A * np.cos(a)] for a in np.linspace(a_tip, -a_tip, 10)[1:-1]])
    seq = np.vstack([right, tip, mirror(right)[::-1]])  # right root -> tip -> left root (counter-clockwise)
    out = []
    for k in range(Z):
        a = k * PITCH_ANG
        out.append(rot(seq, a))
        t = np.linspace(a + a_root0, a + PITCH_ANG - a_root0, 8)[1:-1]
        out.append(np.stack([-R_F * np.sin(t), R_F * np.cos(t)], 1))
    return np.vstack(out)
