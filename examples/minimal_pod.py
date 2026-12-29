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
