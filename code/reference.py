"""Reference instance (Harris et al. S0_0, Delta=50) with two opposing regional scenarios:
arcs with an end in the western half (x <= 5) are multiplied by 0.8 in scenario 0 and 1.2 in
scenario 1, all other arcs the reverse. Prints RP, WS_X, WS and the supported outcome pairs."""
import numpy as np
from harris import small
from wf import solve_shared, check
from family2 import region, supported

g = small("10", 0, 0)
R = region(g, "vertical")
cs = [g.base * np.where(R, 0.8, 1.2), g.base * np.where(R, 1.2, 0.8)]
x = solve_shared(g, cs, [0.5, 0.5], g.T, g.A, g.Delta, g.H)
RP = np.mean(check(g, cs, x, g.Delta, g.H)[0])
WS = np.mean([check(g, [c], solve_shared(g, [c], [1.0], g.T, g.A, g.Delta, g.H), g.Delta, g.H)[0][0] for c in cs])
pts, m0, m1 = supported(g, cs)
print(f"RP = {RP}, WS_X = {(m0 + m1) / 2}, WS = {WS}")
print("supported outcome pairs (B0, B1):", pts)
