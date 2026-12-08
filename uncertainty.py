"""
Uncertainty and safe-operating-window tools for the Titan aerocapture.

A fast scalar version of the first atmospheric pass (baseline physics: 2-D equatorial, constant Cd, no lift,
no rotation) so that thousands of runs are affordable. The density table comes from aerocapture_rot3d.Atmosphere
and the model is verified against aerocapture_rot3d.Simulation (see verify_fast_model).

Uncertain inputs:  k  = scale factor on rho*Cd (drag is proportional to the product, so density and Cd
                        uncertainty are the same parameter),
                   dU = error in the entry speed (m/s),
                   beta = entry angle (deg), including delivery error.
"""
import math
import os
from bisect import bisect_right
import numpy as np
import aerocapture_rot3d as m

_atm = m.Atmosphere(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'titan_height_density.txt'))
Z, LR = _atm.z0.tolist(), _atm.log_rh0.tolist()
M_LOW, M_HIGH = _atm.m_low, _atm.m_high

MU = m.G * 1.3452e23
R = 2574e3
H_ATM = 1000e3                    # drag-resolution layer used for the step size and the exit test (as in the main model)
MASS, AREA, CD = 2000.0, 14.0, 1.2
U0, X0, Y0 = 6500.0, 12000e3, 2000e3
H_TARGET = 9000e3


def _ln_rho(h):
    if h <= Z[0]:
        return LR[0] + M_LOW * (h - Z[0])
    if h >= Z[-1]:
        return LR[-1] + M_HIGH * (h - Z[-1])
    i = bisect_right(Z, h) - 1
    return LR[i] + (LR[i + 1] - LR[i]) * (h - Z[i]) / (Z[i + 1] - Z[i])


def _deriv(x, y, vx, vy, kd):
    r2 = x * x + y * y
    r = math.sqrt(r2)
    v = math.sqrt(vx * vx + vy * vy)
    c = kd * math.exp(_ln_rho(r - R)) * v
    g = MU / (r2 * r)
    return vx, vy, -g * x - c * vx, -g * y - c * vy


def first_pass(beta_deg, k=1.0, dU=0.0, dt_fine=0.5, dt_coarse=5.0):
    """Integrate (RK4) to the first exit from the atmosphere layer.
    Returns ('crash', None), ('escape', None) or ('capture', (apoapsis_alt_m, periapsis_alt_m, apoapsis_speed))."""
    b = math.radians(beta_deg)
    u = U0 + dU
    x, y, vx, vy = X0, Y0, -u * math.cos(b), u * math.sin(b)
    kd = 0.5 * CD * AREA / MASS * k
    entered = False
    while True:
        r = math.hypot(x, y)
        dt = dt_fine if r < R + H_ATM else dt_coarse
        a1, a2, a3, a4 = _deriv(x, y, vx, vy, kd)
        b1, b2, b3, b4 = _deriv(x + 0.5*dt*a1, y + 0.5*dt*a2, vx + 0.5*dt*a3, vy + 0.5*dt*a4, kd)
        c1, c2, c3, c4 = _deriv(x + 0.5*dt*b1, y + 0.5*dt*b2, vx + 0.5*dt*b3, vy + 0.5*dt*b4, kd)
        d1, d2, d3, d4 = _deriv(x + dt*c1, y + dt*c2, vx + dt*c3, vy + dt*c4, kd)
        x += dt * (a1 + 2*b1 + 2*c1 + d1) / 6
        y += dt * (a2 + 2*b2 + 2*c2 + d2) / 6
        vx += dt * (a3 + 2*b3 + 2*c3 + d3) / 6
        vy += dt * (a4 + 2*b4 + 2*c4 + d4) / 6
        r = math.hypot(x, y)
        if r <= R:
            return 'crash', None
        if r < R + H_ATM:
            entered = True
        elif entered:
            break
        elif r > 2e7 and x * vx + y * vy > 0:
            return 'escape', None                      # flew past without entering the atmosphere layer
    eps = 0.5 * (vx * vx + vy * vy) - MU / r
    if eps >= 0:
        return 'escape', None
    h = x * vy - y * vx
    a = -MU / (2 * eps)
    e = math.sqrt(max(0.0, 1 + 2 * eps * h * h / MU**2))
    ra, rp = a * (1 + e), a * (1 - e)
    return 'capture', (ra - R, rp - R, math.sqrt(MU * (2 / ra - 1 / a)))


def recovery_dv(ra_alt, va, h_target=H_TARGET):
    """Delta-v to go from the post-pass ellipse to a circular orbit at the target radius with two burns:
    at the apoapsis (raise/set the periapsis to the target radius) and at the target radius (circularise).
    For ra = target this is the plain circularisation burn."""
    ra, rt = R + ra_alt, R + h_target
    dv1 = abs(math.sqrt(2 * MU * rt / (ra * (ra + rt))) - va)
    dv2 = abs(math.sqrt(MU / rt) - math.sqrt(2 * MU * ra / (rt * (ra + rt))))
    return dv1 + dv2


# ---------------- corridor edges by bisection ----------------
def crash_edge(k=1.0, dU=0.0, lo=1.0, hi=9.0, tol=1e-9):
    """Smallest entry angle that does not crash."""
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if first_pass(mid, k, dU)[0] == 'crash' else (lo, mid)
    return hi


def escape_edge(b_crash, k=1.0, dU=0.0, hi=9.0, tol=1e-9):
    """Smallest entry angle above the crash edge that escapes (energy at exit >= 0)."""
    lo = b_crash + 1e-6
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if first_pass(mid, k, dU)[0] == 'escape' else (mid, hi)
    return lo


def beta_for_apoapsis(h_alt, b_crash, b_escape, k=1.0, dU=0.0, tol=1e-9):
    """Entry angle giving a post-pass apoapsis altitude h_alt (m); the apoapsis rises with beta inside the window."""
    lo, hi = b_crash, b_escape
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        st, res = first_pass(mid, k, dU)
        too_high = (st == 'escape') or (st == 'capture' and res[0] > h_alt)
        lo, hi = (lo, mid) if too_high else (mid, hi)
    return 0.5 * (lo + hi)


def window(k=1.0, dU=0.0, tol_alt=1000e3):
    """All the corridor numbers for one (k, dU): crash edge, escape edge, and the betas giving target - tol,
    target, target + tol apoapsis."""
    bc = crash_edge(k, dU)
    be = escape_edge(bc, k, dU)
    return dict(crash=bc, escape=be,
                lo=beta_for_apoapsis(H_TARGET - tol_alt, bc, be, k, dU),
                target=beta_for_apoapsis(H_TARGET, bc, be, k, dU),
                hi=beta_for_apoapsis(H_TARGET + tol_alt, bc, be, k, dU))


def verify_fast_model():
    """Compare the fast model with the class-based Simulation for several cases (apoapsis altitude, km)."""
    print('verification of the fast model against aerocapture_rot3d.Simulation (dt_fine = 0.5 s in both):')
    cases = [(4.883943, 1.0, 0.0), (4.883943, 1.02, 0.0), (4.90, 0.98, 0.0), (4.883943, 1.0, 5.0),
             (4.80, 1.0, 0.0), (4.95, 1.0, 0.0)]
    worst = 0.0
    for beta, k, dU in cases:
        sim, titan = m.build_default_simulation()
        sim.ship.cd = CD * k
        sim.u0 = U0 + dU
        t, z = sim.first_pass(beta, dt_fine=0.5)
        zf = z[:, -1]
        if sim.dist(zf) <= R + 1:
            ref = 'crash'
        else:
            eps, a, e, ra = sim.orbital_elements(zf)
            ref = 'escape' if eps >= 0 else (ra - R)
        st, res = first_pass(beta, k, dU)
        fast = st if res is None else res[0]
        if isinstance(ref, float) and isinstance(fast, float):
            diff = abs(ref - fast) / 1e3
            worst = max(worst, diff)
            print(f'  beta={beta}, k={k}, dU={dU:+.0f}: class {ref/1e3:10.3f} km | fast {fast/1e3:10.3f} km | diff {diff:.4f} km')
        else:
            print(f'  beta={beta}, k={k}, dU={dU:+.0f}: class {ref} | fast {fast} | {"match" if ref == fast else "MISMATCH"}')
    print(f'  largest apoapsis difference between the two models: {worst:.4f} km')
