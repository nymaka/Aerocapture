import numpy as np
import matplotlib.pyplot as plt
from Titan_atm import atmospheric_profile

# ---- Constants (SI) ----
G = 6.674e-11
M = 1.3452e23
MU = G * M            # gravitational parameter, m^3/s^2
R = 2574e3            # Titan radius, m
m = 2000.0            # spacecraft mass, kg
A = 14.0              # cross-sectional area, m^2
CD = 1.2              # drag coefficient
U0 = 6500.0           # approach speed, m/s
X0, Y0 = 12000e3, 2000e3
H_TARGET = 9000e3     # target apoapsis altitude, m
H_ATM = 1000e3        # altitude above which drag is treated as negligible (rho < 4e-10)


def state_deriv_titan(t, z, drag=True):
    """z = [x, y, vx, vy]. Gravity + quadratic drag."""
    x, y, vx, vy = z
    r = np.hypot(x, y)
    v = np.hypot(vx, vy)
    k = 0.0
    if drag:
        rho = float(atmospheric_profile(r - R))
        k = rho * CD * A * v / (2 * m)
    ax = -MU * x / r**3 - k * vx
    ay = -MU * y / r**3 - k * vy
    return np.array([vx, vy, ax, ay])


def step_rk(f, t, dt, z):
    k1 = f(t, z)
    k2 = f(t + dt / 2, z + dt * k1 / 2)
    k3 = f(t + dt / 2, z + dt * k2 / 2)
    k4 = f(t + dt, z + dt * k3)
    return z + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def step_euler(f, t, dt, z):
    return z + dt * f(t, z)


def solve_ivp(f, t0, tmax, dt, z0, method='RK', stop=None):
    """dt may be a float or a function dt(t, z). stop(t, z) -> True ends the run."""
    step = {'RK': step_rk, 'Euler': step_euler}[method]
    t = [t0]
    z = [np.ravel(np.asarray(z0, dtype=float))]
    while t[-1] < tmax:
        h = dt(t[-1], z[-1]) if callable(dt) else dt
        zn = step(f, t[-1], h, z[-1])
        t.append(t[-1] + h)
        z.append(zn)
        if stop is not None and stop(t[-1], zn):
            break
    return np.array(t), np.array(z).T


def dt_adaptive(dt_fine=0.1, dt_coarse=5.0):
    """Fine step inside the atmosphere, coarse outside."""
    def f(t, z):
        return dt_fine if np.hypot(z[0], z[1]) - R < H_ATM else dt_coarse
    return f


def initial_state(beta_deg):
    b = np.radians(beta_deg)
    return np.array([X0, Y0, -U0 * np.cos(b), -U0 * np.sin(b)])


def orbital_elements(z):
    x, y, vx, vy = z
    r = np.hypot(x, y)
    eps = 0.5 * (vx**2 + vy**2) - MU / r
    hm = x * vy - y * vx
    if eps >= 0:
        return eps, np.inf, np.inf, np.nan
    a = -MU / (2 * eps)
    e = np.sqrt(max(0.0, 1 + 2 * eps * hm**2 / MU**2))
    return eps, a, e, a * (1 + e)


def first_pass(beta_deg, dt_fine=0.1, method='RK'):
    """Integrate until the craft first leaves the atmosphere (or impacts / escapes)."""
    state = {'entered': False}

    def stop(t, z):
        r = np.hypot(z[0], z[1])
        if r <= R:
            return True
        if r < R + H_ATM:
            state['entered'] = True
        elif state['entered']:
            return True                      # left the atmosphere again
        return r > 2e7 and (z[0]*z[2] + z[1]*z[3]) > 0   # skipped past without entering
    t, z = solve_ivp(state_deriv_titan, 0, 1e5, dt_adaptive(dt_fine), initial_state(beta_deg),
                     method=method, stop=stop)
    return t, z


if __name__ == '__main__':
    # --- Test 1: no drag -> specific energy and angular momentum conserved
    t, z = solve_ivp(lambda t, z: state_deriv_titan(t, z, drag=False), 0, 2000, 1.0, initial_state(20))
    E = 0.5 * (z[2]**2 + z[3]**2) - MU / np.hypot(z[0], z[1])
    print('No-drag energy drift (relative): %.2e' % ((E.max() - E.min()) / abs(E[0])))

    # --- Test 2: scan beta
    for b in [5, 10, 15, 20, 25, 30]:
        t, z = first_pass(b)
        r = np.hypot(z[0, -1], z[1, -1])
        rmin = np.hypot(z[0], z[1]).min()
        eps, a, e, ra = orbital_elements(z[:, -1])
        print(f'beta={b:5.1f}  t_end={t[-1]:8.1f}s  r_end-R={(r-R)/1e3:9.1f}km  '
              f'min alt={(rmin-R)/1e3:8.1f}km  eps={eps:.3e}  apo alt={(ra-R)/1e3:10.1f}km')


# ================= Secant method for beta =================
def apoapsis_error(beta_deg, dt_fine=0.1):
    """f(beta) = 1/r_apo - 1/r_target, evaluated just after the first atmospheric pass.
    Smooth through eps = 0 (escape gives f < 0). Returns None if the craft crashed
    during the first pass (no valid exit state)."""
    t, z = first_pass(beta_deg, dt_fine)
    zf = z[:, -1]
    if np.hypot(zf[0], zf[1]) <= R + 1.0:
        return None
    eps, a, e, ra = orbital_elements(zf)
    r_apo = -MU / (2 * eps) * (1 + e) if eps != 0 else np.inf
    return 1.0 / r_apo - 1.0 / (R + H_TARGET)


def secant(f, x0, x1, tol=1e-8, maxit=50):
    """Secant root finder. Stops when |x_new - x| < tol (degrees)."""
    f0, f1 = f(x0), f(x1)
    for i in range(maxit):
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        if abs(x2 - x1) < tol:
            return x2, i + 1
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
    raise RuntimeError('secant did not converge')


# ================= Full trajectory and impact =================
def full_trajectory(beta_deg, dt_fine=0.1, tmax=2e5):
    def stop(t, z):
        return np.hypot(z[0], z[1]) <= R
    t, z = solve_ivp(state_deriv_titan, 0, tmax, dt_adaptive(dt_fine), initial_state(beta_deg), stop=stop)
    # linear interpolation of the surface crossing between the last two states
    r1, r2 = np.hypot(z[0, -2], z[1, -2]), np.hypot(z[0, -1], z[1, -1])
    s = (r1 - R) / (r1 - r2)
    zi = z[:, -2] + s * (z[:, -1] - z[:, -2])
    ti = t[-2] + s * (t[-1] - t[-2])
    return t, z, ti, zi


if __name__ == '__main__':
    print('\n--- Secant ---')
    beta, nit = secant(apoapsis_error, 23.80, 23.84)
    print(f'beta = {beta:.5f} deg after {nit} iterations')
    t, z, ti, zi = full_trajectory(beta)
    r = np.hypot(z[0], z[1])
    # apoapsis: largest r reached after the first exit from the atmosphere
    inside = r < R + H_ATM
    k_in = np.argmax(inside)
    k_out = k_in + np.argmax(~inside[k_in:])
    k_apo = k_out + np.argmax(r[k_out:k_out + 100000] == r[k_out:].max()) if False else k_out + np.argmax(r[k_out:])
    # (max of r after first exit; valid since the next entry is at lower r)
    k_re = k_out + np.argmax(inside[k_out:])
    k_apo = k_out + np.argmax(r[k_out:k_re])
    print(f'apoapsis alt = {(r[k_apo]-R)/1e3:.2f} km at t = {t[k_apo]:.0f} s')
    print(f'impact at t = {ti:.1f} s, (x, y) = ({zi[0]/1e3:.2f}, {zi[1]/1e3:.2f}) km, '
          f'r - R = {(np.hypot(zi[0], zi[1])-R):.2f} m')

    th = np.linspace(0, 2*np.pi, 400)
    plt.figure(figsize=(7, 7))
    plt.plot(z[0]/1e3, z[1]/1e3, 'b', label='Trajectory')
    plt.plot(R*np.cos(th)/1e3, R*np.sin(th)/1e3, 'k', label='Titan surface')
    plt.plot((R+H_ATM)*np.cos(th)/1e3, (R+H_ATM)*np.sin(th)/1e3, 'c--', lw=0.8, label='Atmosphere limit (1000 km)')
    plt.plot(z[0, k_apo]/1e3, z[1, k_apo]/1e3, 'ro', label='Apoapsis')
    plt.plot(zi[0]/1e3, zi[1]/1e3, 'm*', ms=12, label='Impact')
    plt.axis('equal'); plt.grid(alpha=0.3)
    plt.xlabel('x, km'); plt.ylabel('y, km'); plt.legend(); plt.title(f'beta = {beta:.4f} deg')
    plt.savefig('trajectory.png', dpi=150)
    plt.show()