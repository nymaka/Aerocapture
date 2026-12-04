import os
import numpy as np
import matplotlib.pyplot as plt
from drag_model import drag_coefficient
# ---- Constants (SI) ----
G = 6.674e-11


class Atmosphere:
    def __init__(self, file):
        data = np.loadtxt(file, skiprows=1)
        self.z0 = data[:, 0]
        self.rh0 = data[:, 1]
        self.log_rh0 = np.log(self.rh0)

        # the deepest crater on Titan is 2.8 km below the surface, so the profile must be extrapolated
        # to at least z = -2800 m. The line through the first two data points is used for z < 0.
        self.m_low = (self.log_rh0[1] - self.log_rh0[0]) / (self.z0[1] - self.z0[0])
        # the data set stops at 2200 km, so the line through the last two points is used above that,
        # even though the density is negligible there.
        self.m_high = (self.log_rh0[-1] - self.log_rh0[-2]) / (self.z0[-1] - self.z0[-2])

    def density(self, z):
        z = np.asarray(z)
        # interpolate ln(rho): the profile is close to exponential, so this is more accurate than linear in rho
        log_rho = np.interp(z, self.z0, self.log_rh0)
        log_rho = np.where(z < self.z0[0], self.log_rh0[0] + self.m_low * (z - self.z0[0]), log_rho)
        log_rho = np.where(z > self.z0[-1], self.log_rh0[-1] + self.m_high * (z - self.z0[-1]), log_rho)
        return np.exp(log_rho)


class TargetBody:
    def __init__(self, name, mass, radius, atmosphere_height, atmosphere):
        self.name = name
        self.mass = mass
        self.radius = radius
        self.atmosphere_height = atmosphere_height
        self.atmosphere = atmosphere
        self.MU = G * mass

    def density(self, altitude):
        return float(self.atmosphere.density(altitude))

    def in_atmosphere(self, r):
        return r < self.radius + self.atmosphere_height


class SpaceShip:
    def __init__(self, mass, area, cd, cd_model=None, cl=0.0):
        self.mass = mass
        self.area = area
        self.cd = cd                 # constant Cd, used when cd_model is None
        self.cd_model = cd_model     # optional function: rho -> Cd
        self.cl = cl                 # lift coefficient: > 0 lift-up, < 0 lift-down, 0 = no lift

    def drag_coefficient(self, rho):
        if self.cd_model is None:
            return self.cd
        return self.cd_model(rho)

    def drag_factor(self, rho, v):
        return rho * self.drag_coefficient(rho) * self.area * v / (2 * self.mass)

    def lift_factor(self, rho, v, scale=1.0):
        """Same form as drag_factor. scale in [-1, 1] lets a guidance law modulate the lift."""
        return rho * self.cl * scale * self.area * v / (2 * self.mass)


class Simulation:
    def __init__(self, body, ship, x0, y0, u0, lift_control=None):
        self.body = body
        self.ship = ship
        self.x0 = x0
        self.y0 = y0
        self.u0 = u0
        self.lift_control = lift_control   # optional function (t, z) -> scale in [-1, 1]

    def state_deriv(self, t, z, drag=True):
        """z = [x, y, vx, vy]. Gravity + quadratic drag + optional lift (drag=False turns off all aerodynamics)."""
        x, y, vx, vy = z
        r = np.hypot(x, y)
        v = np.hypot(vx, vy)
        k = 0.0       # drag factor
        kL = 0.0      # lift factor
        side = 1.0
        if drag:
            rho = self.body.density(r - self.body.radius)
            k = self.ship.drag_factor(rho, v)
            scale = 1.0 if self.lift_control is None else self.lift_control(t, z)
            kL = self.ship.lift_factor(rho, v, scale)
            # +1 for anticlockwise motion (h > 0), -1 for clockwise, so positive cl is always "away from the body"
            side = 1.0 if (x * vy - y * vx) >= 0 else -1.0
        # drag opposes the velocity; lift acts along (vy, -vx), i.e. the velocity turned 90 deg clockwise
        ax = -self.body.MU * x / r**3 - k * vx + side * kL * vy
        ay = -self.body.MU * y / r**3 - k * vy - side * kL * vx
        return np.array([vx, vy, ax, ay])

    def dt_adaptive(self, dt_fine=0.1, dt_coarse=5.0):
        """Fine step inside the atmosphere, coarse outside."""
        def f(t, z):
            return dt_fine if self.body.in_atmosphere(np.hypot(z[0], z[1])) else dt_coarse
        return f

    def initial_state(self, beta_deg):
        b = np.radians(beta_deg)
        return np.array([self.x0, self.y0, -self.u0 * np.cos(b), +self.u0 * np.sin(b)])

    def orbital_elements(self, z):
        x, y, vx, vy = z
        r = np.hypot(x, y)
        eps = 0.5 * (vx**2 + vy**2) - self.body.MU / r
        hm = x * vy - y * vx
        if eps >= 0:
            return eps, np.inf, np.inf, np.nan
        a = -self.body.MU / (2 * eps)
        e = np.sqrt(max(0.0, 1 + 2 * eps * hm**2 / self.body.MU**2))
        return eps, a, e, a * (1 + e)

    def first_pass(self, beta_deg, dt_fine=0.1, method='RK'):
        """Integrate until the craft first leaves the atmosphere (or impacts / escapes)."""
        state = {'entered': False}

        def stop(t, z):
            r = np.hypot(z[0], z[1])
            if r <= self.body.radius:
                return True
            if self.body.in_atmosphere(r):
                state['entered'] = True
            elif state['entered']:
                return True                      # left the atmosphere again
            return r > 2e7 and (z[0]*z[2] + z[1]*z[3]) > 0   # skipped past without entering
        return solve_ivp(
            self.state_deriv, 0, 1e5, self.dt_adaptive(dt_fine),
            self.initial_state(beta_deg), method=method, stop=stop)

    def apoapsis_error(self, beta_deg, h_target=9000e3, dt_fine=0.1):
        """f(beta) = 1/r_apo - 1/r_target, evaluated just after the first atmospheric pass.
        Smooth through eps = 0 (escape gives f < 0). Returns None if the craft crashed
        during the first pass (no valid exit state)."""
        t, z = self.first_pass(beta_deg, dt_fine)
        zf = z[:, -1]
        if np.hypot(zf[0], zf[1]) <= self.body.radius + 1.0:
            return None
        eps, a, e, ra = self.orbital_elements(zf)
        r_apo = -self.body.MU / (2 * eps) * (1 + e) if eps != 0 else np.inf
        return 1.0 / r_apo - 1.0 / (self.body.radius + h_target)

    def full_trajectory(self, beta_deg, dt_fine=0.1, tmax=2e5):
        """Run with no burn until the surface is reached; the crossing is found by linear interpolation."""
        def stop(t, z):
            return np.hypot(z[0], z[1]) <= self.body.radius
        t, z = solve_ivp(
            self.state_deriv, 0, tmax, self.dt_adaptive(dt_fine),
            self.initial_state(beta_deg), stop=stop)
        r1, r2 = np.hypot(z[0, -2], z[1, -2]), np.hypot(z[0, -1], z[1, -1])
        s = (r1 - self.body.radius) / (r1 - r2)
        zi = z[:, -2] + s * (z[:, -1] - z[:, -2])
        ti = t[-2] + s * (t[-1] - t[-2])
        return t, z, ti, zi

    def apoapsis_index(self, z):
        """Index of the apoapsis of the orbit after the first atmospheric pass:
        the largest radius between the first exit from the atmosphere and the next re-entry."""
        r = np.hypot(z[0], z[1])
        inside = self.body.in_atmosphere(r)
        k_in = np.argmax(inside)
        k_out = k_in + np.argmax(~inside[k_in:])
        k_re = k_out + np.argmax(inside[k_out:])
        return k_out + np.argmax(r[k_out:k_re])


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


# ================= Secant method for beta =================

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

def find_beta(sim, h_target=9000e3, b_start=4.0, b_end=6.0, db=0.01):
    """Scan upward for the pair of betas where f goes from > 0 to <= 0, then refine with the secant.
    f > 0: apoapsis below target. f <= 0: apoapsis above target, or escape."""
    prev_b, prev_f = None, None
    b = b_start
    while b <= b_end:
        fb = sim.apoapsis_error(b, h_target)      # None = crashed during the first pass
        if fb is not None:
            if prev_f is not None and prev_f > 0 >= fb:
                return secant(lambda x: sim.apoapsis_error(x, h_target), prev_b, b)
            prev_b, prev_f = b, fb
        b += db
    raise RuntimeError('no capture window found in the scan range')


def build_default_simulation(cd_model=None, cl=0.0, lift_control=None):
    """Titan, the spacecraft and the initial conditions of the assignment.
    cd_model: optional function rho -> Cd (None = constant Cd = 1.2).
    cl: lift coefficient (> 0 lift-up, < 0 lift-down, 0 = no lift).
    lift_control: optional function (t, z) -> scale in [-1, 1] that modulates the lift."""
    data_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'titan_height_density.txt')
    atm = Atmosphere(data_file)
    titan = TargetBody('Titan', mass=1.3452e23, radius=2574e3, atmosphere_height=1000e3, atmosphere=atm)
    craft = SpaceShip(mass=2000.0, area=14.0, cd=1.2, cd_model=cd_model, cl=cl)
    sim = Simulation(titan, craft, x0=12000e3, y0=2000e3, u0=6500.0, lift_control=lift_control)
    return sim, titan

if __name__ == '__main__':
    kn_model = lambda rho: drag_coefficient(rho, Cd_cont=1.2, Cd_fm=2.2, Kn_mid=0.1, width=0.7, A=14.0)
    sim, titan = build_default_simulation(cd_model=kn_model)
    h_target = 9000e3

    # --- Test 1: no drag ---
    t, z = solve_ivp(lambda t, z: sim.state_deriv(t, z, drag=False), 0, 2000, 1.0, sim.initial_state(20))
    E = 0.5 * (z[2]**2 + z[3]**2) - titan.MU / np.hypot(z[0], z[1])
    print('No-drag energy drift (relative): %.2e' % ((E.max() - E.min()) / abs(E[0])))

    # --- Test 2: scan beta (crash -> capture -> escape) ---
    for b in [3, 4, 4.5, 4.8, 4.9, 5, 6, 8]:
        t, z = sim.first_pass(b)
        r = np.hypot(z[0, -1], z[1, -1])
        rmin = np.hypot(z[0], z[1]).min()
        eps, a, e, ra = sim.orbital_elements(z[:, -1])
        print(f'beta={b:5.2f}  t_end={t[-1]:8.1f}s  r_end-R={(r-titan.radius)/1e3:9.1f}km  '
              f'min alt={(rmin-titan.radius)/1e3:8.1f}km  eps={eps:.3e}  apo alt={(ra-titan.radius)/1e3:10.1f}km')

    # --- Secant ---
    print('\n--- Secant ---')
    beta, nit = secant(lambda b: sim.apoapsis_error(b, h_target), 4.88, 4.89)
    print(f'beta = {beta:.5f} deg after {nit} iterations')

    # --- Full trajectory, apoapsis and impact ---
    t, z, ti, zi = sim.full_trajectory(beta)
    k_apo = sim.apoapsis_index(z)
    r_apo = np.hypot(z[0, k_apo], z[1, k_apo])
    print(f'apoapsis alt = {(r_apo - titan.radius)/1e3:.2f} km at t = {t[k_apo]:.0f} s, '
          f'(x, y) = ({z[0, k_apo]/1e3:.1f}, {z[1, k_apo]/1e3:.1f}) km')
    print(f'impact at t = {ti:.1f} s, (x, y) = ({zi[0]/1e3:.2f}, {zi[1]/1e3:.2f}) km, '
          f'r - R = {np.hypot(zi[0], zi[1]) - titan.radius:.2f} m')

    # --- Plot ---
    th = np.linspace(0, 2 * np.pi, 400)
    R, Ha = titan.radius, titan.atmosphere_height
    plt.figure(figsize=(7, 7))
    plt.plot(z[0] / 1e3, z[1] / 1e3, 'b', label='Trajectory')
    plt.plot(R * np.cos(th) / 1e3, R * np.sin(th) / 1e3, 'k', label='Titan surface')
    plt.plot((R + Ha) * np.cos(th) / 1e3, (R + Ha) * np.sin(th) / 1e3, 'c--', lw=0.8,
             label=f'Atmosphere limit ({Ha/1e3:.0f} km)')
    plt.plot(z[0, k_apo] / 1e3, z[1, k_apo] / 1e3, 'ro', label='Apoapsis')
    plt.plot(zi[0] / 1e3, zi[1] / 1e3, 'm*', ms=12, label='Impact')
    plt.axis('equal')
    plt.grid(alpha=0.3)
    plt.xlabel('x, km')
    plt.ylabel('y, km')
    plt.legend()
    plt.title(f'beta = {beta:.4f} deg')
    plt.savefig('trajectory.png', dpi=150)
    plt.show()

        # --- Lift study: constant lift coefficient, cl = (L/D) * Cd ---
    print('\n--- Lift study ---')
    for LD in [-0.3, -0.1, 0.0, 0.1, 0.3]:
        sim_l, titan_l = build_default_simulation(cl=LD * 1.2)
        beta_l, nit_l = find_beta(sim_l, b_start=3.0, b_end=7.0)
        t_l, z_l, ti_l, zi_l = sim_l.full_trajectory(beta_l)
        print(f'L/D = {LD:5.2f}: beta = {beta_l:.5f} deg ({nit_l} it), '
              f'impact = ({zi_l[0]/1e3:.1f}, {zi_l[1]/1e3:.1f}) km')
