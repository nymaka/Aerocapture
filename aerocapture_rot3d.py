"""Aerocapture at Titan with (A) rotation of the moon in the 2-D equatorial plane and
(B) a full 3-D model with an out-of-plane approach. Baseline behaviour is recovered with omega = 0, psi = 0."""
import os
import numpy as np
import matplotlib.pyplot as plt

G = 6.674e-11
TITAN_OMEGA = 2 * np.pi / (15.945 * 86400)      # rad/s, tidally locked, > 0 = anticlockwise


class Atmosphere:
    def __init__(self, file):
        data = np.loadtxt(file, skiprows=1)
        self.z0, self.rh0 = data[:, 0], data[:, 1]
        self.log_rh0 = np.log(self.rh0)
        self.m_low = (self.log_rh0[1] - self.log_rh0[0]) / (self.z0[1] - self.z0[0])
        self.m_high = (self.log_rh0[-1] - self.log_rh0[-2]) / (self.z0[-1] - self.z0[-2])

    def density(self, z):
        z = np.asarray(z)
        lr = np.interp(z, self.z0, self.log_rh0)
        lr = np.where(z < self.z0[0], self.log_rh0[0] + self.m_low * (z - self.z0[0]), lr)
        lr = np.where(z > self.z0[-1], self.log_rh0[-1] + self.m_high * (z - self.z0[-1]), lr)
        return np.exp(lr)


class TargetBody:
    def __init__(self, name, mass, radius, atmosphere_height, atmosphere, omega=0.0):
        self.name, self.mass, self.radius = name, mass, radius
        self.atmosphere_height, self.atmosphere = atmosphere_height, atmosphere
        self.MU = G * mass
        self.omega = omega                      # rotation rate about +z, rad/s

    def density(self, altitude):
        return float(self.atmosphere.density(altitude))

    def in_atmosphere(self, r):
        return r < self.radius + self.atmosphere_height


class SpaceShip:
    def __init__(self, mass, area, cd, cd_model=None, cl=0.0):
        self.mass, self.area, self.cd, self.cd_model, self.cl = mass, area, cd, cd_model, cl

    def drag_coefficient(self, rho):
        return self.cd if self.cd_model is None else self.cd_model(rho)

    def drag_factor(self, rho, v):
        return rho * self.drag_coefficient(rho) * self.area * v / (2 * self.mass)

    def lift_factor(self, rho, v, scale=1.0):
        return rho * self.cl * scale * self.area * v / (2 * self.mass)


class Simulation:
    """2-D equatorial model. State z = [x, y, vx, vy]."""

    def __init__(self, body, ship, x0, y0, u0, lift_control=None):
        self.body, self.ship = body, ship
        self.x0, self.y0, self.u0 = x0, y0, u0
        self.lift_control = lift_control

    # ---- helpers that work for both 4-state and 6-state vectors ----
    def dist(self, z):
        n = z.shape[0] // 2
        return np.linalg.norm(z[:n], axis=0)

    def radial_dot(self, z):
        n = len(z) // 2
        return np.dot(z[:n], z[n:])

    def state_deriv(self, t, z, drag=True):
        x, y, vx, vy = z
        r = np.hypot(x, y)
        wx = vx + self.body.omega * y            # velocity relative to the co-rotating air: v - omega x r
        wy = vy - self.body.omega * x
        w = np.hypot(wx, wy)
        k = kL = 0.0
        side = 1.0
        if drag:
            rho = self.body.density(r - self.body.radius)
            k = self.ship.drag_factor(rho, w)
            scale = 1.0 if self.lift_control is None else self.lift_control(t, z)
            kL = self.ship.lift_factor(rho, w, scale)
            side = 1.0 if (x * vy - y * vx) >= 0 else -1.0
        ax = -self.body.MU * x / r**3 - k * wx + side * kL * wy
        ay = -self.body.MU * y / r**3 - k * wy - side * kL * wx
        return np.array([vx, vy, ax, ay])

    def dt_adaptive(self, dt_fine=0.1, dt_coarse=5.0):
        def f(t, z):
            return dt_fine if self.body.in_atmosphere(self.dist(z)) else dt_coarse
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
        state = {'entered': False}

        def stop(t, z):
            r = self.dist(z)
            if r <= self.body.radius:
                return True
            if self.body.in_atmosphere(r):
                state['entered'] = True
            elif state['entered']:
                return True
            return r > 2e7 and self.radial_dot(z) > 0
        return solve_ivp(self.state_deriv, 0, 1e5, self.dt_adaptive(dt_fine),
                         self.initial_state(beta_deg), method=method, stop=stop)

    def apoapsis_error(self, beta_deg, h_target=9000e3, dt_fine=0.1):
        t, z = self.first_pass(beta_deg, dt_fine)
        zf = z[:, -1]
        if self.dist(zf) <= self.body.radius + 1.0:
            return None
        eps, a, e, ra = self.orbital_elements(zf)
        r_apo = -self.body.MU / (2 * eps) * (1 + e) if eps != 0 else np.inf
        return 1.0 / r_apo - 1.0 / (self.body.radius + h_target)

    def full_trajectory(self, beta_deg, dt_fine=0.1, tmax=2e5):
        def stop(t, z):
            return self.dist(z) <= self.body.radius
        t, z = solve_ivp(self.state_deriv, 0, tmax, self.dt_adaptive(dt_fine),
                         self.initial_state(beta_deg), stop=stop)
        r1, r2 = self.dist(z[:, -2]), self.dist(z[:, -1])
        s = (r1 - self.body.radius) / (r1 - r2)
        zi = z[:, -2] + s * (z[:, -1] - z[:, -2])
        ti = t[-2] + s * (t[-1] - t[-2])
        return t, z, ti, zi

    def apoapsis_index(self, z):
        r = self.dist(z)
        inside = self.body.in_atmosphere(r)
        k_in = np.argmax(inside)
        k_out = k_in + np.argmax(~inside[k_in:])
        k_re = k_out + np.argmax(inside[k_out:])
        return k_out + np.argmax(r[k_out:k_re])

    def surface_coordinates(self, z, t):
        """(latitude, longitude) in deg in the body-fixed frame (axes coincide with x, y, z at t = 0)."""
        ang = self.body.omega * t
        xb = np.cos(ang) * z[0] + np.sin(ang) * z[1]
        yb = -np.sin(ang) * z[0] + np.cos(ang) * z[1]
        zz = z[2] if len(z) == 6 else 0.0
        lat = np.degrees(np.arcsin(zz / self.dist(z)))
        return lat, np.degrees(np.arctan2(yb, xb))


class Simulation3D(Simulation):
    """3-D model, state z = [x, y, z, vx, vy, vz]. The rotation axis is +z, so x-y is the equatorial plane.
    The approach starts at (x0, y0, 0). beta is the in-plane angle as before; psi tilts the velocity out of
    the equatorial plane (psi = 0 reproduces the 2-D case exactly)."""

    def __init__(self, body, ship, x0, y0, u0, psi_deg=0.0, lift_control=None):
        super().__init__(body, ship, x0, y0, u0, lift_control=lift_control)
        self.psi_deg = psi_deg

    def initial_state(self, beta_deg):
        b, p = np.radians(beta_deg), np.radians(self.psi_deg)
        v = self.u0 * np.array([-np.cos(b) * np.cos(p), np.sin(b) * np.cos(p), np.sin(p)])
        return np.array([self.x0, self.y0, 0.0, *v])

    def state_deriv(self, t, z, drag=True):
        r_vec, v_vec = z[:3], z[3:]
        r = np.linalg.norm(r_vec)
        acc = -self.body.MU * r_vec / r**3
        if drag:
            om = self.body.omega
            w_vec = v_vec - np.array([-om * z[1], om * z[0], 0.0])        # v - omega x r
            w = np.linalg.norm(w_vec)
            rho = self.body.density(r - self.body.radius)
            acc = acc - self.ship.drag_factor(rho, w) * w_vec
            if self.ship.cl != 0.0:
                up = r_vec / r
                lift_dir = up - np.dot(up, w_vec) / w**2 * w_vec            # away from the body, perpendicular to w
                nrm = np.linalg.norm(lift_dir)
                if nrm > 1e-12:
                    scale = 1.0 if self.lift_control is None else self.lift_control(t, z)
                    acc = acc + self.ship.lift_factor(rho, w, scale) * w * lift_dir / nrm
        return np.array([*v_vec, *acc])

    def orbital_elements(self, z):
        r_vec, v_vec = z[:3], z[3:]
        r = np.linalg.norm(r_vec)
        eps = 0.5 * np.dot(v_vec, v_vec) - self.body.MU / r
        hm = np.linalg.norm(np.cross(r_vec, v_vec))
        if eps >= 0:
            return eps, np.inf, np.inf, np.nan
        a = -self.body.MU / (2 * eps)
        e = np.sqrt(max(0.0, 1 + 2 * eps * hm**2 / self.body.MU**2))
        return eps, a, e, a * (1 + e)

    def inclination(self, z):
        h = np.cross(z[:3], z[3:])
        return np.degrees(np.arccos(h[2] / np.linalg.norm(h)))


def step_rk(f, t, dt, z):
    k1 = f(t, z)
    k2 = f(t + dt / 2, z + dt * k1 / 2)
    k3 = f(t + dt / 2, z + dt * k2 / 2)
    k4 = f(t + dt, z + dt * k3)
    return z + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def step_euler(f, t, dt, z):
    return z + dt * f(t, z)


def solve_ivp(f, t0, tmax, dt, z0, method='RK', stop=None):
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


def secant(f, x0, x1, tol=1e-8, maxit=50):
    f0, f1 = f(x0), f(x1)
    for i in range(maxit):
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        if abs(x2 - x1) < tol:
            return x2, i + 1
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
    raise RuntimeError('secant did not converge')


def find_beta(sim, h_target=9000e3, b_start=3.0, b_end=7.0, db=0.2, dt_fine=1.0):
    """1) coarse upward scan for the first beta that does not crash; 2) bisection to the crash boundary;
    3) fine upward scan for the sign change of f (f > 0: apoapsis below target); 4) secant."""
    f = lambda b: sim.apoapsis_error(b, h_target, dt_fine)
    b = b_start
    while f(b) is None:
        b += db
        if b > b_end:
            raise RuntimeError('every beta in the scan range crashes')
    lo, hi = b - db, b
    for _ in range(18):                                    # crash / no-crash boundary
        mid = 0.5 * (lo + hi)
        if f(mid) is None:
            lo = mid
        else:
            hi = mid
    prev_b, prev_f = hi, f(hi)
    if prev_f <= 0:
        raise RuntimeError('no bound orbit just above the crash boundary')
    b = hi
    while b < hi + 0.3:
        b += 0.004
        fb = f(b)
        if fb <= 0:
            return secant(f, prev_b, b)
        prev_b, prev_f = b, fb
    raise RuntimeError('no escape boundary found')


def build_default_simulation(cd_model=None, cl=0.0, lift_control=None, omega=0.0):
    data_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'titan_height_density.txt')
    atm = Atmosphere(data_file)
    titan = TargetBody('Titan', mass=1.3452e23, radius=2574e3, atmosphere_height=1000e3,
                       atmosphere=atm, omega=omega)
    craft = SpaceShip(mass=2000.0, area=14.0, cd=1.2, cd_model=cd_model, cl=cl)
    sim = Simulation(titan, craft, x0=12000e3, y0=2000e3, u0=6500.0, lift_control=lift_control)
    return sim, titan
