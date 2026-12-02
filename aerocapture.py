import numpy as np
import matplotlib.pyplot as plt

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
h_target = 9000e3     # target apoapsis altitude, m
H_ATM = 1000e3        # altitude above which drag is treated as negligible (rho < 4e-10)


class Atmosphere:
    def __init__(self, file):
        data = np.loadtxt(file, skiprows=1)
        self.z0 = data[:, 0]
        self.rh0 = data[:, 1]
        self.log_rh0 = np.log(self.rh0)

        #the deepest crater on Titan is 2.8km below surface, so need to model for z until -2800m at least to maintain accuracy at all times.
        #this works out the line that would be used to extrapolate the density for z < 0, using the first two points of the data set.
        self.m_low = (self.log_rh0[1] - self.log_rh0[0]) / (self.z0[1] - self.z0[0])
        self.m_high = (self.log_rh0[-1] - self.log_rh0[-2]) / (self.z0[-1] - self.z0[-2])
        #the data set goes to 2200km above the surface so the same method as above is used to extrapolate the density for z > 2200km, even though the density is negligible.
        #this like uses thje last two points of the data set to work out the line that would be used to extrapolate the density for z > 2200km.
    
    def density(self, z):
            z = np.asarray(z)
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
    def __init__(self, mass, area, cd):
        self.mass = mass
        self.area = area
        self.cd = cd

    def drag_factor(self, rho, v):
        return rho * self.cd * self.area * v / (2 * self.mass)
    

class Simulation:
    def __init__(self, body, ship, x0, y0, u0):
        self.body = body
        self.ship = ship
        self.x0 = x0
        self.y0 = y0
        self.u0 = u0

    def state_deriv(self, t, z, drag=True):
        """z = [x, y, vx, vy]. Gravity + quadratic drag."""
        x, y, vx, vy = z
        r = np.hypot(x, y)
        v = np.hypot(vx, vy)
        k = 0.0
        if drag:
            rho = self.body.density(r - self.body.radius)
            k = self.ship.drag_factor(rho, v)
        ax = -self.body.MU * x / r**3 - k * vx
        ay = -self.body.MU * y / r**3 - k * vy
        return np.array([vx, vy, ax, ay])

    def dt_adaptive(self,dt_fine=0.1, dt_coarse=5.0):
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

    def full_trajectory(self,beta_deg, dt_fine=0.1, tmax=2e5):
        def stop(t, z):
            return np.hypot(z[0], z[1]) <= self.body.radius
        t, z = solve_ivp(
            self.state_deriv, 0, tmax, self.dt_adaptive(dt_fine),
            self.initial_state(beta_deg), stop=stop)
        # linear interpolation of the surface crossing between the last two states
        r1, r2 = np.hypot(z[0, -2], z[1, -2]), np.hypot(z[0, -1], z[1, -1])
        s = (r1 - self.body.radius) / (r1 - r2)
        zi = z[:, -2] + s * (z[:, -1] - z[:, -2])
        ti = t[-2] + s * (t[-1] - t[-2])
        return t, z, ti, zi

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


if __name__ == '__main__':
    atm = Atmosphere('titan_height_density.txt')
    titan = TargetBody('Titan', mass=1.3452e23, radius=2574e3, atmosphere_height=1000e3, atmosphere=atm)
    craft = SpaceShip(mass=2000.0, area=14.0, cd=1.2)
    sim = Simulation(titan, craft, x0=12000e3, y0=2000e3, u0=6500.0)

    # --- Test 1: no drag ---
    t, z = solve_ivp(lambda t, z: sim.state_deriv(t, z, drag=False), 0, 2000, 1.0, sim.initial_state(20))
    E = 0.5 * (z[2]**2 + z[3]**2) - titan.MU / np.hypot(z[0], z[1])
    print('No-drag energy drift (relative): %.2e' % ((E.max() - E.min()) / abs(E[0])))

    # --- Test 2: scan beta ---
    for b in [5, 10, 15, 20, 25, 30]:
        t, z = sim.first_pass(b)
        r = np.hypot(z[0, -1], z[1, -1])
        rmin = np.hypot(z[0], z[1]).min()
        eps, a, e, ra = sim.orbital_elements(z[:, -1])
        print(f'beta={b:5.1f}  t_end={t[-1]:8.1f}s  r_end-R={(r-titan.radius)/1e3:9.1f}km  '
              f'min alt={(rmin-titan.radius)/1e3:8.1f}km  eps={eps:.3e}  apo alt={(ra-titan.radius)/1e3:10.1f}km')

    # --- Secant ---
    print('\n--- Secant ---')
    h_target = 9000e3
    beta, nit = secant(lambda b: sim.apoapsis_error(b, h_target), 4.88, 4.89)
    print(f'beta = {beta:.5f} deg after {nit} iterations')

    t, z, ti, zi = sim.full_trajectory(beta)
    # ... keep your apoapsis print and plotting code here, replacing R -> titan.radius and H_ATM -> titan.atmosphere_height