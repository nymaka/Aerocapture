"""Verification tests for Section 3.5 of the report. Uses the functions in aerocapture.py."""
import numpy as np
import aerocapture as ac


def no_drag(t, z):
    return ac.state_deriv_titan(t, z, drag=False)


if __name__ == '__main__':
    beta, nit = ac.secant(ac.apoapsis_error, 4.88, 4.89)

    # ---- 1. Conservation without drag over one full orbit ----
    # start from the state where the satellite leaves the atmosphere after the first pass
    t, z = ac.first_pass(beta)
    z_exit = z[:, -1]
    eps, a, e, ra = ac.orbital_elements(z_exit)
    T = 2 * np.pi * np.sqrt(a**3 / ac.MU)                 # orbital period, s
    t, z = ac.solve_ivp(no_drag, 0, T, 5.0, z_exit)
    E = 0.5 * (z[2]**2 + z[3]**2) - ac.MU / np.hypot(z[0], z[1])   # specific orbital energy
    h = z[0] * z[3] - z[1] * z[2]                                    # specific angular momentum
    print(f'1) one orbit, T = {T:.0f} s, dt = 5 s, {len(t)-1} steps: '
          f'energy drift {(E.max()-E.min())/abs(E[0]):.1e}, angular momentum drift {(h.max()-h.min())/abs(h[0]):.1e}')

    # ---- 2. Order of accuracy: RK4 against Euler ----
    # position error after 6,000 s against a reference solution (RK4, dt = 0.25 s)
    tc = 6000.0
    t, z = ac.solve_ivp(no_drag, 0, tc - 1e-9, 0.25, z_exit)
    ref = z[:2, -1]
    for method, dts in [('RK', [5, 10, 20, 40, 80]), ('Euler', [0.25, 0.5, 1, 2, 4])]:
        err = []
        for dt in dts:
            t, z = ac.solve_ivp(no_drag, 0, tc - 1e-9, dt, z_exit, method=method)
            err.append(np.hypot(*(z[:2, -1] - ref)))
        slope = np.polyfit(np.log(dts), np.log(err), 1)[0]
        print(f'2) {method}: dt = {dts} s, error = ' + ', '.join(f'{x:.2g}' for x in err) + f' m, slope = {slope:.2f}')

    # ---- 3. Effect of the time step inside the atmosphere on beta ----
    for dt in [1.0, 0.4, 0.1, 0.05]:
        b, n = ac.secant(lambda x: ac.apoapsis_error(x, dt), 4.88, 4.89)
        print(f'3) dt_fine = {dt} s: beta = {b:.10f} deg')

    # ---- 4. Sensitivity of apoapsis to beta (meaning of the 1e-8 deg tolerance) ----
    def apo_alt(b):
        t, z = ac.first_pass(b)
        return (ac.orbital_elements(z[:, -1])[3] - ac.R) / 1e3
    d = 1e-5
    dHdb = (apo_alt(beta + d) - apo_alt(beta - d)) / (2 * d)
    print(f'4) dH/dbeta = {dHdb:.2e} km/deg, so 1e-8 deg changes the apoapsis by {dHdb*1e-8*1e3:.1f} m')

    # ---- 5. Apoapsis from Equation (10) against the simulated trajectory ----
    t, z, ti, zi = ac.full_trajectory(beta)
    r = np.hypot(z[0], z[1])
    inside = r < ac.R + ac.H_ATM
    k_out = np.argmax(inside) + np.argmax(~inside[np.argmax(inside):])
    k_re = k_out + np.argmax(inside[k_out:])
    k_apo = k_out + np.argmax(r[k_out:k_re])
    print(f'5) beta = {beta:.5f} deg ({nit} iterations): simulated apoapsis {(r[k_apo]-ac.R)/1e3:.2f} km at t = {t[k_apo]:.0f} s')
