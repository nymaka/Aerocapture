"""Results and verification for the report (Sections 3.5 and 4).

Prints every number quoted in Sections 3.5 and 4 of the report and redraws Figure 4.
It only uses the classes and functions in aerocapture.py, so the numbers come from
the same model as the main script.

Run with:  python results.py      (takes about 10 minutes)
"""
import numpy as np
import matplotlib.pyplot as plt
import aerocapture as ac

G0 = 9.81          # m/s^2, used only to express deceleration in Earth g
H_TARGET = 9000e3  # target apoapsis altitude, m


def outcome(sim, beta):
    """Classify the first pass for one beta.
    Returns ('crash', None), ('escape', None) or ('capture', apoapsis altitude in km)."""
    t, z = sim.first_pass(beta)
    z_end = z[:, -1]
    if np.hypot(z_end[0], z_end[1]) <= sim.body.radius + 1:
        return 'crash', None
    eps, a, e, r_apo = sim.orbital_elements(z_end)
    if eps >= 0:
        return 'escape', None
    return 'capture', (r_apo - sim.body.radius) / 1e3


def secant_history(sim, b0, b1, dt_fine=0.1):
    """Run the secant method of aerocapture.py from b0 and b1 and record every beta it tries.
    Returns the final beta, the number of iterations and the list of betas tried."""
    tried = []

    def f(b):
        tried.append(b)
        return sim.apoapsis_error(b, H_TARGET, dt_fine)

    beta, nit = ac.secant(f, b0, b1)
    return beta, nit, tried


def one_orbit_error(sim, z0, period, dt, method):
    """Integrate one drag-free orbit from z0 with a fixed time step.
    Returns the distance (m) between the final and starting positions."""
    def f(t, z):
        return sim.state_deriv(t, z, drag=False)
    n = int(round(period / dt))
    dt = period / n                                  # so that n steps end exactly at one period
    t, z = ac.solve_ivp(f, 0, period - dt / 2, dt, z0, method=method)
    return np.hypot(z[0, -1] - z0[0], z[1, -1] - z0[1])


sim, titan = ac.build_default_simulation()           # baseline: constant Cd = 1.2, no lift
R = titan.radius
MU = titan.MU

# ------------------------------------------------------------------------------------------
print('--- Required approach angle (Section 3.4 and Table 2) ---')
beta, nit = ac.find_beta(sim, H_TARGET)
print(f'beta = {beta:.5f} deg after {nit} secant iterations')

# the two starting guesses are the scan values either side of beta (0.01 deg apart)
b_low = 4.0 + 0.01 * np.floor((beta - 4.0) / 0.01)
beta_s, nit_s, tried = secant_history(sim, b_low, b_low + 0.01)
changes = np.abs(np.diff(tried[1:] + [beta_s]))
print(f'starting guesses {b_low:.2f} and {b_low + 0.01:.2f} deg')
print('change in beta at each iteration (deg):', ', '.join(f'{c:.1e}' for c in changes))

# ------------------------------------------------------------------------------------------
print('\n--- Verification (Section 3.5) ---')
t1, z1 = sim.first_pass(beta)
z_exit = z1[:, -1]
eps, a, e, r_apo = sim.orbital_elements(z_exit)
period = 2 * np.pi * np.sqrt(a**3 / MU)

# 1. conservation without drag, one orbit at dt = 5 s
t, z = ac.solve_ivp(lambda t, z: sim.state_deriv(t, z, drag=False), 0, period, 5.0, z_exit)
r = np.hypot(z[0], z[1])
energy = 0.5 * (z[2]**2 + z[3]**2) - MU / r
ang_mom = z[0] * z[3] - z[1] * z[2]
print(f'conservation: relative change in energy = {(energy.max() - energy.min()) / abs(energy[0]):.1e}, '
      f'in angular momentum = {(ang_mom.max() - ang_mom.min()) / abs(ang_mom[0]):.1e}')

# 2. order of accuracy, RK4 against Euler
for method, steps in [('RK', [40, 20, 10, 5]), ('Euler', [10, 5, 2.5, 1.25, 0.625])]:
    errors = [one_orbit_error(sim, z_exit, period, dt, method) for dt in steps]
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    print(f'{method:5s}: dt = {steps} s, error = ' + ', '.join(f'{err/1e3:.2e}' for err in errors) + ' km')
    print(f'       error ratio when dt is halved: ' + ', '.join(f'{q:.1f}' for q in ratios))

# 3. time step inside the atmosphere
for dt_fine in [5.0, 1.0, 0.4, 0.1, 0.05]:
    b_dt, _, _ = secant_history(sim, b_low, b_low + 0.01, dt_fine)
    print(f'dt = {dt_fine:4} s inside the atmosphere: beta = {b_dt:.9f} deg, '
          f'change from dt = 0.1 s = {abs(b_dt - beta):.1e} deg')

# 4. apoapsis cross-check
t, z, ti, zi = sim.full_trajectory(beta)
k_apo = sim.apoapsis_index(z)
h_apo = (np.hypot(z[0, k_apo], z[1, k_apo]) - R) / 1e3
print(f'apoapsis: predicted {(r_apo - R)/1e3:.2f} km, simulated {h_apo:.2f} km at t = {t[k_apo]:.0f} s, '
      f'difference {(9000 - h_apo)*1e3:.0f} m ({(9000 - h_apo)/9000*100:.4f} %)')

# ------------------------------------------------------------------------------------------
print('\n--- First atmospheric pass (Section 4.2) ---')
r1 = np.hypot(z1[0], z1[1])
h1 = r1 - R
U1 = np.hypot(z1[2], z1[3])
inside = titan.in_atmosphere(r1)
k_in = np.argmax(inside)
decel = sim.ship.cd * sim.ship.area / (2 * sim.ship.mass) * titan.atmosphere.density(h1) * U1**2
k_peak = np.argmax(decel)
loss = U1[k_in] - U1[-1]
k10 = np.argmax(U1[k_in] - U1 >= 0.1 * loss)        # 10% and 90% of the speed loss
k90 = np.argmax(U1[k_in] - U1 >= 0.9 * loss)
print(f'pass from t = {t1[k_in]:.0f} s to {t1[-1]:.0f} s, lasting {t1[-1] - t1[k_in]:.0f} s')
print(f'lowest altitude {h1.min()/1e3:.1f} km')
print(f'speed: {U1[k_in]/1e3:.2f} km/s at entry, max {U1.max()/1e3:.2f} km/s, '
      f'{U1[-1]/1e3:.2f} km/s at exit, loss {loss/U1[k_in]*100:.0f} %')
print(f'80 % of the speed loss happens within {t1[k90] - t1[k10]:.0f} s')
print(f'peak deceleration {decel[k_peak]:.1f} m/s^2 ({decel[k_peak]/G0:.1f} g) at {h1[k_peak]/1e3:.1f} km')

# ------------------------------------------------------------------------------------------
print('\n--- Sensitivity and capture range (Section 4.3), takes a few minutes ---')
betas = np.arange(4.80, 4.9601, 0.0025)
results = [outcome(sim, b) for b in betas]
kinds = np.array([res[0] for res in results])
captured = kinds == 'capture'
h_cap = np.array([res[1] for res in results if res[0] == 'capture'])
print(f'captured for beta = {betas[captured][0]:.4f} to {betas[captured][-1]:.4f} deg '
      f'(sampled every 0.0025 deg)')
print(f'apoapsis across the range: {h_cap[0]:.0f} km to {h_cap[-1]:.0f} km')
for d in [-0.001, -0.0001, 0.0001, 0.001]:
    print(f'beta {d:+.4f} deg: apoapsis {outcome(sim, beta + d)[1]:.0f} km')

# ------------------------------------------------------------------------------------------
print('\n--- Orbit decay and impact (Section 4.4) ---')
r = np.hypot(z[0], z[1])
U = np.hypot(z[2], z[3])
inside = titan.in_atmosphere(r)
k_back = k_apo + np.argmax(inside[k_apo:])           # first step back inside after the apoapsis
k_slow = k_back + np.argmax(U[k_back:] < 300)
v_apo = np.sqrt(MU * (2 / r_apo - 1 / a))
print(f'periapsis altitude after the first pass {(a * (1 - e) - R)/1e3:.1f} km')
print(f'orbital period {period/3600:.1f} h, re-entry at t = {t[k_back]:.0f} s')
print(f'speed below 300 m/s at t = {t[k_slow]:.0f} s ({(t[k_slow] - t[k_back])/60:.0f} min after re-entry), '
      f'altitude {(r[k_slow] - R)/1e3:.0f} km')
print(f'impact at t = {ti:.0f} s ({ti/3600:.1f} h), (x, y) = ({zi[0]/1e3:.2f}, {zi[1]/1e3:.2f}) km, '
      f'speed {np.hypot(zi[2], zi[3]):.1f} m/s')
print(f'burn at apoapsis for a circular orbit: {np.sqrt(MU / r_apo) - v_apo:.1f} m/s')

# ------------------------------------------------------------------------------------------
print('\n--- Effect of a 10 % error in Cd (Section 4.5), takes a few minutes ---')
for scale in [0.9, 1.1]:
    sim_cd, _ = ac.build_default_simulation()
    sim_cd.ship.cd = 1.2 * scale
    kind, h = outcome(sim_cd, beta)
    beta_cd, _ = ac.find_beta(sim_cd, H_TARGET, b_start=4.7)
    flown = kind if h is None else f'apoapsis {h:.0f} km'
    print(f'Cd = {sim_cd.ship.cd:.2f}: original beta gives {flown}, required beta = {beta_cd:.5f} deg '
          f'(change {beta_cd - beta:+.4f} deg)')

# ------------------------------------------------------------------------------------------
# Figure 4
plt.rcParams.update({'font.size': 10})
fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(10, 4))

time_after_entry = t1[k_in:] - t1[k_in]
ax1.plot(time_after_entry, U1[k_in:] / 1e3, 'b-', label='Speed')
ax1.set_xlabel('Time after entry (s)')
ax1.set_ylabel('Speed (km/s)')
ax1.grid(alpha=0.3)
ax2 = ax1.twinx()
ax2.plot(time_after_entry, decel[k_in:] / G0, 'r--', label='Deceleration')
ax2.set_ylabel('Drag deceleration (g)')
lines = ax1.get_lines() + ax2.get_lines()
ax1.legend(lines, [line.get_label() for line in lines], loc='center right')
ax1.set_title('(a)')

ax3.semilogy(betas[captured], h_cap, 'b.-', label='Captured')
ax3.axhline(9000, color='k', ls=':', lw=1, label='Target (9,000 km)')
ax3.plot(beta, 9000, 'ro', label=f'$\\beta$ = {beta:.5f}°')
edge_low = (betas[captured][0] + betas[~captured & (betas < beta)][-1]) / 2
edge_high = (betas[captured][-1] + betas[~captured & (betas > beta)][0]) / 2
ax3.axvspan(betas[0], edge_low, color='grey', alpha=0.3, label='Crash')
ax3.axvspan(edge_high, betas[-1], color='orange', alpha=0.3, label='Escape')
ax3.set_xlim(betas[0], betas[-1])
ax3.set_xlabel('Approach angle $\\beta$ (deg)')
ax3.set_ylabel('Apoapsis altitude (km)')
ax3.grid(alpha=0.3, which='both')
ax3.legend(loc='upper left')
ax3.set_title('(b)')

fig.tight_layout()
fig.savefig('figure4.png', dpi=300)
print('\nFigure 4 saved as figure4.png')
plt.show()
