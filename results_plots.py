"""Figure 4 for the report: (a) the first atmospheric pass and (b) apoapsis altitude against beta.
Uses the functions in aerocapture.py, so the results match the main script."""
import os
import numpy as np
import matplotlib.pyplot as plt
import aerocapture as ac
from Titan_atm import atmospheric_profile

_here = os.path.dirname(os.path.abspath(__file__))
G0 = 9.81   # m/s^2, used only to express deceleration in g

if __name__ == '__main__':
    # ---- shooting method, as in aerocapture.py ----
    beta, nit = ac.secant(ac.apoapsis_error, 4.88, 4.89)
    print(f'beta = {beta:.5f} deg after {nit} iterations')

    # ---- (a) first atmospheric pass ----
    t, z = ac.first_pass(beta)
    r = np.hypot(z[0], z[1])
    h = r - ac.R
    v = np.hypot(z[2], z[3])
    inside = h < ac.H_ATM
    t_in = t[np.argmax(inside)]
    rho = atmospheric_profile(h)
    decel = rho * ac.CD * ac.A * v**2 / (2 * ac.m)      # drag deceleration, m/s^2
    k = np.argmax(decel)
    print(f'first pass: {t_in:.0f} s to {t[-1]:.0f} s, min alt {h.min()/1e3:.1f} km, '
          f'speed {v[np.argmax(inside)]:.0f} -> {v[-1]:.0f} m/s, '
          f'peak decel {decel[k]:.1f} m/s^2 ({decel[k]/G0:.2f} g) at {h[k]/1e3:.1f} km')

    # ---- (b) apoapsis altitude against beta (crash, capture or escape on the first pass) ----
    betas = np.round(np.arange(4.80, 4.9601, 0.0025), 4)
    apo, outcome = [], []
    for b in betas:
        tb, zb = ac.first_pass(b)
        if np.hypot(zb[0, -1], zb[1, -1]) <= ac.R + 1.0:
            apo.append(np.nan); outcome.append('crash')
            continue
        eps, a, e, ra = ac.orbital_elements(zb[:, -1])
        if eps >= 0:
            apo.append(np.nan); outcome.append('escape')
        else:
            apo.append((ra - ac.R) / 1e3); outcome.append('capture')
    apo = np.array(apo); outcome = np.array(outcome)
    cap = betas[outcome == 'capture']
    print(f'capture for beta = {cap.min():.4f} to {cap.max():.4f} deg (step 0.0025 deg)')

    # ---- plot ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    tp = t[inside] - t_in
    l1, = ax1.plot(tp, v[inside] / 1e3, 'b', label='Speed')
    ax1.set_xlabel('Time after entry, s'); ax1.set_ylabel('Speed, km/s')
    ax1b = ax1.twinx()
    l2, = ax1b.plot(tp, decel[inside] / G0, 'r--', label='Deceleration')
    ax1b.set_ylabel('Drag deceleration, g')
    ax1.grid(alpha=0.3)
    ax1.legend(handles=[l1, l2], loc='center right', fontsize=8)
    ax1.set_title('(a)', fontsize=10)

    ax2.semilogy(cap, apo[outcome == 'capture'], 'b.-', label='Captured')
    ax2.axhline(ac.H_TARGET / 1e3, color='k', ls=':', lw=1, label='Target (9,000 km)')
    ax2.plot(beta, ac.H_TARGET / 1e3, 'ro', label=f'β = {beta:.5f}°')
    edge_lo = (betas[outcome == 'crash'].max() + cap.min()) / 2
    edge_hi = (cap.max() + betas[outcome == 'escape'].min()) / 2
    ax2.axvspan(betas[0], edge_lo, color='grey', alpha=0.25, label='Crash')
    ax2.axvspan(edge_hi, betas[-1], color='orange', alpha=0.25, label='Escape')
    ax2.set_xlim(betas[0], betas[-1])
    ax2.set_xlabel('Approach angle β, deg'); ax2.set_ylabel('Apoapsis altitude, km')
    ax2.grid(alpha=0.3, which='both')
    ax2.legend(fontsize=7, loc='upper left')
    ax2.set_title('(b)', fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(_here, 'figure4.png'), dpi=300)
    plt.show()
