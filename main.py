"""
Aerocapture at Titan: choose which effects to include, solve for the entry angle beta that gives a 9,000 km
apoapsis, then continue the trajectory (no burn) to the surface-impact point.

Run it with no arguments to be asked what to include:        python main.py
or pick the options directly, in any combination:
    python main.py                                  (answer the prompts)
    python main.py --drag                           (Knudsen drag-coefficient model)
    python main.py --lift 0.2                       (lift, L/D = 0.2; negative = lift-down)
    python main.py --3d --psi 2                     (3-D, velocity tilted 2 deg out of the equatorial plane)
    python main.py --rotation                       (Titan's rotation and co-rotating atmosphere)
    python main.py --drag --lift 0.2 --3d --psi 2   (all of them)
    add --noplot to skip the figure window.
With no option at all (answer 'n' to every prompt) you get the baseline: constant Cd = 1.2, no lift, 2-D, no rotation.
"""
import argparse
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import aerocapture_rot3d as m
import switchboard as sb

R = 2574e3                 # Titan radius, m
H_TARGET = 9000e3          # target apoapsis altitude, m


def ask_yes_no(prompt, default=False):
    suffix = ' [Y/n]: ' if default else ' [y/N]: '
    while True:
        ans = input(prompt + suffix).strip().lower()
        if ans == '':
            return default
        if ans in ('y', 'yes'):
            return True
        if ans in ('n', 'no'):
            return False
        print('  please answer y or n')


def ask_float(prompt, default):
    while True:
        ans = input(f'{prompt} [default {default}]: ').strip()
        if ans == '':
            return default
        try:
            return float(ans)
        except ValueError:
            print('  please enter a number')


def get_settings():
    p = argparse.ArgumentParser(description='Aerocapture at Titan', formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument('--drag', action='store_true', help='use the Knudsen drag-coefficient model Cd(Kn)')
    p.add_argument('--lift', type=float, default=0.0, metavar='LD', help='lift-to-drag ratio (0 = no lift, <0 = lift-down)')
    p.add_argument('--3d', dest='use_3d', action='store_true', help='use the 3-D model')
    p.add_argument('--psi', type=float, default=2.0, help='3-D only: out-of-plane velocity angle, deg (default 2)')
    p.add_argument('--rotation', action='store_true', help="include Titan's rotation")
    p.add_argument('--noplot', action='store_true', help='do not open the figure window')
    p.add_argument('--bstart', type=float, default=0.5, help='lowest entry angle of the search, deg (default 0.5)')
    args = p.parse_args()
    if len(sys.argv) == 1:                                   # no options given: ask
        print('Choose what to include (the answer to every question can be no):\n')
        args.drag = ask_yes_no('Knudsen drag-coefficient model (otherwise constant Cd = 1.2)?')
        if ask_yes_no('Lift?'):
            args.lift = ask_float('  lift-to-drag ratio L/D (negative = lift-down)', 0.2)
        args.use_3d = ask_yes_no('3-D model (otherwise 2-D equatorial)?')
        if args.use_3d:
            args.psi = ask_float('  out-of-plane velocity angle psi in degrees', 2.0)
        args.rotation = ask_yes_no("Titan's rotation?")
        print()
    return args


def describe(a):
    parts = ['Cd(Kn) model' if a.drag else 'constant Cd = 1.2',
             f'lift L/D = {a.lift:g}' if a.lift != 0 else 'no lift',
             f'3-D (psi = {a.psi:g} deg)' if a.use_3d else '2-D',
             'rotation' if a.rotation else 'no rotation']
    return ', '.join(parts)


def tag(a):
    t = []
    if a.drag: t.append('drag')
    if a.lift != 0: t.append(f'lift{a.lift:g}')
    if a.use_3d: t.append(f'3d_psi{a.psi:g}')
    if a.rotation: t.append('rot')
    return '_'.join(t) if t else 'baseline'


def make_figure(sim, a, beta, z, ti, zi, k_apo, filename, show):
    th = np.linspace(0, 2 * np.pi, 400)
    Ha = sim.body.atmosphere_height
    if a.use_3d:
        fig = plt.figure(figsize=(13, 6))
        ax = fig.add_subplot(1, 2, 1)
    else:
        fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(z[0] / 1e3, z[1] / 1e3, 'b', label='Trajectory')
    ax.plot(R * np.cos(th) / 1e3, R * np.sin(th) / 1e3, 'k', label='Titan surface')
    ax.plot((R + Ha) * np.cos(th) / 1e3, (R + Ha) * np.sin(th) / 1e3, 'c--', lw=0.8,
            label=f'{Ha/1e3:,.0f} km drag cut-off')
    ax.plot(z[0, k_apo] / 1e3, z[1, k_apo] / 1e3, 'ro', label='Apoapsis')
    ax.plot(zi[0] / 1e3, zi[1] / 1e3, 'm*', ms=12, label='Impact')
    ax.set_aspect('equal'); 
    ax.grid(alpha=0.3)
    ax.set_xlabel('x, km'); 
    ax.set_ylabel('y, km'); 
    ax.legend(loc='best', fontsize=8)
    if a.use_3d:
        ax.set_title('x-y projection', fontsize=10)
    if a.use_3d:
        ax3 = fig.add_subplot(1, 2, 2, projection='3d')
        u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
        ax3.plot_wireframe(R * np.cos(u) * np.sin(v) / 1e3, R * np.sin(u) * np.sin(v) / 1e3, R * np.cos(v) / 1e3,
                           color='gray', lw=0.3)
        ax3.plot(z[0] / 1e3, z[1] / 1e3, z[2] / 1e3, 'b')
        ax3.scatter(z[0, k_apo] / 1e3, z[1, k_apo] / 1e3, z[2, k_apo] / 1e3, c='r', s=40)
        ax3.scatter(zi[0] / 1e3, zi[1] / 1e3, zi[2] / 1e3, c='m', marker='*', s=150)
        lo = [z[i].min() / 1e3 for i in range(3)]
        hi = [z[i].max() / 1e3 for i in range(3)]
        c = [(l + h) / 2 for l, h in zip(lo, hi)]
        half = max(h - l for l, h in zip(lo, hi)) / 2
        ax3.set_xlim(c[0] - half, c[0] + half); ax3.set_ylim(c[1] - half, c[1] + half); ax3.set_zlim(c[2] - half, c[2] + half)
        ax3.set_box_aspect((1, 1, 1))
        ax3.set_xlabel('x (km)'); ax3.set_ylabel('y (km)'); ax3.set_zlabel('z (km)')
        ax3.set_title('3-D view', fontsize=10)
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print(f'figure saved as {filename}')
    if show:
        plt.show()


def main():
    a = get_settings()
    t0 = time.time()
    print('Settings:', describe(a))
    sim = sb.make_sim(drag_model=a.drag, LD=a.lift, rotation=a.rotation, use_3d=a.use_3d, psi=a.psi)
    mu = sim.body.MU

    # ---- solve for the entry angle (secant method, with a bracketing scan) ----
    print('solving for the entry angle ...', flush=True)
    try:
        baseline = not (a.drag or a.lift or a.use_3d or a.rotation)
        if baseline:
            beta, nit = m.find_beta_scan(sim, h_target=H_TARGET)     # Section 3.4 method
        else:
            beta, nit = m.find_beta(sim, h_target=H_TARGET, b_start=a.bstart)
    except RuntimeError as err:
        print(f'\nNo entry angle found: {err}')
        print('Try a different --bstart, or a smaller lift / tilt: this combination may have no capture window.')
        sys.exit(1)
    print(f'\nbeta = {beta:.6f} deg ({nit} secant iterations)')

    # ---- orbit after the first atmospheric pass, and the circularisation burn ----
    tp, zp = sim.first_pass(beta)
    eps, sma, ecc, r_apo_el = sim.orbital_elements(zp[:, -1])
    r_peri = sma * (1 - ecc)
    v_apo = np.sqrt(2 * mu / r_apo_el - mu / sma)
    dv = np.sqrt(mu / r_apo_el) - v_apo
    print(f'orbit after the pass: a = {sma/1e3:.0f} km, e = {ecc:.4f}, periapsis altitude = {(r_peri-R)/1e3:.1f} km')
    print(f'circularisation burn at apoapsis (no-burn run below): dv = {dv:.1f} m/s')

    # ---- full no-burn trajectory ----
    t, z, ti, zi = sim.full_trajectory(beta)
    k = sim.apoapsis_index(z)
    r_apo = sim.dist(z)[k]
    lat, lon = sim.surface_coordinates(zi, ti)
    n = len(zi) // 2
    pos = ', '.join(f'{c/1e3:.2f}' for c in zi[:n])
    apo_pos = ', '.join(f'{c/1e3:.1f}' for c in z[:n, k])
    print(f'\napoapsis: altitude = {(r_apo-R)/1e3:.2f} km at t = {t[k]:.0f} s, position ({apo_pos}) km')
    print(f'impact:   t = {ti:.1f} s, position (inertial, Titan-centred) = ({pos}) km, '
          f'|r| - R = {sim.dist(zi) - R:.2f} m')
    print(f'          on the rotating surface: latitude = {lat:.2f} deg, longitude = {lon:.2f} deg')
    print(f'run time {time.time()-t0:.0f} s')

    make_figure(sim, a, beta, z, ti, zi, k, f'trajectory_{tag(a)}.png', show=not a.noplot)


if __name__ == '__main__':
    main()
