"""
Runs the uncertainty / safe-operating-window extension (version 2, with the Hill-sphere apoapsis limit) and writes
the results to uncertainty_results_v2.txt plus the figures:
    safe_window_map.png, unc_outcomes.png, unc_apoapsis_hist.png, unc_aim_sweep.png, unc_dv_curves.png

    python run_uncertainty.py                      everything (slow: the version-1 run took about 70 minutes)
    python run_uncertainty.py --quick              small sample sizes, to check that everything works first
Options to rerun only what version 2 changed:
    --skip-map              skip the corridor map (unchanged by the limit)
    --skip-tolerance        skip the 'largest drag error' table (the slowest stage)
    --scenarios=BC          run only these Monte Carlo scenarios (letters A to D; default ABCD)
    --limit-sensitivity     also run scenario C with a limit three times smaller
For example:  python run_uncertainty.py --skip-map --skip-tolerance --scenarios=BC
"""
import sys
import time
import numpy as np
import uncertainty as u
import uncertainty_studies as s

QUICK = '--quick' in sys.argv
SKIP_MAP = '--skip-map' in sys.argv
SKIP_TOLERANCE = '--skip-tolerance' in sys.argv
LIMIT_SENSITIVITY = '--limit-sensitivity' in sys.argv
LETTERS = 'ABCD'
for arg in sys.argv:
    if arg.startswith('--scenarios='):
        LETTERS = arg.split('=', 1)[1].upper()

N_MC = 800 if QUICK else 4000        # Monte Carlo runs per scenario
N_AIM = 150 if QUICK else 600        # runs per aim offset
OFFSETS = np.round(np.arange(-0.04, 0.0401, 0.005), 4)

# ASSUMED scenarios (sigma of k, entry-angle error in deg, entry-speed error in m/s): justify or replace with sourced values
SCENARIOS = {
    'A: 2 % drag, good navigation': (0.02, 0.001, 2.0),
    'B: 5 % drag': (0.05, 0.002, 5.0),
    'C: 10 % drag': (0.10, 0.002, 5.0),
    'D: 20 % drag': (0.20, 0.002, 5.0),
}
ACTIVE = {name: v for name, v in SCENARIOS.items() if name[0] in LETTERS}

LOG = open('uncertainty_results_v2.txt', 'w')


def log(*args):
    text = ' '.join(str(a) for a in args)
    print(text, flush=True)
    LOG.write(text + '\n')
    LOG.flush()


def main():
    t0 = time.time()
    log(f'Uncertainty study v2 ({"QUICK" if QUICK else "full"} run); nominal entry angle = {s.BETA_NOM} deg; '
        f'on-target tolerance = +/-{s.TOL_ALT/1e3:.0f} km (assumed)')
    log(f'Hill radius of Titan = {s.HILL_RADIUS/1e3:.0f} km from its centre -> apoapsis limit = {s.APO_LIMIT_ALT/1e3:.0f} km '
        f'altitude (Saturn mass and Titan orbit radius from memory: check and cite)\n')

    # ---- 0. the fast model must agree with the class-based model ----
    u.verify_fast_model()

    # ---- 1. corridor against the drag scale factor (unchanged by the limit) ----
    if not SKIP_MAP:
        log('\n1. CORRIDOR AGAINST THE DRAG SCALE FACTOR k')
        rows = s.corridor_map(np.round(np.arange(0.70, 1.301, 0.05), 3))
        log('     k | crash edge | beta(8000) | beta(9000) | beta(10000) | escape edge | window')
        for r in rows:
            log(f'  {r["k"]:5.2f} | {r["crash"]:10.5f} | {r["lo"]:10.5f} | {r["target"]:10.5f} | {r["hi"]:11.5f} | '
                f'{r["escape"]:11.5f} | {r["escape"]-r["crash"]:.4f}')
        s.plot_corridor_map(rows, 'safe_window_map.png')
        log(f'  [{time.time()-t0:.0f} s]  figure: safe_window_map.png')

    # ---- 2. largest drag error a fixed entry angle can absorb ----
    if not SKIP_TOLERANCE:
        log('\n2. LARGEST rho*Cd ERROR A FIXED ENTRY ANGLE CAN ABSORB (+/- %)')
        log('  (bound orbit = captured, no crash, no escape, apoapsis below the Hill-sphere limit)')
        log('  entry-angle error | bound orbit only | apoapsis on target')
        for eps in (0.0, 0.001, 0.002):
            d_cap = s.max_drag_error(eps, 'capture')
            d_tgt = s.max_drag_error(eps, 'target')
            log(f'   +/- {eps:.3f} deg    |   +/- {100*d_cap:5.1f} %     |   +/- {100*d_tgt:5.2f} %   [{time.time()-t0:.0f} s]')

    # ---- 3. Monte Carlo at the nominal entry angle ----
    results = {}
    if ACTIVE:
        log('\n3. MONTE CARLO (unguided entry at the nominal angle)')
    for name, (sk, sb, su) in ACTIVE.items():
        k, eps, dU = s.sample_inputs(N_MC, sk, sb, su, seed=1)
        code, ra, dv, on = s.evaluate(s.BETA_NOM, k, eps, dU)
        results[name] = dict(code=code, ra=ra, dv=dv, on=on)
        log(f'  scenario {name}: sigma_k = {100*sk:.0f} %, sigma_beta = {sb} deg, sigma_U = {su} m/s')
        for line in s.summarise(name, code, ra, dv, on):
            log('  ' + line)
        log(f'  [{time.time()-t0:.0f} s]')
    if results:
        s.plot_outcomes(results, 'unc_outcomes.png')
        s.plot_dv_curves(results, 'unc_dv_curves.png')
        log('  figures: unc_outcomes.png, unc_dv_curves.png')
        name_hist = 'C: 10 % drag' if 'C: 10 % drag' in results else list(results)[0]
        s.plot_apoapsis_hist(results[name_hist], f'Scenario {name_hist}', 'unc_apoapsis_hist.png')
        log('  figure: unc_apoapsis_hist.png')

    if LIMIT_SENSITIVITY:
        log('\n3b. SENSITIVITY TO THE APOAPSIS LIMIT (scenario C, limit three times smaller)')
        sk, sb, su = SCENARIOS['C: 10 % drag']
        k, eps, dU = s.sample_inputs(N_MC, sk, sb, su, seed=1)
        small = s.APO_LIMIT_ALT / 3
        code, ra, dv, on = s.evaluate(s.BETA_NOM, k, eps, dU, apo_limit=small)
        for line in s.summarise('C: 10 % drag', code, ra, dv, on, apo_limit=small):
            log('  ' + line)

    # ---- 4. cross-check: Monte Carlo against the analytic probability (only k uncertain) ----
    log('\n4. CROSS-CHECK: ONLY k UNCERTAIN, FIXED NOMINAL ENTRY ANGLE')
    for sk in (0.05, 0.10):
        p_an, k_low, k_high = s.analytic_capture_probability(s.BETA_NOM, sk)
        k, eps, dU = s.sample_inputs(N_MC, sk, 0.0, 0.0, seed=3)
        code, ra, dv, on = s.evaluate(s.BETA_NOM, k, eps, dU)
        p_mc = (code >= s.LOW).mean()
        se = np.sqrt(p_mc * (1 - p_mc) / N_MC)
        z = (p_mc - p_an) / se if se > 0 else float('nan')
        log(f'  sigma_k = {100*sk:.0f} %: bound for k in [{k_low:.4f}, {k_high:.4f}]; analytic P = {100*p_an:.2f} %, '
            f'Monte Carlo P = {100*p_mc:.2f} % +/- {100*se:.2f}  ({z:+.1f} standard errors apart)')
    log('  (the two methods agree if the difference is within about 2 standard errors)')

    # ---- 5. aim-point choice ----
    sweep_names = [n for n in ('B: 5 % drag', 'C: 10 % drag') if n in ACTIVE]
    if sweep_names:
        log('\n5. EFFECT OF SHIFTING THE AIM POINT')
    sweeps = {}
    for name in sweep_names:
        sk, sb, su = SCENARIOS[name]
        sweeps[name] = s.aim_sweep(OFFSETS, sk, sb, su, N_AIM, seed=2)
        log(f'  scenario {name}: offset (deg) | P(on target) | P(bound) | P(crash) | P(escape) | P(above limit)')
        for r in sweeps[name]:
            log(f'      {r["offset"]:+.3f}      |   {100*r["on_target"]:5.1f} %   |  {100*r["bound"]:5.1f} % | '
                f'{100*r["crash"]:5.1f} % | {100*r["escape"]:5.1f} % | {100*r["high"]:5.1f} %')
        best_t = max(sweeps[name], key=lambda r: r['on_target'])
        best_b = max(sweeps[name], key=lambda r: r['bound'])
        log(f'  best offset for P(on target): {best_t["offset"]:+.3f} deg ({100*best_t["on_target"]:.1f} %); '
            f'for P(bound): {best_b["offset"]:+.3f} deg ({100*best_b["bound"]:.1f} %)   [{time.time()-t0:.0f} s]')
    if sweeps:
        s.plot_aim_sweep(sweeps, 'unc_aim_sweep.png')
        log('  figure: unc_aim_sweep.png')

    log(f'\nfinished in {time.time()-t0:.0f} s')
    LOG.close()


if __name__ == '__main__':
    main()
