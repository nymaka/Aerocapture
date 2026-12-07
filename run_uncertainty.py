"""
Runs the whole uncertainty / safe-operating-window extension and writes the results to uncertainty_results.txt
plus the figures:
    safe_window_map.png, unc_outcomes.png, unc_apoapsis_hist.png, unc_aim_sweep.png, unc_dv_curves.png

    python run_uncertainty.py            full run (slow: roughly 10 to 20 minutes)
    python run_uncertainty.py --quick    small sample sizes, to check that everything works first

NOTE: written but not yet run. The fast model it relies on (uncertainty.py) was verified against the class model.
"""
import sys
import time
import numpy as np
import uncertainty as u
import uncertainty_studies as s

QUICK = '--quick' in sys.argv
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

LOG = open('uncertainty_results.txt', 'w')


def log(*args):
    text = ' '.join(str(a) for a in args)
    print(text, flush=True)
    LOG.write(text + '\n')
    LOG.flush()


def main():
    t0 = time.time()
    log(f'Uncertainty study ({"QUICK" if QUICK else "full"} run); nominal entry angle = {s.BETA_NOM} deg; '
        f'on-target tolerance = +/-{s.TOL_ALT/1e3:.0f} km (assumed)\n')

    # ---- 0. the fast model must agree with the class-based model ----
    u.verify_fast_model()

    # ---- 1. corridor against the drag scale factor ----
    log('\n1. CORRIDOR AGAINST THE DRAG SCALE FACTOR k')
    rows = s.corridor_map(np.round(np.arange(0.70, 1.301, 0.05), 3))
    log('     k | crash edge | beta(8000) | beta(9000) | beta(10000) | escape edge | window')
    for r in rows:
        log(f'  {r["k"]:5.2f} | {r["crash"]:10.5f} | {r["lo"]:10.5f} | {r["target"]:10.5f} | {r["hi"]:11.5f} | '
            f'{r["escape"]:11.5f} | {r["escape"]-r["crash"]:.4f}')
    s.plot_corridor_map(rows, 'safe_window_map.png')
    log(f'  [{time.time()-t0:.0f} s]  figure: safe_window_map.png')

    # ---- 2. largest drag error a fixed entry angle can absorb ----
    log('\n2. LARGEST rho*Cd ERROR A FIXED ENTRY ANGLE CAN ABSORB (+/- %)')
    log('  entry-angle error | bound orbit only | apoapsis on target')
    for eps in (0.0, 0.001, 0.002):
        d_cap = s.max_drag_error(eps, 'capture')
        d_tgt = s.max_drag_error(eps, 'target')
        log(f'   +/- {eps:.3f} deg    |   +/- {100*d_cap:5.1f} %     |   +/- {100*d_tgt:5.2f} %')
        log(f'   [{time.time()-t0:.0f} s]')

    # ---- 3. Monte Carlo at the nominal entry angle ----
    log('\n3. MONTE CARLO (unguided entry at the nominal angle)')
    results = {}
    for name, (sk, sb, su) in SCENARIOS.items():
        k, eps, dU = s.sample_inputs(N_MC, sk, sb, su, seed=1)
        code, ra, dv, on = s.evaluate(s.BETA_NOM, k, eps, dU)
        results[name] = dict(code=code, ra=ra, dv=dv, on=on)
        log(f'  scenario {name}: sigma_k = {100*sk:.0f} %, sigma_beta = {sb} deg, sigma_U = {su} m/s')
        for line in s.summarise(name, code, ra, dv, on):
            log('  ' + line)
        log(f'  [{time.time()-t0:.0f} s]')
    s.plot_outcomes(results, 'unc_outcomes.png')
    name_hist = 'C: 10 % drag'
    s.plot_apoapsis_hist(results[name_hist], f'Scenario {name_hist}', 'unc_apoapsis_hist.png')
    s.plot_dv_curves(results, 'unc_dv_curves.png')
    log('  figures: unc_outcomes.png, unc_apoapsis_hist.png, unc_dv_curves.png')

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
    log('\n5. EFFECT OF SHIFTING THE AIM POINT')
    sweeps = {}
    for name in ('B: 5 % drag', 'C: 10 % drag'):
        sk, sb, su = SCENARIOS[name]
        sweeps[name] = s.aim_sweep(OFFSETS, sk, sb, su, N_AIM, seed=2)
        log(f'  scenario {name}: offset (deg) | P(on target) | P(bound) | P(crash) | P(escape)')
        for r in sweeps[name]:
            log(f'      {r["offset"]:+.3f}      |   {100*r["on_target"]:5.1f} %   |  {100*r["bound"]:5.1f} % | '
                f'{100*r["crash"]:5.1f} % | {100*r["escape"]:5.1f} %')
        best_t = max(sweeps[name], key=lambda r: r['on_target'])
        best_b = max(sweeps[name], key=lambda r: r['bound'])
        log(f'  best offset for P(on target): {best_t["offset"]:+.3f} deg ({100*best_t["on_target"]:.1f} %); '
            f'for P(bound): {best_b["offset"]:+.3f} deg ({100*best_b["bound"]:.1f} %)   [{time.time()-t0:.0f} s]')
    s.plot_aim_sweep(sweeps, 'unc_aim_sweep.png')
    log('  figure: unc_aim_sweep.png')

    log(f'\nfinished in {time.time()-t0:.0f} s')
    LOG.close()


if __name__ == '__main__':
    main()
