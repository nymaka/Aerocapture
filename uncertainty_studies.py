"""
Studies built on uncertainty.py: safe operating window, tolerable drag error, Monte Carlo and aim-point choice.

Uncertain inputs (all assumed distributions, to be justified in the report):
    k     : scale factor on rho*Cd (drag depends only on the product, so density and Cd uncertainty are one
            parameter). Sampled lognormally: ln k ~ N(0, sigma_k^2).
    eps   : entry-angle delivery error, deg ~ N(0, sigma_beta^2).
    dU    : entry-speed error, m/s ~ N(0, sigma_U^2).

Outcome of a run:  crash | escape | captured with the apoapsis beyond the Hill-sphere limit (not a usable capture:
Saturn's gravity, which is not modelled, would dominate) | captured with the apoapsis inside the atmosphere layer |
captured (usable). A usable capture is 'on target' if its apoapsis is within TOL_ALT of the 9,000 km target.

Version 2: adds the apoapsis limit (outcome class HIGH).
"""
import math
import numpy as np
import matplotlib.pyplot as plt
import uncertainty as u

TOL_ALT = 1000e3                    # assumed apoapsis tolerance for 'on target', m
BETA_NOM = 4.883943                 # nominal design entry angle, deg (baseline solution of the main model)
DV_BUDGETS = (350, 400, 500, 700)   # recovery delta-v reserves to test, m/s (nominal circularisation: about 330 m/s)

# Hill sphere of Titan around Saturn. The two inputs below are from memory: LOOK THEM UP AND CITE A SOURCE.
SATURN_MASS = 5.6834e26             # kg
TITAN_ORBIT_RADIUS = 1.22187e9      # m, semi-major axis of Titan's orbit around Saturn
HILL_RADIUS = TITAN_ORBIT_RADIUS * (1.3452e23 / (3 * SATURN_MASS)) ** (1 / 3)   # m, measured from Titan's centre
APO_LIMIT_ALT = HILL_RADIUS - u.R   # apoapsis altitude above which an orbit is not counted as a capture, m

# Outcome codes. 'bound' means LOW or USABLE (code >= LOW), so HIGH sits below LOW on purpose.
CRASH, ESCAPE, HIGH, LOW, USABLE = 0, 1, 2, 3, 4


# ======================= 1. Corridor against the drag scale factor =======================
def corridor_map(ks, tol_alt=TOL_ALT):
    """For each k: crash edge, escape edge and the entry angles giving target - tol, target and target + tol."""
    rows = []
    for k in ks:
        w = u.window(float(k), 0.0, tol_alt)
        rows.append(dict(k=float(k), **w))
    return rows


def plot_corridor_map(rows, filename):
    K = np.array([r['k'] for r in rows])
    col = lambda name: [r[name] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.fill_between(K, col('crash'), col('escape'), color='#cfe8ff', label='capture (bound orbit)')
    ax.fill_between(K, col('lo'), col('hi'), color='#7fc97f',
                    label=f'apoapsis 9,000 +/- {TOL_ALT/1e3:.0f} km (assumed tolerance)')
    ax.plot(K, col('target'), 'k-', lw=1.2, label='apoapsis = 9,000 km')
    ax.plot(K, col('crash'), 'r-', lw=1, label='crash edge')
    ax.plot(K, col('escape'), 'm-', lw=1, label='escape edge')
    ax.plot(1.0, BETA_NOM, 'ko', ms=7)
    ax.annotate('nominal design point', (1.0, BETA_NOM), textcoords='offset points', xytext=(15, -35), fontsize=9,
                arrowprops=dict(arrowstyle='->'))
    ax.text(0.75, 0.10, 'crash', transform=ax.transAxes, color='r')
    ax.text(0.10, 0.88, 'escape', transform=ax.transAxes, color='m')
    ax.set_xlabel('drag scale factor k  (rho * Cd relative to nominal)')
    ax.set_ylabel('entry angle beta, deg')
    ax.set_title('Safe operating window against drag uncertainty')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(0.0, 0.84))
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ======================= 2. Largest drag error a fixed entry angle can absorb =======================
def _margin(delta, eps_beta, criterion, tol_alt, apo_limit):
    """Entry-angle width (deg) left over after a drag error of +/- delta and an entry-angle error of +/- eps_beta.
    margin >= 0 means a single fixed entry angle exists that works for every case in those ranges.
    Worst cases: the crash edge and the on-target lower edge are highest at k = 1 + delta (more drag);
    the upper edges (apoapsis limit, or target + tol) are lowest at k = 1 - delta (less drag)."""
    k_hi, k_lo = 1 + delta, 1 - delta
    bc_hi = u.crash_edge(k_hi, tol=1e-7)
    bc_lo = u.crash_edge(k_lo, tol=1e-7)
    be_lo = u.escape_edge(bc_lo, k_lo, tol=1e-7)
    if criterion == 'capture':
        # a bound orbit now also needs the apoapsis to stay below the Hill-sphere limit
        upper = u.beta_for_apoapsis(apo_limit, bc_lo, be_lo, k_lo, tol=1e-7)
        return (upper - bc_hi) - 2 * eps_beta
    be_hi = u.escape_edge(bc_hi, k_hi, tol=1e-7)
    lower = u.beta_for_apoapsis(u.H_TARGET - tol_alt, bc_hi, be_hi, k_hi, tol=1e-7)   # on-target edge at k = 1 + delta
    upper = u.beta_for_apoapsis(u.H_TARGET + tol_alt, bc_lo, be_lo, k_lo, tol=1e-7)   # on-target edge at k = 1 - delta
    return (upper - lower) - 2 * eps_beta


def max_drag_error(eps_beta, criterion='capture', tol_alt=TOL_ALT, delta_max=0.6, iterations=14, apo_limit=None):
    """Largest fractional error in rho*Cd that a fixed entry angle can tolerate (bisection on delta).
    criterion: 'capture' (bound, below the apoapsis limit, no crash or escape) or
               'target' (apoapsis within tol_alt of 9,000 km)."""
    limit = APO_LIMIT_ALT if apo_limit is None else apo_limit
    if _margin(0.0, eps_beta, criterion, tol_alt, limit) < 0:
        return 0.0                                   # the entry-angle error alone already uses up the window
    lo, hi = 0.0, delta_max
    if _margin(hi, eps_beta, criterion, tol_alt, limit) >= 0:
        return hi                                    # no limit found inside the search range
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _margin(mid, eps_beta, criterion, tol_alt, limit) >= 0 else (lo, mid)
    return lo


# ======================= 3. Monte Carlo =======================
def sample_inputs(n, sigma_k, sigma_beta, sigma_U, seed=1):
    """Draw n independent samples of the uncertain inputs (fixed seed, so runs are reproducible)."""
    rng = np.random.default_rng(seed)
    k = np.exp(sigma_k * rng.standard_normal(n))
    eps = sigma_beta * rng.standard_normal(n)
    dU = sigma_U * rng.standard_normal(n)
    return k, eps, dU


def evaluate(beta_aim, k, eps, dU, tol_alt=TOL_ALT, apo_limit=None):
    """Run the first pass for every sample. Returns outcome code, apoapsis altitude (m), recovery delta-v (m/s)
    and a boolean array 'on target'. Arrays hold nan where a quantity does not exist."""
    limit = APO_LIMIT_ALT if apo_limit is None else apo_limit
    n = len(k)
    code = np.zeros(n, dtype=int)
    ra = np.full(n, np.nan)
    dv = np.full(n, np.nan)
    for i in range(n):
        status, res = u.first_pass(beta_aim + eps[i], k[i], dU[i])
        if status == 'crash':
            code[i] = CRASH
        elif status == 'escape':
            code[i] = ESCAPE
        else:
            ra_alt, rp_alt, v_apo = res
            ra[i] = ra_alt
            if ra_alt > limit:
                code[i] = HIGH                       # beyond the Hill sphere: not a capture (and no delta-v is computed)
            elif ra_alt < u.H_ATM:
                code[i] = LOW                        # apoapsis inside the atmosphere layer: cannot be fixed by a burn there
            else:
                code[i] = USABLE
                dv[i] = u.recovery_dv(ra_alt, v_apo)
    on_target = (code == USABLE) & (np.abs(ra - u.H_TARGET) <= tol_alt)
    return code, ra, dv, on_target


def summarise(name, code, ra, dv, on_target, apo_limit=None):
    """Text summary of one Monte Carlo scenario (probabilities with standard errors sqrt(p(1-p)/N))."""
    limit = APO_LIMIT_ALT if apo_limit is None else apo_limit
    n = len(code)

    def pct(mask):
        p = mask.mean()
        return f'{100*p:6.2f} % +/- {100*math.sqrt(p*(1-p)/n):.2f}'

    lines = [f'{name}  (N = {n}, apoapsis limit {limit/1e3:.0f} km)',
             f'  crash                                {pct(code == CRASH)}',
             f'  escape                               {pct(code == ESCAPE)}',
             f'  captured, apoapsis > {limit/1e3:.0f} km          {pct(code == HIGH)}',
             f'  captured, apoapsis < {u.H_ATM/1e3:.0f} km            {pct(code == LOW)}',
             f'  captured (usable)                    {pct(code == USABLE)}',
             f'  ... and on target (+/-{TOL_ALT/1e3:.0f} km)          {pct(on_target)}']
    usable = code == USABLE
    if usable.any():
        q = np.percentile(ra[usable] / 1e3, [5, 50, 95])
        d = np.percentile(dv[usable], [50, 90, 99])
        lines.append(f'  apoapsis of usable captures, 5/50/95 %: {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} km')
        lines.append(f'  recovery delta-v of usable captures, 50/90/99 %: {d[0]:.0f} / {d[1]:.0f} / {d[2]:.0f} m/s')
    budgets = ', '.join(f'{b} m/s: {100*(usable & (dv <= b)).mean():.1f} %' for b in DV_BUDGETS)
    lines.append(f'  P(usable capture and recovery delta-v <= reserve):  {budgets}')
    return lines


# ======================= 4. Choice of the aim point =======================
def aim_sweep(offsets, sigma_k, sigma_beta, sigma_U, n, seed=2, tol_alt=TOL_ALT, apo_limit=None):
    """Success probabilities as the aimed entry angle is shifted by 'offset' from the nominal design value.
    The same random samples are used for every offset (common random numbers), so the curves are smooth.
    'bound' = captured below the apoapsis limit (LOW or USABLE)."""
    k, eps, dU = sample_inputs(n, sigma_k, sigma_beta, sigma_U, seed)
    rows = []
    for off in offsets:
        code, ra, dv, on = evaluate(BETA_NOM + off, k, eps, dU, tol_alt, apo_limit)
        rows.append(dict(offset=off, n=n, crash=(code == CRASH).mean(), escape=(code == ESCAPE).mean(),
                         high=(code == HIGH).mean(), bound=(code >= LOW).mean(), usable=(code == USABLE).mean(),
                         on_target=on.mean()))
    return rows


# ======================= 5. Independent cross-check of the Monte Carlo =======================
def analytic_capture_probability(beta_aim, sigma_k, apo_limit=None):
    """Fixed entry angle and only k uncertain: the orbit counts as bound exactly when k_low <= k <= k_high, so
    P(bound) = Phi(ln k_high / sigma) - Phi(ln k_low / sigma) for ln k ~ N(0, sigma^2).
    k_low: below it the run escapes or has its apoapsis above the limit. k_high: above it the run crashes.
    Both are found by bisection with the same first-pass model, but the probability itself needs no sampling."""
    limit = APO_LIMIT_ALT if apo_limit is None else apo_limit

    def too_high(k):
        status, res = u.first_pass(beta_aim, k)
        return status == 'escape' or (status == 'capture' and res[0] > limit)

    assert too_high(0.2) and not too_high(1.0) and u.first_pass(beta_aim, 5.0)[0] == 'crash', \
        'bracketing assumption failed: widen the k ranges in analytic_capture_probability'
    lo, hi = 0.2, 1.0                                # too high at lo, acceptable at hi
    while hi - lo > 1e-7:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if too_high(mid) else (lo, mid)
    k_low = hi
    lo, hi = 1.0, 5.0                                # bound at lo, crash at hi
    while hi - lo > 1e-7:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if u.first_pass(beta_aim, mid)[0] != 'crash' else (lo, mid)
    k_high = lo
    phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return phi(math.log(k_high) / sigma_k) - phi(math.log(k_low) / sigma_k), k_low, k_high


# ======================= Figures =======================
def plot_outcomes(results, filename):
    """Stacked bars of the outcome probabilities, one bar per scenario."""
    names = list(results)
    parts = [('crash', lambda c, o: c == CRASH, '#d62728'),
             ('escape', lambda c, o: c == ESCAPE, '#9467bd'),
             ('captured, apoapsis beyond the Hill-sphere limit', lambda c, o: c == HIGH, '#8c564b'),
             ('captured, apoapsis in atmosphere layer', lambda c, o: c == LOW, '#ff7f0e'),
             ('captured, off target', lambda c, o: (c == USABLE) & ~o, '#aec7e8'),
             (f'on target (+/-{TOL_ALT/1e3:.0f} km)', lambda c, o: o, '#2ca02c')]
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(names))
    for label, f, colour in parts:
        vals = np.array([100 * f(results[nm]['code'], results[nm]['on']).mean() for nm in names])
        ax.bar(range(len(names)), vals, bottom=bottom, color=colour, label=label)
        bottom += vals
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([nm.replace(': ', ':\n') for nm in names], fontsize=8)
    ax.set_ylabel('probability, %')
    ax.set_title('Outcome of an unguided entry at the nominal angle')
    ax.legend(fontsize=8, loc='center left', bbox_to_anchor=(1.01, 0.5))      # outside the bars
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_apoapsis_hist(res, title, filename, x_max_km=100000, apo_limit=None):
    """Apoapsis of every captured run, with the on-target band and the Hill-sphere limit marked."""
    limit = APO_LIMIT_ALT if apo_limit is None else apo_limit
    ra = res['ra'][~np.isnan(res['ra'])] / 1e3
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(np.clip(ra, 0, x_max_km), bins=100, range=(0, x_max_km), color='#6baed6')
    ax.axvspan((u.H_TARGET - TOL_ALT) / 1e3, (u.H_TARGET + TOL_ALT) / 1e3, color='#2ca02c', alpha=0.3,
               label='on target')
    ax.axvline(u.H_TARGET / 1e3, color='k', lw=1)
    ax.axvline(limit / 1e3, color='#8c564b', ls='--', label=f'Hill-sphere limit ({limit/1e3:.0f} km)')
    beyond = (ra > x_max_km).sum()
    ax.set_xlabel('apoapsis altitude after the first pass, km')
    ax.set_ylabel('number of runs')
    ax.set_title(f'{title}  ({beyond} runs beyond {x_max_km} km are in the last bin)', fontsize=9)
    ax.legend()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_aim_sweep(sweeps, filename):
    """P(on target) and P(bound) against the aim offset, with binomial standard errors as error bars."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for name, rows in sweeps.items():
        off = [r['offset'] for r in rows]
        for ax, key in zip(axes, ('on_target', 'bound')):
            p = np.array([r[key] for r in rows])
            n = np.array([r['n'] for r in rows])
            se = np.sqrt(p * (1 - p) / n)
            ax.errorbar(off, 100 * p, yerr=100 * se, fmt='o-', capsize=2, label=name)
    axes[0].set_ylabel(f'P(on target, +/-{TOL_ALT/1e3:.0f} km), %')
    axes[1].set_ylabel('P(bound orbit below the apoapsis limit), %')
    for ax in axes:
        ax.set_xlabel('aim offset from the nominal entry angle, deg')
        ax.axvline(0, color='k', lw=0.8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_dv_curves(results, filename):
    x = np.linspace(300, 1500, 241)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in results.items():
        usable = r['code'] == USABLE
        y = [100 * (usable & (r['dv'] <= b)).mean() for b in x]
        ax.plot(x, y, label=name)
    ax.set_xlabel('recovery delta-v reserve, m/s')
    ax.set_ylabel('P(usable capture recoverable within the reserve), % of all runs')
    ax.set_title('Delta-v reserve needed to reach the 9,000 km circular orbit')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
