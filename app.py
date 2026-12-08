import time
import uuid
import threading
import numpy as np
from flask import Flask, render_template, request, jsonify

import aerocapture_rot3d as m
import switchboard as sb

app = Flask(__name__)

R_TITAN = 2574e3  # m
JOBS = {}         # job_id -> {status, progress, message, cancel, result, error}


def build_sim(cfg):
    """Create simulation via switchboard and apply any spacecraft/initial overrides."""
    sim = sb.make_sim(
        drag_model=bool(cfg.get("drag", False)),
        LD=float(cfg.get("lift", 0.0)),
        rotation=bool(cfg.get("rotation", False)),
        use_3d=bool(cfg.get("use_3d", False)),
        psi=float(cfg.get("psi", 2.0)),
    )
    # Apply optional spacecraft / initial-state tweaks from Step 2
    if "mass" in cfg:
        sim.ship.mass = float(cfg["mass"])
    if "area" in cfg:
        sim.ship.area = float(cfg["area"])
    if "x0_km" in cfg:
        sim.x0 = float(cfg["x0_km"]) * 1e3
    if "y0_km" in cfg:
        sim.y0 = float(cfg["y0_km"]) * 1e3
    if "u0" in cfg:
        sim.u0 = float(cfg["u0"])
    return sim


def downsample_trajectory(t, z, k_apo, max_points=1400):
    """Keep Plotly fast while guaranteeing exact apoapsis and final impact points."""
    n_pts = len(t)
    if n_pts <= max_points:
        idx = np.arange(n_pts)
    else:
        idx = np.unique(np.concatenate([
            np.linspace(0, n_pts - 1, max_points, dtype=int),
            np.array([0, int(k_apo), n_pts - 1])
        ]))
    return t[idx], z[:, idx]


def run_single_job(job_id, cfg):
    job = JOBS[job_id]
    t0 = time.time()
    try:
        h_target = float(cfg.get("h_target_km", 9000.0)) * 1e3
        b_start = float(cfg.get("b_start", 0.5))
        use_3d = bool(cfg.get("use_3d", False))

        job.update(progress=10, message="Initialising Titan atmospheric & spacecraft model...")
        sim = build_sim(cfg)
        mu = sim.body.MU

        if job["cancel"]:
            job.update(status="cancelled", message="Cancelled by user.")
            return

        job.update(progress=25, message="Solving for entry angle β (bracketing + secant)...")
        beta, nit = m.find_beta(sim, h_target=h_target, b_start=b_start)

        if job["cancel"]:
            job.update(status="cancelled", message="Cancelled by user.")
            return

        job.update(progress=55, message="Computing post-pass orbital elements & Δv...")
        _, zp = sim.first_pass(beta)
        _, sma, ecc, r_apo_el = sim.orbital_elements(zp[:, -1])
        r_peri = sma * (1.0 - ecc)
        v_apo = np.sqrt(2.0 * mu / r_apo_el - mu / sma)
        dv = np.sqrt(mu / r_apo_el) - v_apo
        inc = float(sim.inclination(zp[:, -1])) if use_3d else 0.0

        job.update(progress=75, message="Integrating full no-burn trajectory to impact...")
        t, z, ti, zi = sim.full_trajectory(beta)
        k_apo = int(sim.apoapsis_index(z))
        r_apo = float(sim.dist(z)[k_apo])
        lat, lon = sim.surface_coordinates(zi, ti)

        t_ds, z_ds = downsample_trajectory(t, z, k_apo)
        r_ds = sim.dist(z_ds)
        alt_km = ((r_ds - R_TITAN) / 1e3).tolist()

        traj = {
            "t": t_ds.tolist(),
            "x": (z_ds[0] / 1e3).tolist(),
            "y": (z_ds[1] / 1e3).tolist(),
            "z": (z_ds[2] / 1e3).tolist() if use_3d else [0.0] * len(t_ds),
            "alt": alt_km,
            "apo": {
                "x": float(z[0, k_apo] / 1e3),
                "y": float(z[1, k_apo] / 1e3),
                "z": float(z[2, k_apo] / 1e3) if use_3d else 0.0,
                "t": float(t[k_apo]),
                "alt": float((r_apo - R_TITAN) / 1e3),
            },
            "impact": {
                "x": float(zi[0] / 1e3),
                "y": float(zi[1] / 1e3),
                "z": float(zi[2] / 1e3) if use_3d else 0.0,
                "t": float(ti),
                "lat": float(lat),
                "lon": float(lon),
                "err_m": float(sim.dist(zi) - R_TITAN),
            },
        }

        metrics = {
            "beta_deg": round(float(beta), 6),
            "iterations": int(nit),
            "sma_km": round(float(sma / 1e3), 1),
            "ecc": round(float(ecc), 4),
            "periapsis_km": round(float((r_peri - R_TITAN) / 1e3), 1),
            "apoapsis_km": round(float((r_apo - R_TITAN) / 1e3), 2),
            "dv_ms": round(float(dv), 2),
            "inclination_deg": round(inc, 3),
            "impact_t_s": round(float(ti), 1),
            "impact_lat": round(float(lat), 2),
            "impact_lon": round(float(lon), 2),
            "runtime_s": round(time.time() - t0, 2),
        }

        job.update(
            status="done",
            progress=100,
            message=f"Done in {metrics['runtime_s']} s (β = {metrics['beta_deg']:.4f}°)",
            result={
                "mode": "single",
                "use_3d": use_3d,
                "radius_km": R_TITAN / 1e3,
                "atm_height_km": sim.body.atmosphere_height / 1e3,
                "metrics": metrics,
                "trajectory": traj,
            },
        )
    except Exception as exc:
        job.update(status="error", error=str(exc), message=f"Error: {exc}")


def make_grid(start, stop, step):
    step = abs(float(step))
    if step <= 0:
        raise ValueError("Step must be greater than 0.")
    start, stop = float(start), float(stop)
    if stop < start:
        start, stop = stop, start
    vals = np.arange(start, stop + step * 0.5, step)
    if len(vals) > 25:
        raise ValueError("Grid axis exceeds 25 points; increase step size to keep runtime reasonable.")
    return np.round(vals, 6)


def run_variation_job(job_id, cfg):
    """2-D parameter sweep producing a 3-D Plotly surface."""
    job = JOBS[job_id]
    t0 = time.time()
    try:
        var_x = cfg.get("var_x", "lift")
        var_y = cfg.get("var_y", "psi")
        metric_key = cfg.get("surface_metric", "dv_ms")
        b_start = float(cfg.get("b_start", 0.5))

        xs = make_grid(cfg["x_from"], cfg["x_to"], cfg["x_step"])
        ys = make_grid(cfg["y_from"], cfg["y_to"], cfg["y_step"])

        force_3d = bool(cfg.get("use_3d", False)) or (var_x == "psi") or (var_y == "psi")

        total = len(xs) * len(ys)
        done = 0
        valid_count = 0
        z_surface = [[None for _ in xs] for _ in ys]
        rows = []

        for iy, yv in enumerate(ys):
            for ix, xv in enumerate(xs):
                if job["cancel"]:
                    job.update(status="cancelled", message=f"Stopped at {done}/{total} runs.")
                    return

                job.update(
                    progress=max(3, int(round(100 * done / total))),
                    message=f"Sweep run {done + 1}/{total} ({var_x}={xv:g}, {var_y}={yv:g})...",
                )

                run_cfg = dict(cfg)
                run_cfg["use_3d"] = force_3d
                run_cfg[var_x] = float(xv)
                run_cfg[var_y] = float(yv)

                h_target = float(run_cfg.get("h_target_km", 9000.0)) * 1e3
                sim = build_sim(run_cfg)
                mu = sim.body.MU

                try:
                    beta, _ = m.find_beta(sim, h_target=h_target, b_start=b_start, dt_fine=1.0)
                    _, zp = sim.first_pass(beta, dt_fine=1.0)
                    eps, sma, ecc, r_apo_el = sim.orbital_elements(zp[:, -1])
                    if eps < 0 and np.all(np.isfinite([sma, ecc, r_apo_el])):
                        r_peri = sma * (1.0 - ecc)
                        v_apo = np.sqrt(max(0.0, 2.0 * mu / r_apo_el - mu / sma))
                        dv = np.sqrt(mu / r_apo_el) - v_apo
                        point = {
                            "x": float(xv),
                            "y": float(yv),
                            "beta_deg": round(float(beta), 5),
                            "dv_ms": round(float(dv), 2),
                            "periapsis_km": round(float((r_peri - R_TITAN) / 1e3), 2),
                            "ecc": round(float(ecc), 4),
                        }
                        val = point[metric_key]
                        if np.isfinite(val):
                            z_surface[iy][ix] = val
                            rows.append(point)
                            valid_count += 1
                except RuntimeError:
                    z_surface[iy][ix] = None

                done += 1

        if valid_count == 0:
            job.update(
                status="error",
                error="No valid capture windows found.",
                message="0 valid points in sweep — try smaller L/D (e.g. -0.1 to 0.1) or smaller ψ.",
            )
            return

        labels = {
            "lift": "Lift-to-Drag (L/D)",
            "psi": "Out-of-plane angle ψ (deg)",
            "h_target_km": "Target Apoapsis (km)",
            "u0": "Entry Speed u₀ (m/s)",
            "beta_deg": "Entry Angle β (deg)",
            "dv_ms": "Circularisation Δv (m/s)",
            "periapsis_km": "Periapsis Altitude (km)",
            "ecc": "Eccentricity e",
        }

        job.update(
            status="done",
            progress=100,
            message=f"Completed {valid_count}/{total} valid runs in {time.time() - t0:.1f} s",
            result={
                "mode": "variation",
                "x": xs.tolist(),
                "y": ys.tolist(),
                "z": z_surface,
                "x_label": labels.get(var_x, var_x),
                "y_label": labels.get(var_y, var_y),
                "z_label": labels.get(metric_key, metric_key),
                "rows": rows,
                "runtime_s": round(time.time() - t0, 2),
            },
        )
    except Exception as exc:
        job.update(status="error", error=str(exc), message=f"Error: {exc}")

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/run", methods=["POST"])
def start_run():
    cfg = request.get_json(force=True)
    mode = cfg.get("mode", "single")
    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "status": "running",
        "progress": 2,
        "message": "Starting simulation...",
        "cancel": False,
        "result": None,
        "error": None,
    }
    target = run_variation_job if mode == "variation" else run_single_job
    threading.Thread(target=target, args=(job_id, cfg), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/api/stop/<job_id>", methods=["POST"])
def stop_job(job_id):
    job = JOBS.get(job_id)
    if job and job["status"] == "running":
        job["cancel"] = True
        return jsonify({"ok": True})
    return jsonify({"ok": False})


if __name__ == "__main__":
    app.run(debug=True, port=5000)