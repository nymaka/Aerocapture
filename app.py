import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from aerocapture import Atmosphere, TargetBody, SpaceShip, Simulation, secant

st.set_page_config(page_title="Titan Aerocapture Simulator", layout="wide")
st.title("Titan Aerocapture Trajectory Simulator")


# Cache the atmosphere file so it isn't reloaded on every button click
@st.cache_resource
def load_titan():
    atm = Atmosphere("titan_height_density.txt")
    return TargetBody("Titan", mass=1.3452e23, radius=2574e3, atmosphere_height=1000e3, atmosphere=atm)


titan = load_titan()

# --- Sidebar Controls ---
st.sidebar.header("Spacecraft Parameters")
mass = st.sidebar.slider("Mass (kg)", 500.0, 5000.0, 2000.0, step=100.0)
area = st.sidebar.slider("Cross-sectional Area (m²)", 5.0, 30.0, 14.0, step=0.5)
cd = st.sidebar.slider("Drag Coefficient (Cd)", 0.5, 2.5, 1.2, step=0.05)

st.sidebar.header("Approach & Target")
u0 = st.sidebar.slider("Approach Speed (m/s)", 4000.0, 9000.0, 6500.0, step=100.0)
mode = st.sidebar.radio("Entry Angle Mode", ["Solve for Target Apoapsis", "Manual Entry Angle (β)"])

if mode == "Solve for Target Apoapsis":
    h_target_km = st.sidebar.slider("Target Apoapsis Altitude (km)", 2000.0, 15000.0, 9000.0, step=500.0)
else:
    beta_manual = st.sidebar.slider("Entry Angle β (deg)", 1.0, 30.0, 4.88, step=0.05)

run_btn = st.sidebar.button("Run Simulation", type="primary")

# --- Run & Display ---
if run_btn:
    craft = SpaceShip(mass=mass, area=area, cd=cd)
    sim = Simulation(titan, craft, x0=12000e3, y0=2000e3, u0=u0)

    try:
        with st.spinner("Integrating trajectory..."):
            if mode == "Solve for Target Apoapsis":
                beta, nit = secant(lambda b: sim.apoapsis_error(b, h_target_km * 1e3), 4.88, 4.89)
            else:
                beta, nit = beta_manual, None

            t, z, ti, zi = sim.full_trajectory(beta)

        r = np.hypot(z[0], z[1])
        inside = r < titan.radius + titan.atmosphere_height
        k_in = np.argmax(inside)
        k_out = k_in + np.argmax(~inside[k_in:])
        k_re = k_out + np.argmax(inside[k_out:])
        k_apo = k_out + np.argmax(r[k_out:k_re]) if k_re > k_out else k_out + np.argmax(r[k_out:])

        # Metrics row
        c1, c2, c3 = st.columns(3)
        c1.metric("Entry Angle (β)", f"{beta:.4f}°", f"{nit} secant iters" if nit else "Manual")
        c2.metric("Apoapsis Altitude", f"{(r[k_apo] - titan.radius) / 1e3:.1f} km")
        c3.metric("Time to Impact", f"{ti:.1f} s")

        # Plot
        th = np.linspace(0, 2 * np.pi, 400)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.plot(z[0] / 1e3, z[1] / 1e3, "b", label="Trajectory")
        ax.plot(titan.radius * np.cos(th) / 1e3, titan.radius * np.sin(th) / 1e3, "k", label="Titan surface")
        ax.plot(
            (titan.radius + titan.atmosphere_height) * np.cos(th) / 1e3,
            (titan.radius + titan.atmosphere_height) * np.sin(th) / 1e3,
            "c--", lw=0.8, label="Atmosphere limit",
        )
        ax.plot(z[0, k_apo] / 1e3, z[1, k_apo] / 1e3, "ro", label="Apoapsis")
        ax.plot(zi[0] / 1e3, zi[1] / 1e3, "m*", ms=12, label="Impact")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
        ax.set_title(f"β = {beta:.4f}°")
        ax.legend()

        st.pyplot(fig)

    except Exception as e:
        st.error(f"Simulation failed (craft may have crashed on first pass or secant diverged): {e}")
else:
    st.info("Adjust parameters in the sidebar and click **Run Simulation**.")