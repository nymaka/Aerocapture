"""One entry point with toggles for: Knudsen drag model, lift, rotation of the moon, 3-D."""
import aerocapture_rot3d as m
from drag_model import drag_coefficient


def make_sim(drag_model=False, LD=0.0, rotation=False, use_3d=False, psi=0.0, cd_fm=2.2):
    """drag_model: Cd(Kn) on/off. LD: lift-to-drag ratio (0 = off). rotation: Titan's rotation on/off.
    use_3d: 6-state model on/off. psi: out-of-plane velocity angle in deg (only used if use_3d)."""
    cd_model = None
    if drag_model:
        cd_model = lambda rho: drag_coefficient(rho, Cd_cont=1.2, Cd_fm=cd_fm, Kn_mid=0.1, width=0.7, A=14.0)
    sim, titan = m.build_default_simulation(cd_model=cd_model, cl=LD * 1.2,
                                            omega=m.TITAN_OMEGA if rotation else 0.0)
    if use_3d:
        sim = m.Simulation3D(titan, sim.ship, 12000e3, 2000e3, 6500.0, psi_deg=psi)
    return sim


def solve_beta(sim, b_start=3.0):
    beta, nit = m.find_beta(sim, b_start=b_start)
    return beta
