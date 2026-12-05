"""
Drag-coefficient model for the Titan aerocapture problem.

Cd varies between a continuum (hypersonic) value and a free-molecular value as a
function of the Knudsen number Kn = (mean free path) / (characteristic length).
"""
import numpy as np

N_A = 6.022e23


def knudsen(rho, A=14.0, M_mol=0.028, d_mol=3.7e-10):
    """Knudsen number from density alone.
    Mean free path: lam = m_mol / (sqrt(2) * pi * d^2 * rho)
    (Titan's air is ~95% N2: M_mol = 0.028 kg/mol, collision diameter ~3.7e-10 m.)
    Characteristic length: diameter of the circle with the cross-sectional area A.
    """
    L = np.sqrt(4.0 * A / np.pi)
    lam = (M_mol / N_A) / (np.sqrt(2.0) * np.pi * d_mol**2 * rho)
    return lam / L


def drag_coefficient(rho, Cd_cont=1.2, Cd_fm=2.2, Kn_mid=0.1, width=0.7, A=14.0):
    """Cd(Kn): logistic blend, in log10(Kn), between continuum and free-molecular values.

    Parameters
    ----------
    rho     : density, kg/m^3
    Cd_cont : continuum (Kn -> 0) drag coefficient (team's value: 1.2)
    Cd_fm   : free-molecular (Kn -> inf) drag coefficient (~2.0-2.3 for a blunt body, assumed)
    Kn_mid  : Knudsen number at the middle of the transition (assumed)
    width   : transition width in decades of Kn (assumed)
    A       : cross-sectional area, m^2
    """
    Kn = knudsen(rho, A)
    s = 1.0 / (1.0 + np.exp(-np.clip(np.log10(Kn / Kn_mid) / width, -50, 50)))
    return Cd_cont + (Cd_fm - Cd_cont) * s
