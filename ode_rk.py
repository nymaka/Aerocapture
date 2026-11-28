import numpy as np
import matplotlib.pyplot as plt


def state_deriv_msd(t, z):
    """
    Compute the derivative of the state vector for a mass-spring-damper system.

    Parameters
    ----------
    t : float64
        Time in seconds (unused: the ODE is time-invariant, but kept so the
        code remains general).
    z : numpy.ndarray
        State vector with two elements: displacement in m and velocity in m/s.

    Returns
    -------
    dz : numpy.ndarray
        Derivative of the state vector.
    """
    M = 2.0    # mass, kg
    C = 0.1    # damping coefficient, N.s/m
    K = 0.2    # spring constant, N/m

    # Newton's 2nd law:  M x'' = -C x' - K x
    #   =>  x'' = -(C/M) x' - (K/M) x
    # State vector: z1 = x, z2 = x'
    dz1 = z[1]                          # z1' = z2
    dz2 = -(C / M) * z[1] - (K / M) * z[0]   # z2' = -(C/M) z2 - (K/M) z1

    dz = np.array([dz1, dz2])

    return dz


def step_euler(state_deriv, t, dt, z):
    """
    Apply Euler's method for one time step.

    Parameters
    ----------
    state_deriv : function
        Function f(t, z) returning the derivative of the state vector.
    t : float64
        Time.
    dt : float64
        Time step.
    z : numpy.ndarray
        State vector at the current time step.

    Returns
    -------
    znext : numpy.ndarray
        State vector at the next time step.
    """
    znext = z + dt * state_deriv(t, z)

    return znext


def step_rk(state_deriv, t, dt, z):
    """
    Apply the classical 4th-order Runge-Kutta method for one time step.

    Parameters
    ----------
    state_deriv : function
        Function f(t, z) returning the derivative of the state vector.
    t : float64
        Time.
    dt : float64
        Time step.
    z : numpy.ndarray
        State vector at the current time step.

    Returns
    -------
    znext : numpy.ndarray
        State vector at the next time step.
    """
    k1 = state_deriv(t, z)
    k2 = state_deriv(t + dt / 2, z + dt * k1 / 2)
    k3 = state_deriv(t + dt / 2, z + dt * k2 / 2)
    k4 = state_deriv(t + dt, z + dt * k3)

    znext = z + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    return znext


def solve_ivp(state_deriv, t0, tmax, dt, z0, method='RK'):
    """
    Solve an initial value problem (IVP) for an ordinary differential equation (ODE)

    Parameters
    ----------
    state_deriv : function
        Function f(t, z) returning the derivative of the state vector.
    t0 : float64
        Start time.
    tmax : float64
        End time.
    dt : float64
        Time step.
    z0 : numpy.ndarray
        Initial state vector (column vector).
    method : str, optional
        Numerical method name: 'RK' (default) or 'Euler'.

    Returns
    -------
    t : numpy.ndarray
        Time axis.
    z : numpy.ndarray
        Solution as a matrix of state vectors.
    """
    # Select the stepping function
    if method == 'RK':
        step = step_rk
    elif method == 'Euler':
        step = step_euler
    else:
        raise ValueError("method must be 'RK' or 'Euler'")

    # Set initial conditions
    t = np.array([t0])
    z = z0

    # Continue stepping until the end time is exceeded
    n = 0
    while t[n] <= tmax:
        # Increment by one time step and append to the time axis
        t = np.append(t, t[-1] + dt)

        # Obtain next state vector using one step of the chosen method
        znext = step(state_deriv, t[n], dt, z[:, n])

        # Append to the solution
        znext = znext[:, np.newaxis]
        z = np.append(z, znext, axis=1)

        n = n + 1

    return t, z


if __name__ == '__main__':

    # Start time, end time, and time step in seconds
    t0 = 0
    tmax = 100
    dt = 0.1

    # Initial state in m and m/s
    z0 = np.array([[10], [0]])

    # Run the solver (RK4 by default)
    [t, z] = solve_ivp(state_deriv_msd, t0, tmax, dt, z0)

    # Plot the result
    plt.close('all')
    plt.figure(1)
    plt.plot(t, z[0, :], 'blue')
    plt.plot(t, z[1, :], 'red')
    plt.xlabel('Time, s')
    plt.ylabel('State Variables')
    plt.legend(['Displacement, m', 'Velocity, m/s'])
    plt.title('Runge-Kutta, dt = 0.1 s')

    # Exercise 4: compare methods using a large step size
    dt_big = 2.0
    t_e, z_e = solve_ivp(state_deriv_msd, t0, tmax, dt_big, z0, method='Euler')
    t_r, z_r = solve_ivp(state_deriv_msd, t0, tmax, dt_big, z0, method='RK')

    plt.figure(2)
    plt.plot(t,   z[0, :],   'k',  label='Reference (RK, dt = 0.1 s)')
    plt.plot(t_e, z_e[0, :], 'r--', label='Euler, dt = %g s' % dt_big)
    plt.plot(t_r, z_r[0, :], 'b--', label='RK, dt = %g s' % dt_big)
    plt.xlabel('Time, s')
    plt.ylabel('Displacement, m')
    plt.legend()
    plt.title('Accuracy at large step size')
    plt.show()
