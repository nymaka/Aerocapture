Requirements
------------
- Python 3.8+

- Third-party packages: flask, numpy, matplotlib

Install the required packages with:
pip install flask numpy matplotlib
(Standard library modules such as threading, uuid, time, os, math, bisect, argparse, and sys are already built into Python. The web page also loads Plotly from a CDN, so an internet connection is needed for the plots.)

Project Files
-------------
- app.py                     Flask web server and background job runner
- templates/index.html       Web interface layout
- static/style.css           Page styling
- static/app.js              Frontend controls and Plotly charts
- aerocapture_rot3d.py       Core 2-D and 3-D aerocapture physics models
- aerocapture.py             Earlier 2-D aerocapture module
- switchboard.py             Connects physics toggles to the simulation
- drag_model.py              Knudsen-number drag coefficient model
- Titan_atm.py               Atmospheric density interpolation/extrapolation
- titan_height_density.txt   Titan altitude-density data table
- ode_rk.py                  Runge-Kutta ODE integration routines
- main.py                    Optional CLI entry point
- uncertainty.py / uncertainty_studies.py / run_uncertainty.py   Monte Carlo uncertainty analysis
- results.py / results_plots.py / verification.py / test.py      Verification and standalone plotting script

How to Run
----------
Either:
1. Run the run.bat file, which will automatically download libraries, start the website and take you there.

Or:
1. Open a terminal in the project folder.
2. Start the server:
   python app.py
3. Open http://127.0.0.1:5000 in your browser.
4. Press Ctrl + C in the terminal to stop the server.

Using the Website
-----------------
1. Choose your physics options (Knudsen drag, Titan rotation, 3D model, L/D, tilt angle psi, target apoapsis) and spacecraft parameters (mass, area, initial position/speed).
2. Pick either a Single Trajectory Run or a Parameter Variation sweep (which varies two parameters over From/To/Step ranges).
3. Click Run (or the play button) to start. Once finished, view the trajectory, altitude profile, or 3D surface plot on the right, or export the results as JSON.
4. The running progress bar may take a while to move, does not necessarily mean it crashed.

