Requirements
------------
- Python 3.8+

- Third-party packages: flask, numpy, matplotlib

Install the required packages with:
pip install flask numpy matplotlib
(Standard library modules such as threading, uuid, time, os, math, bisect, argparse, and sys are already built into Python. The web page also loads Plotly from a CDN, so an internet connection is needed for the plots.)

Project Files
-------------
Keep all files in the same folder:
- app.py: Flask web server and background simulation runner
- aerocapture_rot3d.py: Core physics and 2D/3D trajectory solver
- switchboard.py: Links the physics options together
- drag_model.py: Knudsen-number drag coefficient model
- Titan_atm.py: Atmospheric density interpolation
- titan_height_density.txt: Titan altitude-density data
- main.py: Optional command-line runner
- uncertainty.py & uncertainty_studies.py: Uncertainty analysis scripts
- templates/index.html & static/ (style.css, app.js): Web interface

How to Run
----------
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

