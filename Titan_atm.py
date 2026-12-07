import os
import numpy as np
import matplotlib.pyplot as plt

# z0 and rh0 are altitudes and densities sample data
_here = os.path.dirname(os.path.abspath(__file__))
data = np.loadtxt(os.path.join(_here, 'titan_height_density.txt'), skiprows=1)
z0 = data[:,0]
rh0 = data[:,1]


def atmospheric_profile(z):
    z = np.asarray(z)
    #using log scale to interpolate since this is more accurate for the density profile of Titan's atmosphere.
    log_rh0 = np.log(rh0)
    log_rho = np.interp(z, z0, log_rh0)

    #the deepest crater on Titan is 2.8km below surface, so need to model for z until -2800m at least to maintain accuracy at all times.
    #this works out the line that would be used to extrapolate the density for z < 0, using the first two points of the data set.
    m_low = (log_rh0[1] - log_rh0[0]) / (z0[1] - z0[0])
    m_high = (log_rh0[-1] - log_rh0[-2]) / (z0[-1] - z0[-2])
    #the data set goes to 2200km above the surface so the same method as above is used to extrapolate the density for z > 2200km, even though the density is negligible.
    #this like uses thje last two points of the data set to work out the line that would be used to extrapolate the density for z > 2200km.

    #checks if the input value is below minimum point in data set and if so uses the line calculated above to extrapolate the density for z < 0, else passes.
    log_rho = np.where(z < z0[0], log_rh0[0] + m_low * (z - z0[0]), log_rho)
    log_rho = np.where(z > z0[-1], log_rh0[-1] + m_high * (z - z0[-1]), log_rho)
    #checks if the input value is above maximum point in data set and if so uses the line calculated above to extrapolate the density for z > 2200km, else passes.

    #returns rho back from log scale to linear scale
    rho = np.exp(log_rho)
    return np.asarray(rho)

# Test code
if __name__ == '__main__':
    
    # Generate a table
    print('Altitude (m) | Density (kg/m^3)')
    
    # Function accepts single values
    print(f'{-1:12.1e} | {atmospheric_profile(-1).item():.3e}')
    print(f'{0:12.1e} | {atmospheric_profile(0).item():.3e}')
  

    # Function also accepts multiple values as a list or NumPy array
    heights = [0.1,1,10,100,1e3,1e4,1e5,1e6]
    densities = atmospheric_profile(heights)
    for n, height in enumerate(heights):
        print(f'{height:12.1e} | {densities[n]:.3e}')
        
    # size of graph
    z_plot = np.linspace(-2800, 2.5e6, 1000)
    rho_plot = atmospheric_profile(z_plot)
    #apply function to get densities
    #plot
    plt.figure()
    plt.plot(rho_plot, z_plot / 1000, label='Interpolated / Extrapolated')
    plt.scatter(rh0, z0 / 1000, s=10, color='red', label='Sample data')
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, label='Surface (0 km)')
    plt.xscale('log')
    plt.xlabel(r'Density (kg m$^{-3}$)')
    plt.ylabel('Altitude (km)')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.legend()
    plt.savefig(os.path.join(_here, 'density_profile.png'), dpi=300)
    plt.show()
