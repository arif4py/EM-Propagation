"""
Electromagnetic Wave Propagation in Stratified Media
Thesis Simulation Code

This script calculates how electromagnetic waves travel through a 3-layer 
environment: Air, Water, and Seabed. 

It uses two main techniques:
1. Global Matrix Method (GMM): To figure out how much the wave bounces (reflects) 
   and passes through (transmits) at the layer boundaries.
2. Sommerfeld Integrals (with Romberg & Shanks): To add up all the continuous 
   wave components (spectrum) over a specific horizontal distance.
"""

import numpy as np
import cmath
from scipy.special import j1, jn_zeros
from scipy.integrate import quad
import matplotlib.pyplot as plt

# =============================================================================
# STEP 1: DEFINE THE ENVIRONMENT (Physical Constants & Setup)
# =============================================================================
class Environment:
    # Operating frequency (100 Hz)
    f = 100.0  
    omega = 2 * np.pi * f
    
    # Depths in meters (z-axis points downwards)
    z_s = 10.0         # Where the transmitter (source) is located in the water
    z_r = 15.0         # Where we are measuring the field (receiver)
    water_depth = 50.0 # Total depth of the water (seafloor starts here)
    
    # Material properties (Wavenumbers 'k' define how waves move in each material)
    # k = omega * sqrt( permeability * complex_permittivity )
    mu_0 = 4 * np.pi * 1e-7   # Magnetic permeability of free space
    eps_0 = 8.854e-12         # Electric permittivity of free space
    
    # Layer 0: Air (lossless, simple)
    k0 = omega * np.sqrt(mu_0 * eps_0) 
    
    # Layer 1: Sea Water (highly lossy, requires complex permittivity)
    sigma_water = 4.0 # Conductivity of seawater
    k1 = omega * np.sqrt(mu_0 * (81 * eps_0 - 1j * sigma_water / omega)) 
    
    # Layer 2: Seabed (moderately lossy)
    sigma_seabed = 0.1
    k2 = omega * np.sqrt(mu_0 * (10 * eps_0 - 1j * sigma_seabed / omega))

# =============================================================================
# STEP 2: SOLVE THE BOUNDARY CONDITIONS (Global Matrix Method)
# =============================================================================
def calculate_amplitudes(lambd, z_r):
    """
    Builds a 6x6 matrix representing the boundaries between Air, Water, and Seabed.
    Solves for the wave amplitudes (up-going and down-going waves) in all layers.
    """
    # Prevent divide-by-zero errors at the very start of the integral
    if lambd == 0: 
        lambd = 1e-12
        
    # Vertical wavenumbers (how the wave moves up and down in each layer)
    u0 = cmath.sqrt(lambd**2 - Environment.k0**2)
    u1 = cmath.sqrt(lambd**2 - Environment.k1**2)
    u2 = cmath.sqrt(lambd**2 - Environment.k2**2)
    
    z_s = Environment.z_s
    d = Environment.water_depth
    
    # Create empty 6x6 Matrix (M) and 6x1 Source Vector (S)
    M = np.zeros((6, 6), dtype=complex)
    S = np.zeros(6, dtype=complex)
    
    # Fill the matrix with our boundary conditions (matching fields across layers)
    # Row 0 & 1: Boundary between Air (z=0) and Water
    M[0, :] = [-1,   1,   1,   0,   0,   0]
    M[1, :] = [-u0, -u1,  u1,   0,   0,   0]
    
    # Row 2 & 3: The "Dummy Interface" at the source depth (z=z_s)
    M[2, :] = [0, cmath.exp(-u1*z_s), cmath.exp(u1*z_s), -cmath.exp(-u1*z_s), -cmath.exp(u1*z_s), 0]
    M[3, :] = [0, u1*cmath.exp(-u1*z_s), -u1*cmath.exp(u1*z_s), -u1*cmath.exp(-u1*z_s), u1*cmath.exp(u1*z_s), 0]
    S[3] = -2 * u1  # This is the actual transmitter energy being injected
    
    # Row 4 & 5: Boundary between Water and Seabed (z=water_depth)
    M[4, :] = [0, 0, 0, cmath.exp(-u1*d), cmath.exp(u1*d), -cmath.exp(-u2*d)]
    M[5, :] = [0, 0, 0, -u1*cmath.exp(-u1*d), u1*cmath.exp(u1*d), u2*cmath.exp(-u2*d)]
    
    # Solve the system of equations (Finds all 6 unknown coefficients instantly)
    try:
        X = np.linalg.solve(M, S)
    except np.linalg.LinAlgError:
        return 0j # Failsafe if matrix cannot be solved
    
    # Now, figure out which layer our receiver (z_r) is in, and calculate the field
    if z_r < 0:
        # Receiver is in AIR
        D0 = X[0]
        field_amp = D0 * cmath.exp(u0 * z_r)
        
    elif 0 <= z_r <= d:
        # Receiver is in WATER
        if z_r <= z_s:
            C1, D1 = X[1], X[2]  # Above the source
            field_amp = C1 * cmath.exp(-u1 * z_r) + D1 * cmath.exp(u1 * z_r)
        else:
            C2, D2 = X[3], X[4]  # Below the source
            field_amp = C2 * cmath.exp(-u1 * z_r) + D2 * cmath.exp(u1 * z_r)
            
    else:
        # Receiver is in SEABED
        C3 = X[5]
        field_amp = C3 * cmath.exp(-u2 * (z_r - d))
        
    return field_amp

# =============================================================================
# STEP 3: HANDLE THE MATH INTEGRATION (Sommerfeld Integrals)
# =============================================================================
# We need to integrate a highly wobbly (oscillatory) function. We split it into 
# Real and Imaginary parts because computers handle them better separately.

def real_integrand(lambd, rho, z_r):
    amp = calculate_amplitudes(lambd, z_r)
    return np.real(amp * j1(lambd * rho) * lambd)

def imag_integrand(lambd, rho, z_r):
    amp = calculate_amplitudes(lambd, z_r)
    return np.imag(amp * j1(lambd * rho) * lambd)

def integrate_one_lobe(rho, z_r, start_val, end_val):
    """Integrates a single 'bump' or 'lobe' of the oscillatory wave."""
    res_real, _ = quad(real_integrand, start_val, end_val, args=(rho, z_r), epsrel=1e-8, limit=100)
    res_imag, _ = quad(imag_integrand, start_val, end_val, args=(rho, z_r), epsrel=1e-8, limit=100)
    return res_real + 1j * res_imag

def apply_shanks_math(partials):
    """
    Shanks Transformation: A clever math trick. Instead of adding thousands of lobes 
    to reach infinity, this looks at the pattern of the first few lobes and 'guesses' 
    the final infinite sum with extreme accuracy.
    """
    n = len(partials)
    if n < 3: return partials[-1]
    
    Sn = partials[-2]
    Sn_minus_1 = partials[-3]
    Sn_plus_1 = partials[-1]
    
    denominator = Sn_plus_1 + Sn_minus_1 - 2 * Sn
    if abs(denominator) < 1e-15: return Sn_plus_1 # Prevent dividing by zero
        
    return (Sn_plus_1 * Sn_minus_1 - Sn**2) / denominator

# =============================================================================
# STEP 4: CALCULATE THE TOTAL FIELD AT A GIVEN DISTANCE
# =============================================================================
def calculate_field_at_distance(rho, z_r):
    """
    Calculates the total electromagnetic field at a horizontal distance 'rho'.
    It cuts the integral into pieces based on the roots (zeros) of Bessel functions.
    """
    # Find where the Bessel function crosses zero (gets 60 crossing points)
    roots = jn_zeros(1, 60)
    limits = [0.0] + [z / rho for z in roots]
    
    partial_sums = []
    cumulative_sum = 0j
    
    # Add up the integral lobe by lobe
    for i in range(len(limits) - 1):
        lobe_value = integrate_one_lobe(rho, z_r, limits[i], limits[i+1])
        cumulative_sum += lobe_value
        partial_sums.append(cumulative_sum)
        
        # After we have at least 9 lobes, try to predict the infinite sum (Shanks)
        if i > 8:
            predicted_total = apply_shanks_math(partial_sums)
            
            # If our prediction stops changing much (error < 1e-7), we are done!
            if abs(predicted_total) > 0:
                error = abs((predicted_total - partial_sums[-1]) / predicted_total)
                if error < 1e-7:
                    return predicted_total
                    
    # If it didn't perfectly converge after 60 lobes, return the best guess
    return apply_shanks_math(partial_sums)

# =============================================================================
# STEP 5: RUN THE SIMULATION AND PLOT RESULTS
# =============================================================================
if __name__ == "__main__":
    print("Starting Thesis Simulation...")
    print(f"Source Depth: {Environment.z_s}m | Receiver Depth: {Environment.z_r}m\n")
    
    # We want to measure the field from 10 meters away up to 200 meters away
    distances = np.linspace(10, 200, 40)  
    electric_fields = []
    
    for rho in distances:
        # Calculate the complex field at this distance
        E_field = calculate_field_at_distance(rho, Environment.z_r)
        electric_fields.append(E_field)
        print(f"Distance: {rho:>5.1f} m | Field Strength: {abs(E_field):.5e} V/m")

    # Convert the raw Field Strength into Decibels (dB) for standard plotting
    magnitudes_dB = 20 * np.log10([abs(E) for E in electric_fields])

    # --- Create a professional plot for the thesis ---
    plt.figure(figsize=(10, 6))
    plt.plot(distances, magnitudes_dB, 'b-o', linewidth=2, markersize=4, label='E-Field Path Loss')
    
    plt.title('Electromagnetic Wave Attenuation in Shallow Water', fontsize=14)
    plt.xlabel('Horizontal Distance (meters)', fontsize=12)
    plt.ylabel('Electric Field Magnitude (dB)', fontsize=12)
    plt.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.legend(fontsize=12)
    
    plt.tight_layout()
    plt.savefig('thesis_results_plot.png', dpi=300)
    print("\nSimulation Complete! Plot saved as 'thesis_results_plot.png'.")
    plt.show()