"""
Electromagnetic Wave Propagation Simulation
Includes:
1. 3-Layer Stratified Media (Air-Water-Seabed) using GMM
2. Homogeneous Media Verification
"""

import numpy as np
import cmath
from scipy.special import j1, jn_zeros
from scipy.integrate import quad
import matplotlib.pyplot as plt

# =============================================================================
# STEP 1: DEFINE THE ENVIRONMENT 
# =============================================================================
class Environment:
    f = 100.0  # Operating frequency in Hz
    omega = 2 * np.pi * f
    
    # Depths in meters (z-axis points downwards)
    z_s = 10.0         # Source depth
    z_r = 15.0         # Receiver depth
    water_depth = 50.0 # Seafloor depth
    
    # Material Constants
    mu_0 = 4 * np.pi * 1e-7   
    eps_0 = 8.854e-12         
    
    # Complex Wavenumbers (k) for each distinct physical layer
    k_air = omega * np.sqrt(mu_0 * eps_0) 
    k_water = omega * np.sqrt(mu_0 * (81 * eps_0 - 1j * 4.0 / omega)) 
    k_seabed = omega * np.sqrt(mu_0 * (10 * eps_0 - 1j * 0.1 / omega))

# =============================================================================
# STEP 2: GLOBAL MATRIX METHOD (GMM) SOLVER
# =============================================================================
def calculate_amplitudes(lambd, z_r, is_homogeneous=False):
    """
    Solves the 6x6 boundary matrix. If 'is_homogeneous' is True, it tricks the
    matrix into thinking all layers are made of water to verify the math!
    """
    if lambd == 0: 
        lambd = 1e-12
        
    # --- THE VERIFICATION TRICK ---
    if is_homogeneous:
        # Erase the boundaries by making all layers identical
        k0, k1, k2 = Environment.k_water, Environment.k_water, Environment.k_water
    else:
        # Run the standard 3-layer geological model
        k0, k1, k2 = Environment.k_air, Environment.k_water, Environment.k_seabed
        
    u0 = cmath.sqrt(lambd**2 - k0**2)
    u1 = cmath.sqrt(lambd**2 - k1**2)
    u2 = cmath.sqrt(lambd**2 - k2**2)
    
    z_s = Environment.z_s
    d = Environment.water_depth
    
    # Create the 6x6 Matrix (M) and Source Vector (S)
    M = np.zeros((6, 6), dtype=complex)
    S = np.zeros(6, dtype=complex)
    
    # Interface 1: Air/Water boundary (z=0)
    M[0, :] = [-1,   1,   1,   0,   0,   0]
    M[1, :] = [-u0, -u1,  u1,   0,   0,   0]
    
    # Interface 2: Dummy Interface at the Source Depth (z=z_s)
    M[2, :] = [0, cmath.exp(-u1*z_s), cmath.exp(u1*z_s), -cmath.exp(-u1*z_s), -cmath.exp(u1*z_s), 0]
    M[3, :] = [0, u1*cmath.exp(-u1*z_s), -u1*cmath.exp(u1*z_s), -u1*cmath.exp(-u1*z_s), u1*cmath.exp(u1*z_s), 0]
    S[3] = -2 * u1  
    
    # Interface 3: Water/Seabed boundary (z=d)
    M[4, :] = [0, 0, 0, cmath.exp(-u1*d), cmath.exp(u1*d), -cmath.exp(-u2*d)]
    M[5, :] = [0, 0, 0, -u1*cmath.exp(-u1*d), u1*cmath.exp(u1*d), u2*cmath.exp(-u2*d)]
    
    try:
        X = np.linalg.solve(M, S)
    except np.linalg.LinAlgError:
        return 0j
    
    # Extract the correct coefficients based on receiver depth
    if z_r < 0:
        return X[0] * cmath.exp(u0 * z_r)
    elif 0 <= z_r <= d:
        if z_r <= z_s:
            return X[1] * cmath.exp(-u1 * z_r) + X[2] * cmath.exp(u1 * z_r)
        else:
            return X[3] * cmath.exp(-u1 * z_r) + X[4] * cmath.exp(u1 * z_r)
    else:
        return X[5] * cmath.exp(-u2 * (z_r - d))

# =============================================================================
# STEP 3: SOMMERFELD INTEGRATION & SHANKS TRANSFORMATION
# =============================================================================
def real_integrand(lambd, rho, z_r, is_homo):
    amp = calculate_amplitudes(lambd, z_r, is_homo)
    return np.real(amp * j1(lambd * rho) * lambd)

def imag_integrand(lambd, rho, z_r, is_homo):
    amp = calculate_amplitudes(lambd, z_r, is_homo)
    return np.imag(amp * j1(lambd * rho) * lambd)

def integrate_one_lobe(rho, z_r, start_val, end_val, is_homo):
    """Integrates a smooth lobe between two roots of the Bessel function."""
    res_real, _ = quad(real_integrand, start_val, end_val, args=(rho, z_r, is_homo), epsrel=1e-8, limit=100)
    res_imag, _ = quad(imag_integrand, start_val, end_val, args=(rho, z_r, is_homo), epsrel=1e-8, limit=100)
    return res_real + 1j * res_imag

def apply_shanks_math(partials):
    """Applies Wynn's Epsilon Algorithm to accelerate convergence to infinity."""
    n = len(partials)
    if n < 3: return partials[-1]
    
    Sn = partials[-2]
    Sn_minus_1 = partials[-3]
    Sn_plus_1 = partials[-1]
    
    denom = Sn_plus_1 + Sn_minus_1 - 2 * Sn
    if abs(denom) < 1e-15: return Sn_plus_1 
        
    return (Sn_plus_1 * Sn_minus_1 - Sn**2) / denom

def calculate_field_at_distance(rho, z_r, is_homogeneous=False):
    """Calculates the total field by summing the integration lobes."""
    roots = jn_zeros(1, 60)
    limits = [0.0] + [z / rho for z in roots]
    
    partial_sums = []
    cumulative_sum = 0j
    
    for i in range(len(limits) - 1):
        lobe_value = integrate_one_lobe(rho, z_r, limits[i], limits[i+1], is_homogeneous)
        cumulative_sum += lobe_value
        partial_sums.append(cumulative_sum)
        
        # Check for convergence using Shanks Transformation
        if i > 8:
            predicted_total = apply_shanks_math(partial_sums)
            if abs(predicted_total) > 0:
                error = abs((predicted_total - partial_sums[-1]) / predicted_total)
                if error < 1e-7:
                    return predicted_total
                    
    return apply_shanks_math(partial_sums)

# =============================================================================
# STEP 4: EXECUTION & PLOTTING
# =============================================================================
if __name__ == "__main__":
    print("Running simulations. Please wait...\n")
    
    distances = np.linspace(10, 200, 40)
    fields_stratified = []
    fields_homogeneous = []
    
    for rho in distances:
        # 1. Run the standard 3-layer model
        E_strat = calculate_field_at_distance(rho, Environment.z_r, is_homogeneous=False)
        fields_stratified.append(E_strat)
        
        # 2. Run the homogeneous verification model
        E_homo = calculate_field_at_distance(rho, Environment.z_r, is_homogeneous=True)
        fields_homogeneous.append(E_homo)
        
        print(f"Dist: {rho:>5.1f}m | Stratified: {abs(E_strat):.4e} V/m | Homogeneous: {abs(E_homo):.4e} V/m")

    # Convert magnitudes to Decibels (dB)
    db_stratified = 20 * np.log10([abs(E) for E in fields_stratified])
    db_homogeneous = 20 * np.log10([abs(E) for E in fields_homogeneous])

    # --- Create the Verification Plot ---
    plt.figure(figsize=(10, 6))
    
    # Plot Stratified Media (Blue solid line)
    plt.plot(distances, db_stratified, 'b-', linewidth=2.5, label='Stratified Media (Air-Water-Seabed)')
    
    # Plot Homogeneous Verification (Red dashed line)
    plt.plot(distances, db_homogeneous, 'r--', linewidth=2.5, label='Homogeneous Verification (Infinite Water)')
    
    plt.title('GMM Numerical Solver Verification: Stratified vs. Homogeneous Media', fontsize=14)
    plt.xlabel('Horizontal Distance, $\\rho$ (meters)', fontsize=12)
    plt.ylabel('Electric Field Magnitude (dB re 1 V/m)', fontsize=12)
    
    plt.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    plt.savefig('gmm_verification_plot.png', dpi=300)
    print("\nSimulation Complete! Plot saved as 'gmm_verification_plot.png'.")
    plt.show()