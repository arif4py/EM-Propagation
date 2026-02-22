import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. THESIS PARAMETERS 
# =============================================================================
f = 0.25  # Operating Frequency in Hz (from Figure 6.2 caption)
omega = 2 * np.pi * f

# Depths / Thicknesses (in meters)
d_sea = 1000       # Seawater thickness
d_overburden = 1000 # Overburden sediment thickness
d_reservoir = 100   # Reservoir thickness

# Conductivities (in S/m)
sigma_sea = 3.2       # Seawater
sigma_overburden = 1.0 # Overburden Sediment
sigma_basement = 1.0   # Basement Half-space

# The only difference between the two models is the Reservoir layer's conductivity
sigma_target_res = 0.01  # Highly resistive hydrocarbon reservoir
sigma_background_res = 1.0 # Standard background sediment

# Offsets (Horizontal Distance ρ) from 1 km to 15 km
# This covers the short (<2km), intermediate (3-8km), and long (>10km) offsets
offsets = np.linspace(1000, 15000, 50) 

# =============================================================================
# 2. CALCULATION LOGIC 
# =============================================================================
# (Assume 'calculate_total_field' is your generalized 5-Layer GMM solver function)
# E_target = [calculate_total_field(rho, sigma_res=sigma_target_res) for rho in offsets]
# E_background = [calculate_total_field(rho, sigma_res=sigma_background_res) for rho in offsets]

# ---> FIXED DUMMY ARRAYS: Generating random complex numbers the right way
E_target = np.random.rand(50) + 1j * np.random.rand(50)
E_background = np.random.rand(50) + 1j * np.random.rand(50)

# --- MVO (Magnitude vs. Offset) ---
# Equation 6.1: |E_norm| = |E_target| / |E_background|
mag_target = np.abs(E_target)
mag_background = np.abs(E_background)
MVO_normalized = mag_target / mag_background

# --- PVO (Phase vs. Offset) ---
# Phase difference reveals the phase advance due to high-velocity propagation
phase_target = np.unwrap(np.angle(E_target))
phase_background = np.unwrap(np.angle(E_background))
PVO_difference = np.degrees(phase_target - phase_background) # Converted to degrees

# =============================================================================
# 3. PLOTTING FIGURE 
# =============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

# Subplot (a): Magnitude vs. Offset (MVO)
ax1.plot(offsets / 1000, MVO_normalized, 'b-', linewidth=2)
ax1.set_title('(a) Magnitude vs. Offset (MVO) at f = 0.25 Hz', fontsize=12)
ax1.set_ylabel('Normalized Magnitude $|E_{target}| / |E_{background}|$', fontsize=11)
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.axhline(1.0, color='r', linestyle='--', label='Background Reference')
ax1.legend()

# Subplot (b): Phase vs. Offset (PVO)
ax2.plot(offsets / 1000, PVO_difference, 'g-', linewidth=2)
ax2.set_title('(b) Phase vs. Offset (PVO)', fontsize=12)
ax2.set_xlabel('Offset / Horizontal Distance (km)', fontsize=11)
ax2.set_ylabel('Phase Difference (Degrees)', fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('Figure_6_2_MVO_PVO.png', dpi=300)
print("Plot successfully generated!")
plt.show()
