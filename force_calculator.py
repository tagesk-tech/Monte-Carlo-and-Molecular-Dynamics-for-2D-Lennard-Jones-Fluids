"""
Numba-Optimized Force Calculator for 2D Lennard-Jones MD
=========================================================

Provides optimized functions for:
- Force calculation with shifted LJ potential
- Velocity initialization with proper thermalization
- Minimum image convention for periodic boundaries

References:
- Allen & Tildesley, "Computer Simulation of Liquids" Ch. 1
- Gould, Tobochnik & Christian, Ch. 8
"""

import numpy as np
from numba import jit


@jit(nopython=True)
def thermalize(vx, vy, target_T):
    """
    Initialize velocities for target temperature.
    
    Algorithm:
    1. Generate random velocities from uniform distribution
    2. Remove center-of-mass drift (momentum conservation)
    3. Rescale to achieve target kinetic energy
    
    For 2D: K = N * k_B * T (since d=2)
    """
    n = len(vx)
    
    # 1. Random initial velocities
    for i in range(n):
        vx[i] = np.random.rand() - 0.5
        vy[i] = np.random.rand() - 0.5
    
    # 2. Remove center-of-mass drift
    vx_cm = np.sum(vx) / n
    vy_cm = np.sum(vy) / n
    vx -= vx_cm
    vy -= vy_cm
        
    # 3. Rescale to target temperature
    current_ke = 0.5 * np.sum(vx**2 + vy**2)
    target_ke = n * target_T  # 2D: K = N * T
    
    if current_ke > 1e-10:
        scaling_factor = np.sqrt(target_ke / current_ke)
        vx *= scaling_factor
        vy *= scaling_factor


@jit(nopython=True)
def quick_force_calculation(x, y, fx, fy, Lx, Ly, n, r_cut=2.5):
    """
    Calculate forces and potential energy for LJ system.
    
    Uses shifted LJ potential for energy continuity at cutoff.
    
    Returns:
    --------
    potential_energy : float
    virial : float (for pressure calculation)
    """
    potential_energy = 0.0
    virial = 0.0
    for i in range(n):
        fx[i] = 0.0
        fy[i] = 0.0
    
    rc2 = r_cut * r_cut
    
    # Energy shift at cutoff
    rc2inv = 1.0 / rc2
    rc6inv = rc2inv * rc2inv * rc2inv
    rc12inv = rc6inv * rc6inv
    e_shift = 4.0 * (rc12inv - rc6inv)

    # Main loop O(N²)
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            
            # Minimum image convention
            dx = dx - Lx * round(dx / Lx)
            dy = dy - Ly * round(dy / Ly)
            
            r2 = dx*dx + dy*dy
            
            if r2 < rc2:
                r2inv = 1.0 / r2
                r6inv = r2inv * r2inv * r2inv
                r12inv = r6inv * r6inv
                
                # Force magnitude / r
                f_over_r = 24.0 * (2.0 * r12inv - r6inv) * r2inv
                
                fx_val = f_over_r * dx
                fy_val = f_over_r * dy
                
                # Newton's third law
                fx[i] += fx_val
                fy[i] += fy_val
                fx[j] -= fx_val
                fy[j] -= fy_val
                
                # Shifted energy
                pair_energy = 4.0 * (r12inv - r6inv) - e_shift
                potential_energy += pair_energy
                
                # Virial for pressure
                virial += dx * fx_val + dy * fy_val

    return potential_energy, virial


@jit(nopython=True)
def calculate_temperature(vx, vy, n):
    """Calculate instantaneous temperature from kinetic energy."""
    ke = 0.5 * np.sum(vx**2 + vy**2)
    return ke / n


if __name__ == "__main__":
    n = 64
    vx = np.zeros(n)
    vy = np.zeros(n)
    
    thermalize(vx, vy, 1.0)
    T_measured = calculate_temperature(vx, vy, n)
    print(f"Target T = 1.0, Measured T = {T_measured:.4f}")
    print(f"Total momentum: px = {np.sum(vx):.2e}, py = {np.sum(vy):.2e}")
