"""
Molecular Dynamics Simulation for 2D Lennard-Jones Fluid
=========================================================

Implements the Velocity-Verlet algorithm for the microcanonical (NVE) ensemble
with optional velocity rescaling thermostat for equilibration.

References:
- Verlet, Phys. Rev. 159, 98 (1967)
- Gould, Tobochnik & Christian, Ch. 8
"""

import math
import numpy as np
import force_calculator as md

kB = 1.0


class MDsimulator:
    """
    Molecular Dynamics simulation for 2D Lennard-Jones fluid.
    """
    
    def __init__(self, n=64, density=0.3, T=1.0, dt=0.005):
        self.n = n
        self.mass = 1.0
        self.invmass = 1.0 / self.mass
        self.dt = dt
        self.target_T = T
        
        # Box dimensions for 2D
        self.Lx = math.sqrt(n / density)
        self.Ly = self.Lx
        self.area = self.Lx * self.Ly
        
        # Allocate arrays
        self.x = np.zeros(n)
        self.y = np.zeros(n)
        self.vx = np.zeros(n)
        self.vy = np.zeros(n)
        self.fx = np.zeros(n)
        self.fy = np.zeros(n)
        
        # Initialize
        self.init_lattice()
        md.thermalize(self.vx, self.vy, T)
        
        self.Epot, self.Virial = md.quick_force_calculation(
            self.x, self.y, self.fx, self.fy, self.Lx, self.Ly, self.n
        )
        self.Ekin = 0.5 * self.mass * np.sum(self.vx**2 + self.vy**2)

    def init_lattice(self):
        """Initialize particles on a square lattice."""
        num_per_row = int(math.ceil(math.sqrt(self.n)))
        d = self.Lx / num_per_row
        for i in range(self.n):
            self.x[i] = (i % num_per_row + 0.5) * d
            self.y[i] = (i // num_per_row + 0.5) * d

    def md_step(self):
        """Perform one Velocity-Verlet integration step."""
        fx_old = self.fx.copy()
        fy_old = self.fy.copy()
        
        # Update positions
        self.x += self.vx * self.dt + 0.5 * fx_old * self.invmass * self.dt**2
        self.y += self.vy * self.dt + 0.5 * fy_old * self.invmass * self.dt**2
        
        # PBC
        self.x %= self.Lx
        self.y %= self.Ly
        
        # New forces
        self.Epot, self.Virial = md.quick_force_calculation(
            self.x, self.y, self.fx, self.fy, self.Lx, self.Ly, self.n
        )
        
        # Update velocities
        self.vx += 0.5 * (fx_old + self.fx) * self.invmass * self.dt
        self.vy += 0.5 * (fy_old + self.fy) * self.invmass * self.dt
        
        self.Ekin = 0.5 * self.mass * np.sum(self.vx**2 + self.vy**2)

    def rescale_temperature(self, target_T):
        """Velocity rescaling thermostat."""
        current_K = 0.5 * self.mass * np.sum(self.vx**2 + self.vy**2)
        if current_K < 1e-10:
            return
        target_K = self.n * kB * target_T
        scaling_factor = math.sqrt(target_K / current_K)
        self.vx *= scaling_factor
        self.vy *= scaling_factor
        self.Ekin = target_K

    def get_temperature(self):
        """Calculate instantaneous temperature."""
        return self.Ekin / (self.n * kB)

    def get_total_energy(self):
        """Return total energy E = K + U."""
        return self.Ekin + self.Epot

    def get_pressure(self):
        """Calculate pressure using virial theorem."""
        return (self.Ekin + 0.5 * self.Virial) / self.area

    def get_heat_capacity_lebowitz(self, kin_energies):
        """
        Calculate heat capacity using Lebowitz formula for NVE.
        Cv/k_B = N / [1 - N*Var(K)/<K>²]
        """
        K_array = np.array(kin_energies)
        avg_K = np.mean(K_array)
        var_K = np.var(K_array)
        
        denominator = 1.0 - (self.n * var_K) / (avg_K**2)
        
        if denominator > 0.01:
            cv = self.n / denominator
        else:
            cv = float('inf')
        
        n_samples = len(kin_energies)
        cv_error = abs(cv) / np.sqrt(n_samples) if n_samples > 0 else 0
        
        return cv, cv_error


if __name__ == "__main__":
    print("Testing MD simulation...")
    
    sim = MDsimulator(n=64, density=0.5, T=0.85, dt=0.005)
    
    # Equilibrate
    for i in range(2000):
        sim.md_step()
        if i % 10 == 0:
            sim.rescale_temperature(0.85)
    
    # Production
    e_tot = []
    e_kin = []
    for _ in range(5000):
        sim.md_step()
        e_tot.append(sim.get_total_energy())
        e_kin.append(sim.Ekin)
    
    drift = (max(e_tot) - min(e_tot)) / abs(np.mean(e_tot)) * 100
    cv, cv_err = sim.get_heat_capacity_lebowitz(e_kin)
    
    print(f"Energy drift: {drift:.4f}%")
    print(f"Cv/N: {cv/64:.3f} ± {cv_err/64:.3f}")
