"""
Monte Carlo Simulation for 2D Lennard-Jones Fluid
==================================================
Implements the Metropolis algorithm for the canonical (NVT) ensemble.

Key features:
- Shifted and truncated LJ potential for energy continuity
- Efficient single-particle energy calculation using Numba
- Adaptive displacement for optimal acceptance rate (target: 30-50%)
- Heat capacity via fluctuation formula: Cv = <(δU)²>/T² + Nk_B

References:
- Metropolis et al. (1953), J. Chem. Phys. 21, 1087
- Frenkel & Smit, "Understanding Molecular Simulation" Ch. 3
- Gould, Tobochnik & Christian, "Computer Simulation Methods" Ch. 15
"""

import numpy as np
from numba import jit

# ==============================================================================
# NUMBA-OPTIMIZED KERNELS
# ==============================================================================

@jit(nopython=True)
def calculate_single_particle_energy(pos_i, all_positions, idx_i, L, r_cut_sq, epsilon, e_cut):
    """
    Calculates interaction energy of particle i with all other particles.
    
    This is the key efficiency advantage of MC: only O(N) operations per move,
    compared to MD's O(N²) per step.
    """
    energy = 0.0
    n = len(all_positions)
    
    for j in range(n):
        if idx_i == j: 
            continue
        
        # Distance calculation with minimum image convention
        dx = pos_i[0] - all_positions[j, 0]
        dy = pos_i[1] - all_positions[j, 1]
        
        # Minimum Image Convention (Eq. 8.2 in text)
        dx = dx - L * round(dx / L)
        dy = dy - L * round(dy / L)
        
        r2 = dx*dx + dy*dy
        
        if r2 < r_cut_sq:
            if r2 < 1e-12:
                # Overlap protection
                energy += 1e10
            else:
                r2inv = 1.0 / r2
                r6inv = r2inv * r2inv * r2inv
                # Shifted LJ potential: U(r) - U(r_cut)
                energy += 4.0 * epsilon * (r6inv * r6inv - r6inv) - e_cut
            
    return energy


@jit(nopython=True)
def calculate_total_energy_numba(positions, L, r_cut_sq, epsilon, e_cut):
    """
    Calculates total system potential energy.
    Only called during initialization.
    """
    n = len(positions)
    total_energy = 0.0
    
    for i in range(n):
        for j in range(i + 1, n):
            dx = positions[i, 0] - positions[j, 0]
            dy = positions[i, 1] - positions[j, 1]
            
            dx = dx - L * round(dx / L)
            dy = dy - L * round(dy / L)
            r2 = dx*dx + dy*dy
            
            if r2 < r_cut_sq:
                if r2 < 1e-12:
                    total_energy += 1e10
                else:
                    r2inv = 1.0 / r2
                    r6inv = r2inv * r2inv * r2inv
                    total_energy += 4.0 * epsilon * (r6inv * r6inv - r6inv) - e_cut
                    
    return total_energy


# ==============================================================================
# MAIN MC CLASS
# ==============================================================================

class LennardJonesMC:
    """
    Metropolis Monte Carlo simulation for 2D Lennard-Jones fluid.
    
    Samples the canonical (NVT) ensemble using the Metropolis algorithm:
    P_accept = min(1, exp(-β ΔE))
    
    Parameters:
    -----------
    N : int
        Number of particles
    density : float
        Reduced density ρ* = Nσ²/V (2D)
    T : float
        Reduced temperature T* = k_B T / ε
    max_displacement : float
        Maximum displacement in each direction (will be adapted if adaptive=True)
    adaptive : bool
        If True, automatically adjust displacement to achieve target acceptance rate
    target_acceptance : float
        Target acceptance rate (default: 0.4 = 40%, optimal for dense systems)
    """
    
    def __init__(self, N, density, T, max_displacement=0.1, adaptive=True, target_acceptance=0.4):
        self.N = N
        self.density = density
        self.T = T
        self.delta = max_displacement
        self.beta = 1.0 / T
        self.adaptive = adaptive
        self.target_acceptance = target_acceptance
        
        # Box length for 2D: L = sqrt(N/ρ)
        self.L = (N / density) ** 0.5 
        
        # LJ parameters (reduced units: ε = σ = 1)
        self.epsilon = 1.0
        self.sigma = 1.0
        self.r_cut = 2.5 * self.sigma
        self.r_cut_sq = self.r_cut ** 2
        
        # Precompute energy shift at cutoff
        sr_c = self.sigma / self.r_cut
        self.e_cut = 4.0 * self.epsilon * (sr_c**12 - sr_c**6)
        
        # Initialize positions on lattice
        self.init_lattice()
        
        # Calculate initial total energy
        self.current_potential_energy = calculate_total_energy_numba(
            self.positions, self.L, self.r_cut_sq, self.epsilon, self.e_cut
        )
        
        # Accumulators for thermodynamic averages
        self.energy_accumulator = 0.0
        self.energy_sq_accumulator = 0.0
        self.accepted_moves = 0
        self.total_moves = 0
        
        # For adaptive displacement
        self.moves_since_adjust = 0
        self.accepts_since_adjust = 0
        self.adjust_interval = 100

    def init_lattice(self):
        """Initialize particles on a square lattice."""
        self.positions = np.zeros((self.N, 2))
        
        num_per_row = int(np.ceil(np.sqrt(self.N)))
        d = self.L / num_per_row
        
        for i in range(self.N):
            self.positions[i, 0] = (i % num_per_row + 0.5) * d
            self.positions[i, 1] = (i // num_per_row + 0.5) * d

    def step(self):
        """
        Perform one MC trial move (Metropolis algorithm).
        """
        # 1. Pick random particle
        i = np.random.randint(self.N)
        old_pos = self.positions[i].copy()
        
        # 2. Trial move: uniform displacement in [-δ, δ]²
        displacement = (np.random.rand(2) - 0.5) * 2 * self.delta
        new_pos = (old_pos + displacement) % self.L
        
        # 3. Calculate energy change
        energy_old = calculate_single_particle_energy(
            old_pos, self.positions, i, self.L, self.r_cut_sq, self.epsilon, self.e_cut
        )
        
        energy_new = calculate_single_particle_energy(
            new_pos, self.positions, i, self.L, self.r_cut_sq, self.epsilon, self.e_cut
        )
        
        dE = energy_new - energy_old

        # 4. Metropolis acceptance criterion
        if dE <= 0 or np.random.rand() < np.exp(-self.beta * dE):
            self.positions[i] = new_pos
            self.current_potential_energy += dE
            self.accepted_moves += 1
            self.accepts_since_adjust += 1
        
        self.total_moves += 1
        self.moves_since_adjust += 1
        
        # Accumulate for averages
        self.energy_accumulator += self.current_potential_energy
        self.energy_sq_accumulator += self.current_potential_energy ** 2
        
        # Adaptive displacement adjustment
        if self.adaptive and self.moves_since_adjust >= self.adjust_interval:
            self._adjust_displacement()

    def _adjust_displacement(self):
        """Adjust displacement to achieve target acceptance rate (30-50% optimal)."""
        if self.moves_since_adjust == 0:
            return
            
        current_rate = self.accepts_since_adjust / self.moves_since_adjust
        
        if current_rate > self.target_acceptance + 0.05:
            self.delta *= 1.1
        elif current_rate < self.target_acceptance - 0.05:
            self.delta *= 0.9
        
        # Clamp to reasonable range
        self.delta = max(0.01, min(self.delta, self.L / 4))
        
        self.moves_since_adjust = 0
        self.accepts_since_adjust = 0

    def sweep(self):
        """Perform one MC sweep (N trial moves)."""
        for _ in range(self.N):
            self.step()

    def get_acceptance_rate(self):
        """Return current acceptance rate as a percentage."""
        if self.total_moves == 0:
            return 0.0
        return self.accepted_moves / self.total_moves * 100

    def get_instantaneous_energy(self):
        """Returns (U, K, E) tuple."""
        U = self.current_potential_energy
        K = self.N * self.T  # 2D: K = N * k_B * T
        return U, K, U + K

    def get_heat_capacity(self):
        """
        Calculate heat capacity using NVT fluctuation formula.
        Cv = Var(U)/T² + N (in units of k_B, for 2D)
        """
        if self.total_moves == 0:
            return 0
            
        avg_U = self.energy_accumulator / self.total_moves
        avg_U_sq = self.energy_sq_accumulator / self.total_moves
        var_U = avg_U_sq - avg_U**2
        
        cv_fluctuation = var_U / (self.T**2)
        cv_ideal = self.N
        
        return cv_fluctuation + cv_ideal

    def reset_accumulators(self):
        """Reset all accumulators for a fresh production run."""
        self.energy_accumulator = 0.0
        self.energy_sq_accumulator = 0.0
        self.accepted_moves = 0
        self.total_moves = 0
        self.moves_since_adjust = 0
        self.accepts_since_adjust = 0


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    print("Testing MC simulation with adaptive displacement...")
    
    N = 64
    rho = 0.5
    T = 0.85
    
    sim = LennardJonesMC(N=N, density=rho, T=T, max_displacement=0.5, adaptive=True)
    
    # Equilibration
    print("Equilibrating...")
    for _ in range(100):
        sim.sweep()
    
    print(f"Final displacement: δ = {sim.delta:.4f}")
    print(f"Acceptance rate: {sim.get_acceptance_rate():.1f}%")
    
    # Reset and production
    sim.reset_accumulators()
    
    energies = []
    print("Production run...")
    for i in range(500):
        sim.sweep()
        U, K, E = sim.get_instantaneous_energy()
        energies.append(U / N)
    
    print(f"\nFinal acceptance rate: {sim.get_acceptance_rate():.1f}%")
    print(f"Mean U/N: {np.mean(energies):.4f} ± {np.std(energies)/np.sqrt(len(energies)):.4f}")
    print(f"Cv/N: {sim.get_heat_capacity()/N:.3f}")
