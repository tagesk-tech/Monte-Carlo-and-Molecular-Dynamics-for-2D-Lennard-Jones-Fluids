"""
COMPLETE FINAL PROJECT ANALYSIS SUITE
======================================

This script generates ALL figures and tables needed for the final report:
"Comparing the Sampling Efficiency of Metropolis MC and MD for 2D LJ Fluids"

OUTPUTS:
========
Figures:
  - fig1_discretization.png      : Time step (MD) and displacement (MC) analysis
  - fig2_energy_conservation.png : MD energy conservation in NVE
  - fig3_convergence.png         : Convergence to equilibrium from lattice
  - fig4_acf_comparison.png      : Autocorrelation functions (gas vs liquid)
  - fig5_tau_vs_density.png      : Decorrelation time across densities
  - fig6_efficiency_main.png     : Main efficiency comparison (bar chart)
  - fig7_heat_capacity.png       : Heat capacity validation
  - fig8_scaling.png             : Computational complexity O(N²)

Tables (in results_tables.txt):
  - Table 1: Simulation parameters
  - Table 2: Time step analysis
  - Table 3: Autocorrelation times
  - Table 4: Efficiency comparison
  - Table 5: Heat capacity results

Usage: python complete_analysis.py
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from mc_simulation import LennardJonesMC
from md_simulation import MDsimulator

# =============================================================================
# CONFIGURATION
# =============================================================================

# Use optimal parameters from your validation
MC_TARGET_ACCEPTANCE = 0.4  # 40% acceptance rate (optimal for dense systems)
MC_MAX_DISPLACEMENT = 0.15  # Will be adapted by simulation
MD_TIME_STEP = 0.005        # Good energy conservation

# System parameters
N_PARTICLES = 500
CUTOFF = 2.5

# Run lengths (increase for final results, decrease for testing)
N_EQUIL = 5000
N_PRODUCTION = 50000

# Matplotlib configuration for publication-quality figures
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
    'axes.grid': True,
    'grid.alpha': 0.3
})

# Results storage
results_log = []

def log(text):
    """Print and store result."""
    print(text)
    results_log.append(text)


# =============================================================================
# STATISTICAL FUNCTIONS
# =============================================================================

def compute_acf(series, max_lag=500):
    """Compute normalized autocorrelation function."""
    series = np.array(series)
    n = len(series)
    mean = np.mean(series)
    var = np.var(series)
    
    if var == 0 or n < max_lag:
        return np.zeros(min(max_lag, n))
    
    series_centered = series - mean
    acf_full = np.correlate(series_centered, series_centered, mode='full')
    normalization = var * np.arange(n, n - max_lag, -1)
    acf = acf_full[n-1:n-1+max_lag] / normalization
    return acf


def calculate_tau_int(series, max_lag=2000):
    """Calculate integrated autocorrelation time."""
    acf = compute_acf(series, min(max_lag, len(series)//4))
    tau = 0.5
    for k in range(1, len(acf)):
        if acf[k] <= 0:
            break
        tau += acf[k]
    return max(tau, 1.0)


def get_effective_samples(n_samples, tau):
    """Calculate effective number of independent samples."""
    return n_samples / (2 * tau)


# =============================================================================
# FIGURE 1: DISCRETIZATION ANALYSIS
# =============================================================================

def generate_fig1_discretization():
    """
    Figure 1: Analysis of discretization parameters
    Left: MD energy drift vs time step
    Right: MC acceptance rate vs displacement
    """
    log("\n" + "="*70)
    log("FIGURE 1: DISCRETIZATION ANALYSIS")
    log("="*70)
    
    N = N_PARTICLES
    rho = 0.5
    T = 0.85
    
    # --- MD: Time step analysis ---
    log("\n  MD: Testing time steps...")
    dt_values = [0.001, 0.002, 0.005, 0.008, 0.01, 0.015, 0.02]
    drifts = []
    
    for dt in dt_values:
        sim = MDsimulator(n=N, density=rho, T=T, dt=dt)
        
        # Equilibrate
        for i in range(500):
            sim.md_step()
            if i % 10 == 0:
                sim.rescale_temperature(T)
        
        # Production
        e_history = []
        for _ in range(3000):
            sim.md_step()
            e_history.append(sim.get_total_energy())
        
        e_mean = np.mean(e_history)
        drift = (max(e_history) - min(e_history)) / abs(e_mean) * 100
        drifts.append(drift)
        log(f"    dt={dt:.3f}: drift={drift:.3f}%")
    
    # --- MC: Displacement analysis ---
    log("\n  MC: Testing displacements...")
    delta_values = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.0]
    accept_rates = []
    
    for delta in delta_values:
        sim = LennardJonesMC(N=N, density=rho, T=T, max_displacement=delta, 
                            adaptive=False, target_acceptance=MC_TARGET_ACCEPTANCE)
        
        for _ in range(3000):
            sim.sweep()
        
        rate = sim.get_acceptance_rate()
        accept_rates.append(rate)
        log(f"    δ={delta:.2f}: acceptance={rate:.1f}%")
    
    # --- Create figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # MD plot
    ax1.semilogy(dt_values, drifts, 'o-', color='#E74C3C', linewidth=2, 
                 markersize=8, markerfacecolor='white', markeredgewidth=2)
    ax1.axhline(0.1, color='green', linestyle='--', alpha=0.7, label='0.1% threshold')
    ax1.axhline(1.0, color='orange', linestyle='--', alpha=0.7, label='1% threshold')
    ax1.axvline(0.005, color='blue', linestyle=':', alpha=0.7, label='Selected: Δt=0.005')
    ax1.set_xlabel('Time Step (Δt)')
    ax1.set_ylabel('Energy Drift (%)')
    ax1.set_title('MD: Energy Conservation vs Time Step')
    ax1.legend(loc='upper left')
    ax1.set_xlim(0, 0.022)
    
    # MC plot
    ax2.plot(delta_values, accept_rates, 'o-', color='#3498DB', linewidth=2,
             markersize=8, markerfacecolor='white', markeredgewidth=2)
    ax2.axhspan(30, 50, alpha=0.2, color='green', label='Optimal range (30-50%)')
    ax2.axhline(50, color='green', linestyle='--', alpha=0.5)
    ax2.axhline(30, color='green', linestyle='--', alpha=0.5)
    ax2.axvline(0.15, color='blue', linestyle=':', alpha=0.7, label='Selected: δ=0.15')
    ax2.set_xlabel('Maximum Displacement (δ)')
    ax2.set_ylabel('Acceptance Rate (%)')
    ax2.set_title('MC: Acceptance Rate vs Displacement')
    ax2.legend(loc='upper right')
    ax2.set_ylim(0, 105)
    
    plt.tight_layout()
    plt.savefig('figures/fig1_discretization.png')
    plt.close()
    log("\n  Saved: fig1_discretization.png")
    
    return {'dt_values': dt_values, 'drifts': drifts, 
            'delta_values': delta_values, 'accept_rates': accept_rates}


# =============================================================================
# FIGURE 2: ENERGY CONSERVATION
# =============================================================================

def generate_fig2_energy_conservation():
    """
    Figure 2: MD energy conservation in NVE ensemble
    Shows kinetic, potential, and total energy over time
    """
    log("\n" + "="*70)
    log("FIGURE 2: ENERGY CONSERVATION (MD)")
    log("="*70)
    
    N = N_PARTICLES
    rho = 0.5
    T = 0.85
    dt = MD_TIME_STEP
    steps = 5000
    
    md = MDsimulator(n=N, density=rho, T=T, dt=dt)
    
    # Equilibrate
    for i in range(2000):
        md.md_step()
        if i % 10 == 0:
            md.rescale_temperature(T)
    
    # Production
    times = []
    e_kin, e_pot, e_tot = [], [], []
    
    for s in range(steps):
        md.md_step()
        times.append(s * dt)
        e_kin.append(md.Ekin)
        e_pot.append(md.Epot)
        e_tot.append(md.get_total_energy())
    
    e_mean = np.mean(e_tot)
    e_std = np.std(e_tot)
    drift = (max(e_tot) - min(e_tot)) / abs(e_mean) * 100
    
    log(f"  Mean E_tot = {e_mean:.4f}")
    log(f"  Std E_tot = {e_std:.6f}")
    log(f"  Drift = {drift:.4f}%")
    
    # --- Create figure ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Full energy plot
    ax1.plot(times, e_kin, label='Kinetic', alpha=0.8, linewidth=0.8, color='#E74C3C')
    ax1.plot(times, e_pot, label='Potential', alpha=0.8, linewidth=0.8, color='#3498DB')
    ax1.plot(times, e_tot, label='Total', color='black', linewidth=1.5)
    ax1.set_xlabel('Time (reduced units)')
    ax1.set_ylabel('Energy (ε)')
    ax1.set_title(f'Energy vs Time (N={N}, ρ={rho}, dt={dt})')
    ax1.legend(loc='right')
    
    # Total energy zoom
    ax2.plot(times, e_tot, 'k-', linewidth=0.8)
    ax2.axhline(e_mean, color='red', linestyle='--', linewidth=2, 
                label=f'Mean = {e_mean:.2f}')
    ax2.fill_between(times, e_mean - 2*e_std, e_mean + 2*e_std, 
                     alpha=0.3, color='red', label=f'±2σ')
    ax2.set_xlabel('Time (reduced units)')
    ax2.set_ylabel('Total Energy (ε)')
    ax2.set_title(f'Total Energy Conservation (drift = {drift:.4f}%)')
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('figures/fig2_energy_conservation.png')
    plt.close()
    log("  Saved: fig2_energy_conservation.png")
    
    return {'drift': drift, 'e_mean': e_mean, 'e_std': e_std}


# =============================================================================
# FIGURE 3: CONVERGENCE TO EQUILIBRIUM
# =============================================================================

def generate_fig3_convergence():
    """
    Figure 3: Convergence from lattice configuration
    Compares MC and MD relaxation to equilibrium
    """
    log("\n" + "="*70)
    log("FIGURE 3: CONVERGENCE TO EQUILIBRIUM")
    log("="*70)
    
    N = N_PARTICLES
    rho = 0.3
    T = 1.0
    n_steps = 2000
    
    # MC
    log("  Running MC...")
    mc = LennardJonesMC(N=N, density=rho, T=T, max_displacement=MC_MAX_DISPLACEMENT,
                       adaptive=True, target_acceptance=MC_TARGET_ACCEPTANCE)
    mc_energies = []
    for i in range(n_steps):
        mc.sweep()
        mc_energies.append(mc.current_potential_energy / N)
    
    # MD
    log("  Running MD...")
    md = MDsimulator(n=N, density=rho, T=T, dt=MD_TIME_STEP)
    md_energies = []
    for i in range(n_steps):
        md.md_step()
        if i % 10 == 0 and i < 1000:
            md.rescale_temperature(T)
        md_energies.append(md.Epot / N)
    
    # Equilibrium values (second half)
    mc_equil = np.mean(mc_energies[n_steps//2:])
    md_equil = np.mean(md_energies[n_steps//2:])
    
    log(f"  MC equilibrium <U>/N = {mc_equil:.4f}")
    log(f"  MD equilibrium <U>/N = {md_equil:.4f}")
    
    # --- Create figure ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(md_energies, label=f'MD (final: {md_equil:.3f})', 
            alpha=0.8, color='#E74C3C', linewidth=1)
    ax.plot(mc_energies, label=f'MC (final: {mc_equil:.3f})', 
            alpha=0.8, color='#3498DB', linewidth=1)
    
    ax.axhline(md_equil, color='#E74C3C', linestyle='--', alpha=0.5)
    ax.axhline(mc_equil, color='#3498DB', linestyle='--', alpha=0.5)
    ax.axvline(n_steps//2, color='gray', linestyle=':', label='Equilibration end')
    
    ax.set_xlabel('Steps / Sweeps')
    ax.set_ylabel('Potential Energy per Particle (U/N)')
    ax.set_title(f'Convergence to Equilibrium (N={N}, ρ={rho}, T={T})')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('figures/fig3_convergence.png')
    plt.close()
    log("  Saved: fig3_convergence.png")
    
    return {'mc_equil': mc_equil, 'md_equil': md_equil}


# =============================================================================
# FIGURE 4: AUTOCORRELATION COMPARISON
# =============================================================================

def generate_fig4_acf():
    """
    Figure 4: Autocorrelation functions for gas and liquid phases
    Shows how decorrelation differs between MC and MD
    """
    log("\n" + "="*70)
    log("FIGURE 4: AUTOCORRELATION FUNCTIONS")
    log("="*70)
    
    N = N_PARTICLES
    n_steps = 10000
    max_lag = 300
    
    phases = {
        'Gas': {'rho': 0.1, 'T': 1.2},
        'Liquid': {'rho': 0.7, 'T': 0.85}
    }
    
    results = {}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, (phase, params) in enumerate(phases.items()):
        rho, T = params['rho'], params['T']
        log(f"\n  {phase} Phase (ρ={rho}, T={T})")
        
        # MC
        mc = LennardJonesMC(N=N, density=rho, T=T, max_displacement=MC_MAX_DISPLACEMENT,
                           adaptive=True, target_acceptance=MC_TARGET_ACCEPTANCE)
        for _ in range(3000):
            mc.sweep()
        mc.reset_accumulators()
        
        u_mc = []
        for _ in range(n_steps):
            mc.sweep()
            u_mc.append(mc.current_potential_energy)
        
        acf_mc = compute_acf(u_mc, max_lag)
        tau_mc = calculate_tau_int(u_mc)
        log(f"    MC: τ = {tau_mc:.1f}")
        
        # MD
        md = MDsimulator(n=N, density=rho, T=T, dt=MD_TIME_STEP)
        for i in range(3000):
            md.md_step()
            if i % 10 == 0:
                md.rescale_temperature(T)
        
        u_md = []
        for _ in range(n_steps):
            md.md_step()
            u_md.append(md.Epot)
        
        acf_md = compute_acf(u_md, max_lag)
        tau_md = calculate_tau_int(u_md)
        log(f"    MD: τ = {tau_md:.1f}")
        
        results[phase] = {'tau_mc': tau_mc, 'tau_md': tau_md}
        
        # Plot
        ax = axes[idx]
        lags = np.arange(len(acf_mc))
        ax.plot(lags, acf_mc, label=f'MC (τ={tau_mc:.1f})', color='#3498DB', linewidth=2)
        ax.plot(lags, acf_md, label=f'MD (τ={tau_md:.1f})', color='#E74C3C', linewidth=2)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.axhline(1/np.e, color='gray', linestyle='--', alpha=0.7, label='1/e decay')
        ax.set_xlabel('Lag (sweeps / steps)')
        ax.set_ylabel('Autocorrelation C(τ)')
        ax.set_title(f'{phase} Phase (ρ={rho}, T={T})')
        ax.legend()
        ax.set_xlim(0, 200)
        ax.set_ylim(-0.2, 1.1)
    
    plt.tight_layout()
    plt.savefig('figures/fig4_acf_comparison.png')
    plt.close()
    log("\n  Saved: fig4_acf_comparison.png")
    
    return results


# =============================================================================
# FIGURE 5: TAU VS DENSITY
# =============================================================================

def generate_fig5_tau_density():
    """
    Figure 5: Autocorrelation time vs density
    Shows the crossover from MC-efficient to MD-efficient
    """
    log("\n" + "="*70)
    log("FIGURE 5: DECORRELATION TIME VS DENSITY")
    log("="*70)
    
    N = N_PARTICLES
    T = 0.85
    n_steps = 8000
    densities = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    
    tau_mc_list, tau_md_list = [], []
    
    log(f"\n  {'ρ':<8} {'MC τ':<12} {'MD τ':<12} {'Winner'}")
    log(f"  {'-'*45}")
    
    for rho in densities:
        # MC
        mc = LennardJonesMC(N=N, density=rho, T=T, max_displacement=MC_MAX_DISPLACEMENT,
                           adaptive=True, target_acceptance=MC_TARGET_ACCEPTANCE)
        for _ in range(3000):
            mc.sweep()
        mc.reset_accumulators()
        
        u_mc = []
        for _ in range(n_steps):
            mc.sweep()
            u_mc.append(mc.current_potential_energy)
        tau_mc = calculate_tau_int(u_mc)
        tau_mc_list.append(tau_mc)
        
        # MD
        md = MDsimulator(n=N, density=rho, T=T, dt=MD_TIME_STEP)
        for i in range(3000):
            md.md_step()
            if i % 10 == 0:
                md.rescale_temperature(T)
        
        u_md = []
        for _ in range(n_steps):
            md.md_step()
            u_md.append(md.Epot)
        tau_md = calculate_tau_int(u_md)
        tau_md_list.append(tau_md)
        
        winner = "MC" if tau_mc < tau_md else "MD"
        log(f"  {rho:<8.2f} {tau_mc:<12.1f} {tau_md:<12.1f} {winner}")
    
    # --- Create figure ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(densities, tau_mc_list, 'o-', label='MC (sweeps)', 
            color='#3498DB', linewidth=2, markersize=10)
    ax.plot(densities, tau_md_list, 's-', label='MD (steps)', 
            color='#E74C3C', linewidth=2, markersize=10)
    
    # Find crossover
    for i in range(len(densities)-1):
        if (tau_mc_list[i] < tau_md_list[i]) != (tau_mc_list[i+1] < tau_md_list[i+1]):
            ax.axvline((densities[i] + densities[i+1])/2, color='gray', 
                      linestyle=':', alpha=0.7, label='Crossover')
            break
    
    ax.set_xlabel('Density (ρ)')
    ax.set_ylabel('Autocorrelation Time τ (lower is better)')
    ax.set_title(f'Decorrelation Time vs Density (N={500}, T={T})')
    ax.legend()
    
    # Add annotations
    ax.annotate('MC more\nefficient', xy=(0.1, max(tau_mc_list)*0.7),
               fontsize=11, color='#3498DB', ha='center')
    ax.annotate('MD more\nefficient', xy=(0.75, min(tau_md_list)*1.5),
               fontsize=11, color='#E74C3C', ha='center')
    
    plt.tight_layout()
    plt.savefig('figures/fig5_tau_vs_density.png')
    plt.close()
    log("\n  Saved: fig5_tau_vs_density.png")
    
    return {'densities': densities, 'tau_mc': tau_mc_list, 'tau_md': tau_md_list}


# =============================================================================
# FIGURE 6: MAIN EFFICIENCY COMPARISON
# =============================================================================

def generate_fig6_efficiency():
    """
    Figure 6: Main efficiency comparison
    Bar chart showing "Time to 1% C_v error" for MC vs MD
    """
    log("\n" + "="*70)
    log("FIGURE 6: EFFICIENCY COMPARISON (C_v)")
    log("="*70)
    
    N = N_PARTICLES
    n_production = N_PRODUCTION
    
    states = [
        ('Dilute Gas', 0.1, 1.2),
        ('Moderate Liquid', 0.5, 0.85),
        ('Dense Liquid', 0.8, 0.85)
    ]
    
    results = []
    
    for state_name, rho, T in states:
        log(f"\n  {state_name} (ρ={rho}, T={T})")
        
        # === MC ===
        mc = LennardJonesMC(N=N, density=rho, T=T, max_displacement=MC_MAX_DISPLACEMENT,
                           adaptive=True, target_acceptance=MC_TARGET_ACCEPTANCE)
        
        # Warmup and equilibration
        for _ in range(100):
            mc.sweep()
        for _ in range(N_EQUIL):
            mc.sweep()
        mc.reset_accumulators()
        
        # Production with timing
        t_start = time.perf_counter()
        energies_mc = []
        for _ in range(n_production):
            mc.sweep()
            energies_mc.append(mc.current_potential_energy)
        t_mc = time.perf_counter() - t_start
        
        energies_mc = np.array(energies_mc)
        var_U = np.var(energies_mc)
        cv_mc = (var_U / (T**2) + N) / N
        tau_mc = calculate_tau_int(energies_mc)
        n_eff_mc = get_effective_samples(n_production, tau_mc)
        
        # Error and time for 1%
        cv_err_mc = np.sqrt(2 * var_U**2 / max(n_eff_mc, 1)) / (T**2) / N
        rel_err_mc = cv_err_mc / cv_mc
        time_per_sweep = t_mc / n_production
        time_for_1pct_mc = n_production * (rel_err_mc / 0.01)**2 * time_per_sweep
        
        log(f"    MC: C_v/N={cv_mc:.4f}±{cv_err_mc:.4f}, τ={tau_mc:.1f}, t_1%={time_for_1pct_mc:.1f}s")
        
        # === MD ===
        md = MDsimulator(n=N, density=rho, T=T, dt=MD_TIME_STEP)
        
        # Warmup
        for _ in range(100):
            md.md_step()
        for i in range(N_EQUIL):
            md.md_step()
            if i % 10 == 0:
                md.rescale_temperature(T)
        
        # Production
        t_start = time.perf_counter()
        kin_energies = []
        for _ in range(n_production):
            md.md_step()
            kin_energies.append(md.Ekin)
        t_md = time.perf_counter() - t_start
        
        kin_energies = np.array(kin_energies)
        avg_K = np.mean(kin_energies)
        var_K = np.var(kin_energies)
        denom = 1.0 - (N * var_K) / (avg_K**2)
        cv_md = (N / denom) / N if denom > 0.01 else float('inf')
        tau_md = calculate_tau_int(kin_energies)
        n_eff_md = get_effective_samples(n_production, tau_md)
        
        cv_err_md = cv_md / np.sqrt(max(n_eff_md, 1)) * 2
        rel_err_md = cv_err_md / cv_md if cv_md > 0 else 1
        time_per_step = t_md / n_production
        time_for_1pct_md = n_production * (rel_err_md / 0.01)**2 * time_per_step
        
        log(f"    MD: C_v/N={cv_md:.4f}±{cv_err_md:.4f}, τ={tau_md:.1f}, t_1%={time_for_1pct_md:.1f}s")
        
        winner = "MC" if time_for_1pct_mc < time_for_1pct_md else "MD"
        speedup = max(time_for_1pct_mc, time_for_1pct_md) / max(min(time_for_1pct_mc, time_for_1pct_md), 0.01)
        log(f"    WINNER: {winner} ({speedup:.1f}× faster)")
        
        results.append({
            'state': state_name, 'rho': rho, 'T': T,
            'cv_mc': cv_mc, 'cv_mc_err': cv_err_mc, 'tau_mc': tau_mc,
            'time_mc': time_for_1pct_mc,
            'cv_md': cv_md, 'cv_md_err': cv_err_md, 'tau_md': tau_md,
            'time_md': time_for_1pct_md,
            'winner': winner, 'speedup': speedup
        })
    
    # --- Create figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(len(states))
    width = 0.35
    
    # Left: Time for 1% error (log scale)
    mc_times = [r['time_mc'] for r in results]
    md_times = [r['time_md'] for r in results]
    
    bars1 = ax1.bar(x - width/2, mc_times, width, label='MC', color='#3498DB', alpha=0.8)
    bars2 = ax1.bar(x + width/2, md_times, width, label='MD', color='#E74C3C', alpha=0.8)
    
    ax1.set_yscale('log')
    ax1.set_ylabel('Time for 1% C_v Error (seconds)')
    ax1.set_xlabel('Thermodynamic State')
    ax1.set_title('Computational Efficiency: Time to Achieve 1% Precision')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s[0]}\n(ρ={s[1]})" for s in states])
    ax1.legend()
    
    # Add winner annotations
    for i, r in enumerate(results):
        winner_bar = bars1[i] if r['winner'] == 'MC' else bars2[i]
        ax1.annotate(f'{r["speedup"]:.0f}×', 
                    xy=(winner_bar.get_x() + winner_bar.get_width()/2, winner_bar.get_height()),
                    xytext=(0, 5), textcoords='offset points',
                    ha='center', fontsize=10, fontweight='bold',
                    color='#3498DB' if r['winner'] == 'MC' else '#E74C3C')
    
    # Right: Heat capacity values with error bars
    mc_cvs = [r['cv_mc'] for r in results]
    md_cvs = [r['cv_md'] for r in results]
    mc_errs = [r['cv_mc_err'] for r in results]
    md_errs = [r['cv_md_err'] for r in results]
    
    ax2.bar(x - width/2, mc_cvs, width, yerr=mc_errs, label='MC (NVT)', 
            color='#3498DB', alpha=0.8, capsize=5)
    ax2.bar(x + width/2, md_cvs, width, yerr=md_errs, label='MD (NVE/Lebowitz)',
            color='#E74C3C', alpha=0.8, capsize=5)
    ax2.axhline(1.0, color='gray', linestyle='--', alpha=0.7, label='Ideal gas (2D)')
    
    ax2.set_ylabel('Heat Capacity C_v/N (units of k_B)')
    ax2.set_xlabel('Thermodynamic State')
    ax2.set_title('Heat Capacity Validation: MC vs MD Agreement')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s[0]}\n(ρ={s[1]})" for s in states])
    ax2.legend()
    ax2.set_ylim(0, max(max(mc_cvs), max(md_cvs)) * 1.3)
    
    plt.tight_layout()
    plt.savefig('figures/fig6_efficiency_main.png')
    plt.close()
    log("\n  Saved: fig6_efficiency_main.png")
    
    return results


# =============================================================================
# FIGURE 7: HEAT CAPACITY DETAILED
# =============================================================================

def generate_fig7_heat_capacity():
    """
    Figure 7: Detailed heat capacity comparison
    Shows C_v vs density for both methods
    """
    log("\n" + "="*70)
    log("FIGURE 7: HEAT CAPACITY VS DENSITY")
    log("="*70)
    
    N = N_PARTICLES
    T = 0.85
    n_steps = 15000
    densities = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    
    cv_mc_list, cv_md_list = [], []
    cv_mc_err_list, cv_md_err_list = [], []
    
    log(f"\n  {'ρ':<8} {'MC C_v/N':<15} {'MD C_v/N':<15}")
    log(f"  {'-'*45}")
    
    for rho in densities:
        # MC
        mc = LennardJonesMC(N=N, density=rho, T=T, max_displacement=MC_MAX_DISPLACEMENT,
                           adaptive=True, target_acceptance=MC_TARGET_ACCEPTANCE)
        for _ in range(5000):
            mc.sweep()
        mc.reset_accumulators()
        
        energies = []
        for _ in range(n_steps):
            mc.sweep()
            energies.append(mc.current_potential_energy)
        
        energies = np.array(energies)
        var_U = np.var(energies)
        cv_mc = (var_U / (T**2) + N) / N
        tau = calculate_tau_int(energies)
        n_eff = get_effective_samples(n_steps, tau)
        cv_mc_err = np.sqrt(2 * var_U**2 / max(n_eff, 1)) / (T**2) / N
        
        cv_mc_list.append(cv_mc)
        cv_mc_err_list.append(cv_mc_err)
        
        # MD
        md = MDsimulator(n=N, density=rho, T=T, dt=MD_TIME_STEP)
        for i in range(5000):
            md.md_step()
            if i % 10 == 0:
                md.rescale_temperature(T)
        
        kin_energies = []
        for _ in range(n_steps):
            md.md_step()
            kin_energies.append(md.Ekin)
        
        kin_energies = np.array(kin_energies)
        avg_K = np.mean(kin_energies)
        var_K = np.var(kin_energies)
        denom = 1.0 - (N * var_K) / (avg_K**2)
        cv_md = (N / denom) / N if denom > 0.01 else 2.0
        tau_md = calculate_tau_int(kin_energies)
        n_eff_md = get_effective_samples(n_steps, tau_md)
        cv_md_err = cv_md / np.sqrt(max(n_eff_md, 1)) * 2
        
        cv_md_list.append(cv_md)
        cv_md_err_list.append(cv_md_err)
        
        log(f"  {rho:<8.2f} {cv_mc:.4f}±{cv_mc_err:.4f}   {cv_md:.4f}±{cv_md_err:.4f}")
    
    # --- Create figure ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.errorbar(densities, cv_mc_list, yerr=cv_mc_err_list, fmt='o-',
               label='MC (NVT)', color='#3498DB', linewidth=2, 
               markersize=8, capsize=4)
    ax.errorbar(densities, cv_md_list, yerr=cv_md_err_list, fmt='s-',
               label='MD (NVE/Lebowitz)', color='#E74C3C', linewidth=2,
               markersize=8, capsize=4)
    ax.axhline(1.0, color='gray', linestyle='--', alpha=0.7, label='Ideal gas (2D)')
    
    ax.set_xlabel('Density (ρ)')
    ax.set_ylabel('Heat Capacity C_v/N (units of k_B)')
    ax.set_title(f'Heat Capacity vs Density (N={500}, T={T})')
    ax.legend()
    ax.set_ylim(0.8, max(max(cv_mc_list), max(cv_md_list)) * 1.2)
    
    plt.tight_layout()
    plt.savefig('figures/fig7_heat_capacity.png')
    plt.close()
    log("\n  Saved: fig7_heat_capacity.png")
    
    return {'densities': densities, 'cv_mc': cv_mc_list, 'cv_md': cv_md_list}


# =============================================================================
# FIGURE 8: COMPUTATIONAL SCALING
# =============================================================================

def generate_fig8_scaling():
    """
    Figure 8: Computational complexity scaling
    Shows O(N²) scaling for both methods
    """
    log("\n" + "="*70)
    log("FIGURE 8: COMPUTATIONAL SCALING")
    log("="*70)
    
    rho = 0.5
    T = 0.85
    n_test = 500
    N_values = [16, 25, 36, 49, 64, 81, 100, 144, 196, 256, 400, 576, 900, 1024, 2048, 4096, 8192, 16384, 32768]
    
    mc_times, md_times = [], []
    
    log(f"\n  {'N':<8} {'MC time (s)':<15} {'MD time (s)':<15}")
    log(f"  {'-'*45}")
    
    for N in N_values:
        # MC timing
        mc = LennardJonesMC(N=N, density=rho, T=T, max_displacement=MC_MAX_DISPLACEMENT,
                           adaptive=True, target_acceptance=MC_TARGET_ACCEPTANCE)
        for _ in range(100):  # Warmup
            mc.sweep()
        
        t_start = time.perf_counter()
        for _ in range(n_test):
            mc.sweep()
        t_mc = time.perf_counter() - t_start
        mc_times.append(t_mc)
        
        # MD timing
        md = MDsimulator(n=N, density=rho, T=T, dt=MD_TIME_STEP)
        for _ in range(100):  # Warmup
            md.md_step()
        
        t_start = time.perf_counter()
        for _ in range(n_test):
            md.md_step()
        t_md = time.perf_counter() - t_start
        md_times.append(t_md)
        
        log(f"  {N:<8} {t_mc:<15.4f} {t_md:<15.4f}")
    
    # Fit power law
    log_N = np.log(N_values)
    log_mc = np.log(mc_times)
    log_md = np.log(md_times)
    
    slope_mc, _ = np.polyfit(log_N, log_mc, 1)
    slope_md, _ = np.polyfit(log_N, log_md, 1)
    
    log(f"\n  MC scaling exponent: {slope_mc:.2f}")
    log(f"  MD scaling exponent: {slope_md:.2f}")
    log(f"  (Expected: 2.0 for O(N²))")
    
    # --- Create figure ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.loglog(N_values, mc_times, 'o-', label=f'MC (slope={slope_mc:.2f})',
             color='#3498DB', linewidth=2, markersize=8)
    ax.loglog(N_values, md_times, 's-', label=f'MD (slope={slope_md:.2f})',
             color='#E74C3C', linewidth=2, markersize=8)
    
    # Reference O(N²) line
    N_ref = np.array([N_values[0], N_values[-1]])
    t_ref = mc_times[0] * (N_ref / N_values[0])**2
    ax.loglog(N_ref, t_ref, 'k--', alpha=0.5, label='O(N²) reference')
    
    ax.set_xlabel('Number of Particles (N)')
    ax.set_ylabel('Wall-Clock Time (seconds)')
    ax.set_title(f'Computational Scaling ({n_test} steps/sweeps)')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('figures/fig8_scaling.png')
    plt.close()
    log("\n  Saved: fig8_scaling.png")
    
    return {'N_values': N_values, 'mc_times': mc_times, 'md_times': md_times,
            'slope_mc': slope_mc, 'slope_md': slope_md}


# =============================================================================
# GENERATE TABLES
# =============================================================================

def generate_tables(all_results):
    """Generate LaTeX-style tables for the report."""
    
    log("\n" + "="*70)
    log("GENERATING TABLES")
    log("="*70)
    
    with open('results/results_tables.txt', 'w') as f:
        # Table 1: Simulation Parameters
        f.write("TABLE 1: SIMULATION PARAMETERS\n")
        f.write("=" * 50 + "\n")
        f.write(f"{'Parameter':<30} {'Value':<20}\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Number of particles N':<30} {N_PARTICLES:<20}\n")
        f.write(f"{'MD time step Δt':<30} {MD_TIME_STEP:<20}\n")
        f.write(f"{'MC target acceptance':<30} {MC_TARGET_ACCEPTANCE*100:.0f}%{'':<15}\n")
        f.write(f"{'Cutoff radius r_c':<30} {CUTOFF}σ{'':<17}\n")
        f.write(f"{'Equilibration steps':<30} {N_EQUIL:<20}\n")
        f.write(f"{'Production steps':<30} {N_PRODUCTION:<20}\n")
        f.write("\n\n")
        
        # Table 2: Time Step Analysis
        if 'discretization' in all_results:
            f.write("TABLE 2: MD TIME STEP ANALYSIS\n")
            f.write("=" * 40 + "\n")
            f.write(f"{'Δt':<12} {'Energy Drift (%)':<20}\n")
            f.write("-" * 40 + "\n")
            for dt, drift in zip(all_results['discretization']['dt_values'],
                                all_results['discretization']['drifts']):
                f.write(f"{dt:<12.3f} {drift:<20.4f}\n")
            f.write("\n\n")
        
        # Table 3: Autocorrelation Times
        if 'tau_density' in all_results:
            f.write("TABLE 3: AUTOCORRELATION TIME VS DENSITY\n")
            f.write("=" * 55 + "\n")
            f.write(f"{'ρ':<10} {'MC τ (sweeps)':<15} {'MD τ (steps)':<15} {'Winner':<10}\n")
            f.write("-" * 55 + "\n")
            for i, rho in enumerate(all_results['tau_density']['densities']):
                tau_mc = all_results['tau_density']['tau_mc'][i]
                tau_md = all_results['tau_density']['tau_md'][i]
                winner = "MC" if tau_mc < tau_md else "MD"
                f.write(f"{rho:<10.2f} {tau_mc:<15.1f} {tau_md:<15.1f} {winner:<10}\n")
            f.write("\n\n")
        
        # Table 4: Efficiency Comparison
        if 'efficiency' in all_results:
            f.write("TABLE 4: EFFICIENCY COMPARISON (Time for 1% C_v Error)\n")
            f.write("=" * 80 + "\n")
            f.write(f"{'State':<20} {'ρ':<6} {'MC Time (s)':<15} {'MD Time (s)':<15} {'Winner':<10} {'Speedup':<10}\n")
            f.write("-" * 80 + "\n")
            for r in all_results['efficiency']:
                f.write(f"{r['state']:<20} {r['rho']:<6.1f} {r['time_mc']:<15.1f} "
                       f"{r['time_md']:<15.1f} {r['winner']:<10} {r['speedup']:<10.1f}×\n")
            f.write("\n\n")
        
        # Table 5: Heat Capacity Results
        if 'efficiency' in all_results:
            f.write("TABLE 5: HEAT CAPACITY RESULTS\n")
            f.write("=" * 70 + "\n")
            f.write(f"{'State':<20} {'MC C_v/N':<18} {'MD C_v/N':<18} {'Ideal':<10}\n")
            f.write("-" * 70 + "\n")
            for r in all_results['efficiency']:
                f.write(f"{r['state']:<20} {r['cv_mc']:.4f}±{r['cv_mc_err']:.4f}   "
                       f"{r['cv_md']:.4f}±{r['cv_md_err']:.4f}   {'1.0':<10}\n")
            f.write("\n")
    
    log("  Saved: results_tables.txt")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  COMPLETE FINAL PROJECT ANALYSIS")
    print("  MC vs MD Efficiency for 2D Lennard-Jones Fluid")
    print("=" * 70)
    print(f"\n  Configuration:")
    print(f"    N = {N_PARTICLES} particles")
    print(f"    MC target acceptance = {MC_TARGET_ACCEPTANCE*100:.0f}%")
    print(f"    MD time step = {MD_TIME_STEP}")
    print(f"    Production runs = {N_PRODUCTION} steps/sweeps")
    print("\n  Generating figures and tables...")
    print("  (This may take 10-20 minutes)\n")
    
    start_time = time.time()
    all_results = {}
    
    # Generate all figures
    #all_results['discretization'] = generate_fig1_discretization()
    #all_results['energy_conservation'] = generate_fig2_energy_conservation()
    #all_results['convergence'] = generate_fig3_convergence()
    #all_results['acf'] = generate_fig4_acf()
    #all_results['tau_density'] = generate_fig5_tau_density()
    #all_results['efficiency'] = generate_fig6_efficiency()
    #all_results['heat_capacity'] = generate_fig7_heat_capacity()
    all_results['scaling'] = generate_fig8_scaling()
    
    # Generate tables
    generate_tables(all_results)
    
    # Final summary
    total_time = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("  ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\n  Total runtime: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    print("\n  Generated files:")
    print("    Figures:")
    print("      - fig1_discretization.png")
    print("      - fig2_energy_conservation.png")
    print("      - fig3_convergence.png")
    print("      - fig4_acf_comparison.png")
    print("      - fig5_tau_vs_density.png")
    print("      - fig6_efficiency_main.png")
    print("      - fig7_heat_capacity.png")
    print("      - fig8_scaling.png")
    print("    Tables:")
    print("      - results_tables.txt")
    print("\n" + "=" * 70)
    
    # Save full log
    with open('results/analysis_log.txt', 'w') as f:
        f.write('\n'.join(results_log))
    print("  Full log saved to: analysis_log.txt")
    print("=" * 70)