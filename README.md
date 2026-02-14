# Comparing the Sampling Efficiency of Metropolis Monte Carlo and Molecular Dynamics for 2D Lennard-Jones Fluids

This project benchmarks two foundational simulation methods -- **Metropolis Monte Carlo (MC)** and **Molecular Dynamics (MD)** -- on a 2D Lennard-Jones fluid across a range of thermodynamic state points. The goal is to determine which method produces independent samples of thermodynamic observables (energy, heat capacity) more efficiently and under what conditions.

## Sample Results

| | |
|:---:|:---:|
| ![Discretization Analysis](figures/fig1_discretization.png) | ![Energy Conservation](figures/fig2_energy_conservation.png) |
| *Fig 1. MD time-step and MC displacement tuning* | *Fig 2. NVE energy conservation* |
| ![Autocorrelation Functions](figures/fig4_acf_comparison.png) | ![Efficiency Comparison](figures/fig6_efficiency_main.png) |
| *Fig 4. Autocorrelation decay in gas vs liquid* | *Fig 6. Computational efficiency comparison* |

## Key Findings

- **Low density (gas):** MC is more efficient -- particles are weakly correlated, so random displacements decorrelate configurations quickly.
- **High density (liquid):** MD is more efficient -- collective, physically correlated motion navigates the energy landscape faster than single-particle random moves.
- **Crossover** occurs near the intermediate density range, depending on temperature.
- Both methods agree on equilibrium properties (potential energy, heat capacity) to within statistical error, validating the implementations.

## Project Structure

```
MC-vs-MD-2D-Lennard-Jones/
├── mc_simulation.py        # Metropolis MC simulation (NVT ensemble)
├── md_simulation.py        # Velocity-Verlet MD simulation (NVE ensemble)
├── force_calculator.py     # Numba-optimized LJ force calculation
├── run_analysis.py         # Full analysis suite: generates all figures & tables
├── requirements.txt
├── .gitignore
├── figures/                # Output plots (9 PNGs)
├── results/                # Numerical results and logs
│   ├── results_tables.txt
│   └── analysis_log.txt
└── docs/
    └── MC_VS_MD_project.pdf  # Full project report
```

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full analysis (generates all figures and tables)
python run_analysis.py
```

> **Note:** The full analysis takes approximately 10-20 minutes due to long production runs at multiple state points. Figures are saved to `figures/` and tables to `results/`.

## Methods

| | Monte Carlo (MC) | Molecular Dynamics (MD) |
|---|---|---|
| **Ensemble** | NVT (canonical) | NVE (microcanonical) |
| **Algorithm** | Metropolis acceptance/rejection | Velocity-Verlet integration |
| **Move** | Random single-particle displacement | Deterministic force-based |
| **Heat capacity** | Energy fluctuations: C_v = Var(U)/T^2 + Nk_B | Lebowitz formula: C_v = N / (1 - N Var(K)/\<K\>^2) |
| **Optimization** | Numba-JIT pair energy kernel | Numba-JIT force loop |

## Full Report

See [`docs/MC_VS_MD_project.pdf`](docs/MC_VS_MD_project.pdf) for the complete writeup including theoretical background, derivations, and detailed analysis.
