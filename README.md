# Unsupervised-Window Phase Classification of the 2D Ising Model with a $\mathbb{Z}_2$-Symmetric CNN

A physics-informed machine learning pipeline that generates equilibrium spin configurations of the 2D ferromagnetic Ising model via Metropolis Monte Carlo and trains a Convolutional Neural Network (CNN) to identify the ferromagnetic-to-paramagnetic phase transition and estimate the critical temperature $T_c$ without seeing configurations near criticality.

## Methodology

1. **Metropolis Monte Carlo Simulation (`Cell 1`)**
   - Simulates a $32 \times 32$ square Ising lattice ($J = 1, k_B = 1$) with periodic boundary conditions across 32 temperatures in $T \in [1.5, 3.5]$ ($100$ equilibrium snapshots per temperature, $3{,}200$ total).
   - Uses warm-start annealing and thermalization burn-in sweeps to ensure Boltzmann equilibrium.

2. **Symmetry-Enforced CNN Classifier (`Cell 2`)**
   - **Critical-Window Holdout:** Trains exclusively on deep-phase snapshots ($T < 2.0$ labeled `1` / Ordered, $T > 2.5$ labeled `0` / Disordered), far away from the critical region $T \in [2.0, 2.5]$ ($800$ grids).
   - **Physical Inductive Biases:** Uses circular padding (`padding_mode="circular"`) keeping in mind toroidal boundary conditions and on-the-fly random $\mathbb{Z}_2$ global spin flips ($s_i \to -s_i$) during training so the network learns local domain-wall correlations rather than incorrect sign-dependent magnetization shortcuts.
   - **Critical Temperature Extraction:** Evaluates the trained model across all $32$ temperatures and extracts $T_c^{\text{CNN}}$ via linear interpolation of the $\bar{P}(\text{Ordered}) = 0.5$ crossing, comparing with Onsager's exact infinite-lattice result $T_c = \frac{2}{\ln(1+\sqrt{2})} \approx 2.269$.

3. **Statistical Mechanics Benchmark (`Cell 3`)**
   - Computes exact per-snapshot and ensemble-averaged order parameter $\langle |m| \rangle$, energy per spin $\langle e \rangle$, magnetic susceptibility $\chi(T) = \beta N (\langle |m|^2 \rangle - \langle |m| \rangle^2)$, and specific heat $C_v(T) = \beta^2 N (\langle e^2 \rangle - \langle e \rangle^2)$, and exports the 32-temperature summary to `ising_summary.csv`.

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook ising_phase_cnn.ipynb