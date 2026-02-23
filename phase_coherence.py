"""
Phase Coherence — Tc estimation from reaction-diffusion on T^3.

The superconducting order parameter F evolves as:
  dF/dt = D * laplacian(F) - gamma * F

where:
  D = tanh(delta_h) = 0.834  (spatial coherence / diffusion)
  gamma = sech(delta_h) = 0.551  (order parameter decay)

Tc is the temperature at which coherence drops below threshold.

Calibrated against NbRe (Tc = 7.0 K).

Author: Justin Wayman
"""

import sys, io
import numpy as np
from utc_constants import *


# ═══════════════════════════════════════════════════════════════
#  REACTION-DIFFUSION ON T^3
# ═══════════════════════════════════════════════════════════════

class PhaseField:
    """Order parameter field on a discrete T^3 grid with periodic BCs."""

    def __init__(self, grid_size=16):
        self.N = grid_size
        # Initialize with uniform order parameter
        self.field = np.ones((self.N, self.N, self.N), dtype=np.float64)

    def laplacian(self):
        """Discrete Laplacian with periodic boundary conditions (T^3 topology)."""
        L = np.zeros_like(self.field)
        for axis in range(3):
            L += np.roll(self.field, 1, axis=axis) + np.roll(self.field, -1, axis=axis)
        L -= 6 * self.field  # 3D: 6 neighbors
        return L

    def coherence(self):
        """Measure field uniformity: 1 = perfectly coherent, 0 = disordered."""
        mean = np.mean(self.field)
        if mean == 0:
            return 0.0
        variance = np.var(self.field)
        return np.exp(-variance / (mean**2 + 1e-30))

    def mean_amplitude(self):
        """Average order parameter magnitude."""
        return np.mean(np.abs(self.field))

    def evolve(self, D, gamma, dt=0.01, noise_strength=0.0):
        """One time step of reaction-diffusion.

        dF/dt = D * laplacian(F) - gamma * F + noise
        """
        L = self.laplacian()
        self.field += dt * (D * L - gamma * self.field)
        if noise_strength > 0:
            self.field += noise_strength * np.random.randn(self.N, self.N, self.N)


# ═══════════════════════════════════════════════════════════════
#  Tc ESTIMATION
# ═══════════════════════════════════════════════════════════════

# Calibration: NbRe at Tc = 7.0 K
# We run the phase field until coherence drops below threshold,
# then map the critical noise strength to temperature.

COHERENCE_THRESHOLD = 0.5  # Below this = superconductivity destroyed

def find_critical_noise(D, gamma, grid_size=16, dt=0.01, n_steps=500):
    """Binary search for the noise strength that destroys coherence.

    Returns: critical noise strength (proportional to Tc)
    """
    lo, hi = 0.0, 2.0

    for _ in range(20):  # ~20 bisection steps = 6 decimal places
        mid = (lo + hi) / 2.0

        pf = PhaseField(grid_size)
        # Seed with small perturbation
        pf.field += 0.01 * np.random.randn(grid_size, grid_size, grid_size)

        # Evolve
        for _ in range(n_steps):
            pf.evolve(D, gamma, dt, noise_strength=mid * dt)

        coh = pf.coherence()
        amp = pf.mean_amplitude()

        if coh > COHERENCE_THRESHOLD and amp > 0.1:
            lo = mid  # Not enough noise, raise lower bound
        else:
            hi = mid  # Too much noise, lower upper bound

    return (lo + hi) / 2.0


def estimate_Tc(Z1, Z2, x=0.5, grid_size=16):
    """Estimate Tc for a binary alloy using phase field dynamics.

    The diffusion coefficient D and decay rate gamma depend on:
    - SOC strength (stronger SOC → more robust pairing)
    - Nuclear Q-factor (more coherent lattice → better phonon coupling)
    - Triplet fraction (triplet pairs have different condensation energy)

    Calibrated so NbRe → Tc = 7.0 K.
    """
    from nuclear_phase import alloy_soc, alloy_Q
    from cooper_mixing import mix_cooper_pair

    xi = alloy_soc(Z1, Z2, x)
    Q = alloy_Q(Z1, Z2, x)
    mixing = mix_cooper_pair(Z1, Z2, x)

    f_trip = mixing['triplet_fraction']

    # Modified coefficients based on alloy properties
    # Stronger SOC → stronger pairing → higher D (more robust coherence)
    # Higher Q → better lattice → lower gamma (less decay)
    D = TANH_DELTA * (1.0 + 0.2 * xi)
    gamma = SECH_DELTA * (1.0 - 0.1 * Q)

    # Find critical noise for this alloy
    nc = find_critical_noise(D, gamma, grid_size)

    return nc, D, gamma


# Calibration constant: run NbRe to get the reference noise
_CALIBRATION_CACHE = {}

def calibrate():
    """Run NbRe to establish the Tc = 7.0 K calibration point."""
    if 'nbRe_nc' not in _CALIBRATION_CACHE:
        nc_ref, _, _ = estimate_Tc(41, 75, grid_size=16)
        _CALIBRATION_CACHE['nbRe_nc'] = nc_ref
        _CALIBRATION_CACHE['K_per_nc'] = 7.0 / nc_ref if nc_ref > 0 else 0
    return _CALIBRATION_CACHE['K_per_nc']


def predict_Tc(Z1, Z2, x=0.5, grid_size=16):
    """Predict Tc in Kelvin for a binary alloy.

    Calibrated: NbRe → 7.0 K.
    """
    K_per_nc = calibrate()
    nc, D, gamma = estimate_Tc(Z1, Z2, x, grid_size)
    Tc = nc * K_per_nc
    return Tc, nc, D, gamma


# ═══════════════════════════════════════════════════════════════
#  ANALYTICAL Tc ESTIMATE (fast, no simulation)
# ═══════════════════════════════════════════════════════════════

def analytical_Tc(Z1, Z2, x=0.5):
    """Fast analytical Tc estimate without running the phase field.

    From the linearized stability analysis of the reaction-diffusion equation:
      Tc ~ D / gamma * SOC_coupling * lattice_factor

    The critical condition is when the first eigenvalue of the Laplacian
    on T^3 (lambda_1 = 12/pi^2) balances the decay:
      D * lambda_1 = gamma  at Tc

    Calibrated to NbRe = 7.0 K.
    """
    from nuclear_phase import alloy_soc, alloy_Q

    xi = alloy_soc(Z1, Z2, x)
    Q = alloy_Q(Z1, Z2, x)

    # Spectral gap on T^3: lambda_1 = (2pi/a*)^2 * 3 = 12/pi^2
    # (from a* = pi/sqrt(3), the UTC-derived torus size)
    lambda_1 = 12.0 / (np.pi ** 2)

    # Effective D and gamma
    D_eff = TANH_DELTA * (1.0 + 0.2 * xi)
    gamma_eff = SECH_DELTA * (1.0 - 0.1 * Q)

    # Tc proportional to D*lambda_1 / gamma * xi
    raw = D_eff * lambda_1 / gamma_eff * xi

    # Calibrate to NbRe
    xi_nbRe = alloy_soc(41, 75)
    Q_nbRe = alloy_Q(41, 75)
    D_ref = TANH_DELTA * (1.0 + 0.2 * xi_nbRe)
    gamma_ref = SECH_DELTA * (1.0 - 0.1 * Q_nbRe)
    raw_ref = D_ref * lambda_1 / gamma_ref * xi_nbRe

    Tc = 7.0 * raw / raw_ref
    return Tc


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    print("Phase Coherence — Tc Estimation")
    print("=" * 60)
    print(f"D = tanh(delta) = {TANH_DELTA:.6f} (diffusion)")
    print(f"gamma = sech(delta) = {SECH_DELTA:.6f} (decay)")
    print(f"lambda_1(T^3) = 12/pi^2 = {12.0/np.pi**2:.6f} (spectral gap)")
    print(f"Calibration: NbRe -> Tc = 7.0 K")
    print()

    candidates = [
        (41, 75, 'NbRe'),
        (41, 77, 'NbIr'),
        (73, 75, 'TaRe'),
        (42, 75, 'MoRe'),
        (73, 78, 'TaPt'),
        (23, 77, 'VIr'),
        (41, 76, 'NbOs'),
        (40, 77, 'ZrIr'),
        (73, 77, 'TaIr'),
        (74, 77, 'WIr'),
    ]

    # Analytical estimates (fast)
    print("Analytical Tc estimates (linearized, calibrated to NbRe=7K):")
    print(f"{'Alloy':>6s} {'Z1':>3s} {'Z2':>3s} {'Tc(K)':>7s}")
    print("-" * 30)

    results = []
    for Z1, Z2, name in candidates:
        Tc = analytical_Tc(Z1, Z2)
        results.append((Tc, name, Z1, Z2))

    results.sort(reverse=True)
    for Tc, name, Z1, Z2 in results:
        marker = " <-- calibration" if name == 'NbRe' else ""
        print(f"{name:>6s} {Z1:3d} {Z2:3d} {Tc:7.1f}{marker}")
