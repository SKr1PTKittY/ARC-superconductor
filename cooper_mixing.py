"""
Cooper Pair Mixing — Singlet-triplet mixing from Cl(1,6) rotor action.

In a noncentrosymmetric superconductor, antisymmetric spin-orbit coupling (ASOC)
mixes singlet (grade-0, S=0) and triplet (grade-2, S=1) Cooper pairs.

In Cl(1,6), this mixing is a rotor sandwich product:
  R = exp(alpha/2 * B_SOC) = cosh(alpha/2) + sinh(alpha/2) * B_hat

where B_SOC is the spin-orbit bivector from nuclear_phase.py.

The equilibrium mixing ratio is tanh(delta_h) = 0.834.

Author: Justin Wayman
"""

import sys, io
import numpy as np
from utc_constants import *
from clifford_cl16 import Multivector
from nuclear_phase import (
    effective_soc_strength, soc_bivector_magnitude,
    alloy_soc, alloy_Q, nuclear_phase_report, STABLE_N
)


def build_soc_rotor(Z1, Z2, x=0.5):
    """Build the ASOC rotor for a binary alloy.

    The SOC bivector lives in the e0^e1 plane (timelike-spacelike,
    representing spin-orbit coupling). Its magnitude comes from
    the nuclear phase model.

    Returns: (rotor, alpha) where R = exp(alpha/2 * B_hat)
    """
    xi = alloy_soc(Z1, Z2, x)

    # Map SOC strength to hyperbolic angle
    # At xi = 1 (pure Re), alpha = delta_h (the master equation angle)
    # Stronger SOC → larger mixing angle
    alpha = DELTA_H * xi

    half = alpha / 2.0

    # Build rotor in the e0^e1 plane (hyperbolic: e0^e1 squares to +1)
    R = Multivector.scalar(np.cosh(half)) + Multivector.bivector(0, 1, np.sinh(half))
    return R, alpha


def mix_cooper_pair(Z1, Z2, x=0.5):
    """Apply ASOC operator to a singlet Cooper pair and measure the result.

    Start: pure singlet = scalar 1.0 (grade 0)
    Apply: exp(alpha * B_hat) · singlet  (LEFT multiplication, not sandwich)

    Physical reason: ASOC doesn't rotate the Cooper pair (sandwich preserves
    grade). It MIXES parity channels — grade-2 (bivector) acting on grade-0
    (scalar) produces grade-2 (triplet). This is left-multiplication, which
    IS grade-changing.

    The result is:
      cosh(alpha) * 1  +  sinh(alpha) * B_hat
    i.e., the singlet fraction = cosh(alpha), triplet = sinh(alpha).

    Returns dict with mixing analysis.
    """
    R, alpha = build_soc_rotor(Z1, Z2, x)

    # Initial state: pure singlet Cooper pair
    singlet = Multivector.scalar(1.0)

    # ASOC left-multiplication: exp(alpha * B) * singlet
    # This IS grade-mixing: grade-2 * grade-0 → grade-2
    mixed = R * singlet

    # Decompose result
    s0 = abs(mixed.scalar_part)           # singlet component
    g2 = mixed.grade_norm(2)              # triplet component
    total = mixed.norm()

    # Mixing angle: how far from pure singlet
    if s0 > 0:
        mixing_angle = np.arctan2(g2, s0)
        triplet_ratio = g2 / s0
    else:
        mixing_angle = np.pi / 2
        triplet_ratio = float('inf')

    # Triplet fraction
    if total > 0:
        f_singlet = s0 / total
        f_triplet = g2 / total
    else:
        f_singlet = f_triplet = 0

    return {
        'Z1': Z1, 'Z2': Z2, 'x': x,
        'alpha': alpha,
        'singlet_amplitude': s0,
        'triplet_amplitude': g2,
        'triplet_ratio': triplet_ratio,
        'mixing_angle_rad': mixing_angle,
        'mixing_angle_deg': np.degrees(mixing_angle),
        'singlet_fraction': f_singlet,
        'triplet_fraction': f_triplet,
        'tanh_delta_prediction': TANH_DELTA,  # equilibrium: 0.834
    }


def triplet_score(Z1, Z2, x=0.5):
    """Combined triplet superconductor score.

    Factors:
    1. Triplet fraction from Cooper pair mixing
    2. SOC strength (drives the mixing)
    3. Nuclear Q-factor (coherence of the host lattice)

    Higher score = better triplet superconductor candidate.
    """
    result = mix_cooper_pair(Z1, Z2, x)
    xi = alloy_soc(Z1, Z2, x)
    Q = alloy_Q(Z1, Z2, x)

    # Triplet fraction × SOC strength × lattice coherence
    score = result['triplet_fraction'] * xi * (1.0 + Q)
    return score, result


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    print("Cooper Pair Mixing Analysis")
    print("=" * 70)
    print(f"UTC equilibrium mixing ratio: tanh(delta) = {TANH_DELTA:.6f}")
    print(f"  (= triplet/singlet at thermodynamic equilibrium on T^3)")
    print()

    # Analyze NbRe (the known case)
    print("--- NbRe (Z=41,75) — KNOWN TRIPLET CANDIDATE ---")
    r = mix_cooper_pair(41, 75)
    print(f"  ASOC angle alpha = {r['alpha']:.4f} rad")
    print(f"  Singlet amplitude = {r['singlet_amplitude']:.6f}")
    print(f"  Triplet amplitude = {r['triplet_amplitude']:.6f}")
    print(f"  Triplet/Singlet ratio = {r['triplet_ratio']:.6f}")
    print(f"  Mixing angle = {r['mixing_angle_deg']:.2f} deg")
    print(f"  Triplet fraction = {r['triplet_fraction']:.4f}")
    print()

    # Compare candidates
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

    print(f"{'Alloy':>6s} {'Z1':>3s} {'Z2':>3s} {'xi_SOC':>7s} {'alpha':>7s} "
          f"{'f_trip':>7s} {'ratio':>7s} {'Score':>7s}")
    print("-" * 60)

    scored = []
    for Z1, Z2, name in candidates:
        score, result = triplet_score(Z1, Z2)
        xi = alloy_soc(Z1, Z2)
        scored.append((score, name, Z1, Z2, xi, result))

    # Sort by score descending
    scored.sort(reverse=True)
    for score, name, Z1, Z2, xi, result in scored:
        print(f"{name:>6s} {Z1:3d} {Z2:3d} {xi:7.4f} {result['alpha']:7.4f} "
              f"{result['triplet_fraction']:7.4f} {result['triplet_ratio']:7.4f} "
              f"{score:7.4f}")

    print()
    print("Score = triplet_fraction * SOC_strength * (1 + Q_lattice)")
    print("Higher score = better triplet superconductor candidate")
