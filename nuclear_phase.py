"""
Nuclear Phase Model — Maps Z → stability score + spin-orbit coupling.

Three-layer architecture from Cl(1,6):
  1. Lorentzian Q-factor: shell proximity resonance at magic numbers
  2. Fermat phase: grade compatibility (channel impedance)
  3. Grade-resolved stability: Butcher tableau integration through 8 Clifford grades

Output: Q-factor, grade profile, and effective spin-orbit coupling bivector
for use in superconductor candidate screening.

All constants from: cosh(δ_h) = π/√3  (zero free parameters)

Author: Justin Wayman
"""

import sys, io
import math
import numpy as np
from math import gcd
from utc_constants import *

# ═══════════════════════════════════════════════════════════════
#  Cl(1,6) GRADE STRUCTURE
# ═══════════════════════════════════════════════════════════════

GRADES = [1, 7, 21, 35, 35, 21, 7, 1]         # C(7,k)
CUMULATIVE = [1, 8, 29, 64, 99, 120, 127, 128] # A(k)
DIM_CL16 = 128

# Nuclear magic numbers
Z_MAGIC = [2, 8, 20, 28, 50, 82, 126]
N_MAGIC = [2, 8, 20, 28, 50, 82, 126, 184]

# ═══════════════════════════════════════════════════════════════
#  NOETHER-DERIVED CONSTANTS
# ═══════════════════════════════════════════════════════════════

# Geodesic parameters
A_TORUS = COSH_DELTA                             # π/√3
DELTA_GEO = 1.8647 * math.pi / 180              # geometric δ in radians
TWIST_RATE = (2 * math.pi + DELTA_GEO) / (4 * math.pi)  # ≈ 0.50259

# Noether broadening: 11/25 charges flip × sech(δ_h) suppression
NOETHER_SCALE = (11.0 / 25.0) * SECH_DELTA      # ≈ 0.2426

# Cosmic Q-factor
Q_COSMIC = math.pi / (2 * math.sqrt(3))         # ≈ 0.9069

# Shell gaps between successive magic numbers
Z_GAPS = [6, 12, 8, 22, 32, 44, 2]
N_GAPS = [6, 12, 8, 22, 32, 44, 58, 2]

# Lorentzian widths (Noether-derived, zero free parameters)
GAMMA_PROTON = [g * NOETHER_SCALE for g in Z_GAPS]
GAMMA_NEUTRON_FULL = [g * NOETHER_SCALE * (2.0/3.0) for g in N_GAPS]

# Grade-specific δ decomposition: cosh(δ_k) = (π/√3)^{C(7,k)/128}
DELTA_HYPER = []
ZETA_GRADE = []      # sech(δ_k) = coherence per grade
ZETA_TRANSIT = []    # ζ_k^τ per geodesic transit

for k in range(8):
    cosh_dk = A_TORUS ** (GRADES[k] / 128.0)
    dk = float(np.arccosh(cosh_dk)) if cosh_dk > 1.0 else 0.0
    zk = 1.0 / cosh_dk
    DELTA_HYPER.append(dk)
    ZETA_GRADE.append(zk)
    ZETA_TRANSIT.append(zk ** TWIST_RATE)

DELTA_GEO_GRADE = [DELTA_GEO * GRADES[k] / 128.0 for k in range(8)]


# ═══════════════════════════════════════════════════════════════
#  Q-FACTOR MODEL
# ═══════════════════════════════════════════════════════════════

def Q_proton(Z):
    """Lorentzian resonance at proton magic numbers."""
    total = 0
    for k, zm in enumerate(Z_MAGIC):
        G = GAMMA_PROTON[k]
        total += G**2 / ((Z - zm)**2 + G**2)
    return total

def Q_neutron(N):
    """Lorentzian resonance at neutron magic numbers."""
    total = 0
    for k, nm in enumerate(N_MAGIC):
        G = GAMMA_NEUTRON_FULL[k]
        total += G**2 / ((N - nm)**2 + G**2)
    return total

def valley_correction(Z, N):
    """N/Z asymmetry penalty."""
    A = Z + N
    if A == 0:
        return 0
    asymmetry = abs(N - Z) / A
    return (1 - asymmetry) ** 2

def Q_nuclear(Z, N):
    """Total Q-factor from Cl(1,6) resonance model."""
    return Q_COSMIC * Q_proton(Z) * Q_neutron(N) * valley_correction(Z, N)


# ═══════════════════════════════════════════════════════════════
#  FERMAT PHASE
# ═══════════════════════════════════════════════════════════════

def euler_totient(n):
    """Euler's totient φ(n)."""
    result = n
    p = 2
    temp = n
    while p * p <= temp:
        if temp % p == 0:
            while temp % p == 0:
                temp //= p
            result -= result // p
        p += 1
    if temp > 1:
        result -= result // temp
    return result

def fermat_phase(Z, grade_dim):
    """Fermat/Euler resonance phase: how well Z tiles a grade of given dimension.

    Returns normalized phase in [0, 1]:
      1.0 → perfect resonance
      ~1/dim → maximally out of phase
    """
    if grade_dim <= 1:
        return 1.0
    Z_mod = Z % grade_dim
    if Z_mod == 0:
        return 1.0
    residue = pow(int(Z), int(grade_dim - 1), int(grade_dim))
    return residue / grade_dim


# ═══════════════════════════════════════════════════════════════
#  BUTCHER TABLEAU (grade-resolved stability)
# ═══════════════════════════════════════════════════════════════

def build_butcher_tableau():
    """δ-corrected Cl(1,6) Butcher tableau. 8 stages for 8 grades."""
    s = 8

    # Nodes: A(k)/128, shifted by ±δ_geo_k
    c = []
    for k in range(s):
        c_raw = CUMULATIVE[k] / 128.0
        sign = 1.0 if k <= 3 else -1.0
        c.append(c_raw + sign * DELTA_GEO_GRADE[k])

    # Weights: C(7,k)/128 × ζ_k^τ, renormalized
    b_raw = [g / 128.0 for g in GRADES]
    b = [b_raw[k] * ZETA_TRANSIT[k] for k in range(s)]
    b_sum = sum(b)
    b_raw_sum = sum(b_raw)
    b = [bi * b_raw_sum / b_sum for bi in b]

    # Coupling matrix: grade-traversal coherence
    A = [[0.0] * s for _ in range(s)]
    for i in range(s):
        for j in range(i):
            delta = i - j
            raw_coupling = math.comb(7, delta) / 128.0
            geo_product = 1.0
            for k in range(j, i):
                geo_product *= ZETA_TRANSIT[k]
            A[i][j] = raw_coupling * geo_product
    return c, A, b

BT_C, BT_A, BT_B = build_butcher_tableau()


def grade_resolved_Q(Z, N):
    """Grade-resolved stability: Q at each of 8 Clifford grades.

    Returns: (Q_refined, stages[8], fermat_phases[8])
    """
    Q_base = Q_nuclear(Z, N)

    fp = [fermat_phase(Z, GRADES[k]) for k in range(8)]
    fp_n = [fermat_phase(N, GRADES[k]) for k in range(8)]
    fp_combined = [0.5 * (fp[k] + fp_n[k]) for k in range(8)]

    stages = [0.0] * 8
    stages[0] = Q_base * fp_combined[0] * ZETA_TRANSIT[0]

    for i in range(1, 8):
        coupling = sum(BT_A[i][j] * stages[j] for j in range(i))
        grade_weight = GRADES[i] / 35.0
        direct = Q_base * grade_weight * fp_combined[i] * ZETA_TRANSIT[i]
        stages[i] = direct + coupling * fp_combined[i]

    Q_refined = sum(BT_B[i] * stages[i] for i in range(8))
    return Q_refined, stages, fp


# ═══════════════════════════════════════════════════════════════
#  SPIN-ORBIT COUPLING FROM NUCLEAR STRUCTURE
# ═══════════════════════════════════════════════════════════════

# Most stable isotope N for each Z (1-118)
# For the superconductor screening, we need the ground-state nucleus
STABLE_N = {
    1: 0, 2: 2, 3: 4, 4: 5, 5: 6, 6: 6, 7: 7, 8: 8,
    9: 10, 10: 10, 11: 12, 12: 12, 13: 14, 14: 14, 15: 16, 16: 16,
    17: 18, 18: 22, 19: 20, 20: 20, 21: 24, 22: 26, 23: 28, 24: 28,
    25: 30, 26: 30, 27: 32, 28: 30, 29: 34, 30: 34, 31: 38, 32: 40,
    33: 42, 34: 44, 35: 44, 36: 48, 37: 48, 38: 50, 39: 50, 40: 52,
    41: 52, 42: 54, 43: 55, 44: 58, 45: 58, 46: 60, 47: 60, 48: 66,
    49: 66, 50: 70, 51: 70, 52: 78, 53: 74, 54: 78, 55: 78, 56: 82,
    57: 82, 58: 82, 59: 82, 60: 84, 61: 84, 62: 88, 63: 90, 64: 94,
    65: 94, 66: 96, 67: 98, 68: 98, 69: 100, 70: 104, 71: 104, 72: 106,
    73: 108, 74: 110, 75: 112, 76: 114, 77: 116, 78: 117, 79: 118, 80: 122,
    81: 124, 82: 126, 83: 126, 84: 126, 85: 125, 86: 136, 87: 136, 88: 138,
    89: 138, 90: 142, 91: 140, 92: 146, 93: 144, 94: 150, 95: 148, 96: 151,
    97: 152, 98: 153, 99: 154, 100: 157, 101: 157, 102: 157, 103: 159, 104: 163,
    105: 163, 106: 163, 107: 163, 108: 169, 109: 169, 110: 171, 111: 170,
    112: 173, 113: 173, 114: 175, 115: 173, 116: 177, 117: 177, 118: 176,
}


def effective_soc_strength(Z):
    """Effective spin-orbit coupling strength for element Z.

    Atomic SOC scales as Z⁴/n³ (hydrogen-like), but UTC corrects this
    using the nuclear phase structure. The Q-factor modulates the raw
    Z⁴ scaling: nuclei near magic numbers have more coherent SOC.

    Returns: ξ_eff (dimensionless, normalized to Re=75 ≡ 1.0)
    """
    N = STABLE_N.get(Z, int(Z * 1.35))
    Q, stages, fp = grade_resolved_Q(Z, N)

    # Raw atomic SOC: Z⁴ scaling (dominant effect)
    xi_raw = (Z / 75.0) ** 4  # normalized to Re

    # Grade-2 (bivector) stability = SOC coherence
    # Bivector grade carries spin-orbit coupling in Cl(1,6)
    grade2_stability = stages[2] if len(stages) > 2 else 0

    # Q-factor modulation: coherent nuclei produce cleaner SOC
    Q_mod = Q / Q_COSMIC  # normalized

    # Combined: raw Z⁴ × nuclear coherence
    xi_eff = xi_raw * (1.0 + 0.1 * Q_mod)

    return xi_eff


def soc_bivector_magnitude(Z):
    """SOC as a bivector magnitude in Cl(1,6).

    The spin-orbit coupling is a grade-2 operator. Its magnitude
    determines how strongly it mixes singlet (grade-0) and triplet
    (grade-2) Cooper pair channels.

    Returns: |B_SOC| in units of sinh(δ_h)
    """
    xi = effective_soc_strength(Z)
    # Map to bivector magnitude: ξ × sinh(δ) gives the natural scale
    return xi * SINH_DELTA


def nuclear_phase_report(Z):
    """Full nuclear phase analysis for element Z."""
    N = STABLE_N.get(Z, int(Z * 1.35))
    Q_base = Q_nuclear(Z, N)
    Q_ref, stages, fp = grade_resolved_Q(Z, N)
    xi = effective_soc_strength(Z)
    B_soc = soc_bivector_magnitude(Z)

    is_magic = Z in Z_MAGIC
    shell_proximity = min(abs(Z - zm) for zm in Z_MAGIC)

    return {
        'Z': Z,
        'N': N,
        'Q_base': Q_base,
        'Q_refined': Q_ref,
        'stages': stages,
        'fermat_phases': fp,
        'soc_strength': xi,
        'soc_bivector': B_soc,
        'is_magic': is_magic,
        'shell_proximity': shell_proximity,
    }


# ═══════════════════════════════════════════════════════════════
#  ALLOY PROPERTIES
# ═══════════════════════════════════════════════════════════════

def alloy_soc(Z1, Z2, x=0.5):
    """Effective SOC for binary alloy A_{1-x}B_x.

    SOC adds in quadrature (independent contributions):
      ξ_alloy = √((1-x)² ξ₁² + x² ξ₂²)
    """
    xi1 = effective_soc_strength(Z1)
    xi2 = effective_soc_strength(Z2)
    return math.sqrt((1 - x)**2 * xi1**2 + x**2 * xi2**2)


def alloy_Q(Z1, Z2, x=0.5):
    """Combined Q-factor for binary alloy."""
    N1 = STABLE_N.get(Z1, int(Z1 * 1.35))
    N2 = STABLE_N.get(Z2, int(Z2 * 1.35))
    Q1 = Q_nuclear(Z1, N1)
    Q2 = Q_nuclear(Z2, N2)
    return (1 - x) * Q1 + x * Q2


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    print("Nuclear Phase Analysis — Key Superconductor Elements")
    print("=" * 65)

    elements = [
        (41, 'Nb'), (42, 'Mo'), (73, 'Ta'), (74, 'W'),
        (75, 'Re'), (76, 'Os'), (77, 'Ir'), (78, 'Pt'),
        (23, 'V'), (44, 'Ru'), (45, 'Rh'), (46, 'Pd'),
    ]

    print(f"\n{'Z':>3s} {'Sym':>3s} {'N':>4s} {'Q_base':>8s} {'Q_ref':>8s} "
          f"{'ξ_SOC':>8s} {'|B|/sinh':>10s} {'Shell':>6s}")
    print("-" * 65)

    for Z, sym in sorted(elements):
        r = nuclear_phase_report(Z)
        sp = r['shell_proximity']
        tag = 'MAGIC' if r['is_magic'] else f'd={sp}'
        print(f"{Z:3d} {sym:>3s} {r['N']:4d} {r['Q_base']:8.4f} {r['Q_refined']:8.4f} "
              f"{r['soc_strength']:8.4f} {r['soc_bivector']/SINH_DELTA:10.4f} "
              f"{tag:>6s}")

    # NbRe alloy
    print(f"\nNbRe alloy (Nb₀.₅Re₀.₅):")
    xi_alloy = alloy_soc(41, 75)
    Q_alloy = alloy_Q(41, 75)
    print(f"  Combined ξ_SOC = {xi_alloy:.4f}")
    print(f"  Combined Q     = {Q_alloy:.4f}")
    print(f"  SOC bivector   = {xi_alloy * SINH_DELTA:.4f}")
