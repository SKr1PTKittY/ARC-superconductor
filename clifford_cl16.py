"""
Cl(1,6) Clifford Algebra — Full 128-component implementation.

Metric signature (+,-,-,-,-,-,-): e0²=+1, e1²=...=e6²=-1.
128 basis elements indexed by 7-bit subsets of {0,1,2,3,4,5,6}.

All constants from: cosh(δ_h) = π/√3

Author: Justin Wayman
"""

import sys, io
import numpy as np
from itertools import combinations
from functools import lru_cache
from utc_constants import *

# ═══════════════════════════════════════════════════════════════
#  BASIS INDEXING
# ═══════════════════════════════════════════════════════════════

N_GENERATORS = 7
N_BASIS = 128  # 2^7

# Grade dimensions: C(7,k)
GRADE_DIMS = [1, 7, 21, 35, 35, 21, 7, 1]
CUMULATIVE = [1, 8, 29, 64, 99, 120, 127, 128]

def grade(index):
    """Grade of basis element = popcount of its index."""
    return bin(index).count('1')

def basis_indices_for_grade(k):
    """All basis element indices of grade k."""
    return [i for i in range(N_BASIS) if grade(i) == k]

# Precompute grade lookup and grade lists
GRADE_OF = np.array([grade(i) for i in range(N_BASIS)], dtype=np.int32)
GRADE_INDICES = [basis_indices_for_grade(k) for k in range(8)]

# ═══════════════════════════════════════════════════════════════
#  SIGN TABLE FOR GEOMETRIC PRODUCT
# ═══════════════════════════════════════════════════════════════
#
# For basis elements e_I and e_J (I,J are index sets encoded as bitmasks):
#   e_I * e_J = sign(I,J) * e_{I XOR J}
#
# The sign comes from:
#   1. Reordering: number of transpositions to sort I∪J
#   2. Metric: each squared generator contributes e_i² = η_ii
#      η = diag(+1, -1, -1, -1, -1, -1, -1)

METRIC = np.array([+1, -1, -1, -1, -1, -1, -1], dtype=np.int32)

@lru_cache(maxsize=None)
def geometric_sign(a, b):
    """Sign of e_a * e_b where a,b are bitmask indices.

    Two contributions:
    1. Transposition sign: count how many pairs (i in a, j in b) have i > j
    2. Metric sign: for each bit in (a AND b), multiply by METRIC[bit]
    """
    # Count transpositions: for each bit in b, count higher bits in a
    transpositions = 0
    for j in range(N_GENERATORS):
        if not (b & (1 << j)):
            continue
        # Count bits in a that are above position j
        for i in range(j + 1, N_GENERATORS):
            if a & (1 << i):
                transpositions += 1

    # Metric contribution: bits in common get squared
    common = a & b
    metric_sign = 1
    for i in range(N_GENERATORS):
        if common & (1 << i):
            metric_sign *= METRIC[i]

    return ((-1) ** transpositions) * metric_sign


# Precompute full sign table (128×128)
# This takes ~0.1s but makes products O(n²) with no per-element overhead
def _build_sign_table():
    table = np.zeros((N_BASIS, N_BASIS), dtype=np.int8)
    for a in range(N_BASIS):
        for b in range(N_BASIS):
            table[a, b] = geometric_sign(a, b)
    return table

SIGN_TABLE = _build_sign_table()


# ═══════════════════════════════════════════════════════════════
#  MULTIVECTOR CLASS
# ═══════════════════════════════════════════════════════════════

class Multivector:
    """128-component Cl(1,6) multivector with full geometric product."""

    __slots__ = ['coeffs']

    def __init__(self, coeffs=None):
        if coeffs is None:
            self.coeffs = np.zeros(N_BASIS, dtype=np.float64)
        else:
            self.coeffs = np.asarray(coeffs, dtype=np.float64).copy()

    # ── Constructors ──

    @classmethod
    def scalar(cls, s):
        mv = cls()
        mv.coeffs[0] = s
        return mv

    @classmethod
    def generator(cls, i, magnitude=1.0):
        """Basis vector e_i (grade 1)."""
        mv = cls()
        mv.coeffs[1 << i] = magnitude
        return mv

    @classmethod
    def bivector(cls, i, j, magnitude=1.0):
        """Basis bivector e_i ∧ e_j."""
        if i == j:
            return cls()
        idx = (1 << i) | (1 << j)
        mv = cls()
        mv.coeffs[idx] = magnitude if i < j else -magnitude
        return mv

    @classmethod
    def from_grade(cls, k, components):
        """Build a k-vector from its components."""
        mv = cls()
        indices = GRADE_INDICES[k]
        for idx, val in zip(indices, components):
            mv.coeffs[idx] = val
        return mv

    @classmethod
    def pseudoscalar(cls, magnitude=1.0):
        """Grade-7 element e_0123456."""
        mv = cls()
        mv.coeffs[127] = magnitude
        return mv

    @classmethod
    def master_equation(cls):
        """The UTC master rotor: cosh(δ) + sinh(δ)·B̂
        where B̂ is a unit bivector in the e01 plane."""
        mv = cls()
        mv.coeffs[0] = COSH_DELTA     # scalar part
        mv.coeffs[0b11] = SINH_DELTA  # e0∧e1 bivector
        return mv

    # ── Geometric Product ──

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            result = Multivector()
            result.coeffs = self.coeffs * other
            return result
        result = Multivector()
        # Full product: sum over all pairs
        for a in range(N_BASIS):
            if self.coeffs[a] == 0:
                continue
            for b in range(N_BASIS):
                if other.coeffs[b] == 0:
                    continue
                c = a ^ b  # target index
                result.coeffs[c] += SIGN_TABLE[a, b] * self.coeffs[a] * other.coeffs[b]
        return result

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self.__mul__(other)
        return NotImplemented

    # ── Addition/Subtraction ──

    def __add__(self, other):
        result = Multivector()
        result.coeffs = self.coeffs + other.coeffs
        return result

    def __sub__(self, other):
        result = Multivector()
        result.coeffs = self.coeffs - other.coeffs
        return result

    def __neg__(self):
        result = Multivector()
        result.coeffs = -self.coeffs
        return result

    # ── Grade Extraction ──

    def grade_part(self, k):
        """Extract the grade-k component."""
        result = Multivector()
        for idx in GRADE_INDICES[k]:
            result.coeffs[idx] = self.coeffs[idx]
        return result

    def grade_norm(self, k):
        """L2 norm of the grade-k component."""
        return np.sqrt(sum(self.coeffs[idx]**2 for idx in GRADE_INDICES[k]))

    @property
    def scalar_part(self):
        return self.coeffs[0]

    # ── Reversal and Conjugation ──

    def reverse(self):
        """Reversion: (e_I)~ = (-1)^{k(k-1)/2} e_I for grade-k element."""
        result = Multivector()
        for i in range(N_BASIS):
            k = GRADE_OF[i]
            sign = (-1) ** (k * (k - 1) // 2)
            result.coeffs[i] = sign * self.coeffs[i]
        return result

    def conjugate(self):
        """Clifford conjugation: (-1)^{k(k+1)/2}."""
        result = Multivector()
        for i in range(N_BASIS):
            k = GRADE_OF[i]
            sign = (-1) ** (k * (k + 1) // 2)
            result.coeffs[i] = sign * self.coeffs[i]
        return result

    def grade_involution(self):
        """Grade involution (hat): (-1)^k."""
        result = Multivector()
        for i in range(N_BASIS):
            sign = (-1) ** GRADE_OF[i]
            result.coeffs[i] = sign * self.coeffs[i]
        return result

    # ── Norm ──

    def norm_squared(self):
        """<X X~>_0 = scalar part of X * reverse(X)."""
        product = self * self.reverse()
        return product.coeffs[0]

    def norm(self):
        ns = self.norm_squared()
        return np.sqrt(abs(ns))

    # ── Rotor Operations ──

    def sandwich(self, x):
        """Rotor sandwich product: R · x · R~ (preserves grade structure)."""
        return self * x * self.reverse()

    @classmethod
    def rotor(cls, bivector_plane_i, bivector_plane_j, angle):
        """Build a rotor R = exp(angle/2 · e_i∧e_j).

        For spacelike bivector (both spatial): R = cos(θ/2) + sin(θ/2)·B̂  (circular)
        For timelike bivector (one temporal):  R = cosh(θ/2) + sinh(θ/2)·B̂  (hyperbolic)
        """
        i, j = bivector_plane_i, bivector_plane_j
        # Check if the bivector squares to +1 or -1
        B = cls.bivector(i, j)
        B2 = B * B
        bsq = B2.scalar_part  # +1 (hyperbolic) or -1 (circular)

        half = angle / 2.0
        if bsq > 0:  # Hyperbolic
            return cls.scalar(np.cosh(half)) + B * np.sinh(half)
        else:  # Circular
            return cls.scalar(np.cos(half)) + B * np.sin(half)

    # ── UTC-Specific ──

    def stress(self):
        """Grade-2 content normalized by sinh(δ). Measures bivector (triplet) fraction."""
        return self.grade_norm(2) / SINH_DELTA

    def alignment(self):
        """Grade-0 content normalized by cosh(δ). Measures scalar (singlet) fraction."""
        return min(abs(self.scalar_part) / COSH_DELTA, 1.0)

    def singlet_fraction(self):
        """Fraction of norm in grade 0 (scalar = singlet Cooper pairs)."""
        total = self.norm()
        if total == 0:
            return 0.0
        return abs(self.scalar_part) / total

    def triplet_fraction(self):
        """Fraction of norm in grade 2 (bivector = triplet Cooper pairs)."""
        total = self.norm()
        if total == 0:
            return 0.0
        return self.grade_norm(2) / total

    def mixing_ratio(self):
        """Triplet-to-singlet ratio. UTC predicts tanh(δ) = 0.834 at equilibrium."""
        s = abs(self.scalar_part)
        t = self.grade_norm(2)
        if s == 0:
            return float('inf')
        return t / s

    # ── Display ──

    def __repr__(self):
        nonzero = [(i, self.coeffs[i]) for i in range(N_BASIS) if abs(self.coeffs[i]) > 1e-15]
        if not nonzero:
            return "Multivector(0)"
        parts = []
        for idx, val in nonzero[:10]:
            k = GRADE_OF[idx]
            parts.append(f"[{idx}](g{k})={val:.6f}")
        suffix = f" ... ({len(nonzero)} terms)" if len(nonzero) > 10 else ""
        return f"Multivector({', '.join(parts)}{suffix})"

    def grade_summary(self):
        """Print norm of each grade."""
        lines = []
        for k in range(8):
            n = self.grade_norm(k)
            if n > 1e-15:
                lines.append(f"  grade {k} (C(7,{k})={GRADE_DIMS[k]:2d}): |v|={n:.6f}")
        return '\n'.join(lines)


# ═══════════════════════════════════════════════════════════════
#  TRIVECTOR CLASSIFICATION
# ═══════════════════════════════════════════════════════════════

# All C(7,3) = 35 trivector basis elements
TRIVECTOR_BASES = list(combinations(range(7), 3))

def trivector_type(triple):
    """Classify trivector as hyperbolic (T²=+1) or circular (T²=-1).
    Contains e0 (timelike) → one sign flip → T²=+1 (hyperbolic).
    All spacelike → T²=-1 (circular)."""
    return 'hyperbolic' if 0 in triple else 'circular'

HYPERBOLIC_TRIVECTORS = [t for t in TRIVECTOR_BASES if 0 in t]  # 15
CIRCULAR_TRIVECTORS = [t for t in TRIVECTOR_BASES if 0 not in t]  # 20


# ═══════════════════════════════════════════════════════════════
#  BIVECTOR SECTOR CLASSIFICATION (UTC gauge structure)
# ═══════════════════════════════════════════════════════════════

# 21 bivectors decompose as: 6 Lorentz + 12 gauge + 3 compact
BIVECTOR_BASES = list(combinations(range(7), 2))

def bivector_sector(pair):
    """Classify bivector into UTC gauge sectors.
    Both contain e0: Lorentz (6)
    One contains e0: gauge (mixed, 12 total → 8 SU(3) + 3 SU(2) + 1 U(1))
    Neither contains e0: compact (3, from spatial pairs 45,46,56)
    """
    i, j = pair
    if 0 in (i, j):
        # One or both timelike
        other = j if i == 0 else i
        if other <= 3:
            return 'lorentz'
        else:
            return 'gauge'
    elif i >= 4 and j >= 4:
        return 'compact'
    else:
        return 'gauge'


# ═══════════════════════════════════════════════════════════════
#  VERIFICATION
# ═══════════════════════════════════════════════════════════════

def verify_algebra():
    """Run self-consistency checks."""
    results = []

    # Check metric: e0²=+1, e1²=...=e6²=-1
    for i in range(7):
        ei = Multivector.generator(i)
        ei2 = ei * ei
        expected = METRIC[i]
        actual = ei2.scalar_part
        ok = abs(actual - expected) < 1e-14
        results.append(('metric', f'e{i}²={expected}', ok))

    # Check anticommutativity: ei*ej = -ej*ei for i≠j
    for i in range(7):
        for j in range(i+1, 7):
            eij = Multivector.generator(i) * Multivector.generator(j)
            eji = Multivector.generator(j) * Multivector.generator(i)
            diff = (eij + eji).norm()
            ok = diff < 1e-14
            results.append(('anticommute', f'e{i}e{j}+e{j}e{i}=0', ok))

    # Master equation rotor: norm should be 1 (cosh²-sinh²=1)
    R = Multivector.master_equation()
    ns = R.norm_squared()
    ok = abs(ns - 1.0) < 1e-12
    results.append(('master_rotor', f'|R|²=1 (got {ns:.10f})', ok))

    # Check sign table consistency: (e_a * e_b) * e_c = e_a * (e_b * e_c)
    # Test a sample of triples
    rng = np.random.default_rng(42)
    for _ in range(100):
        a, b, c = rng.integers(0, N_BASIS, 3)
        ea = Multivector()
        ea.coeffs[a] = 1.0
        eb = Multivector()
        eb.coeffs[b] = 1.0
        ec = Multivector()
        ec.coeffs[c] = 1.0
        lhs = (ea * eb) * ec
        rhs = ea * (eb * ec)
        diff = np.max(np.abs(lhs.coeffs - rhs.coeffs))
        ok = diff < 1e-14
        results.append(('associativity', f'({a}*{b})*{c}=={a}*({b}*{c})', ok))

    passed = sum(1 for _, _, ok in results if ok)
    failed = [desc for _, desc, ok in results if not ok]
    return passed, len(results), failed


if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    print("Cl(1,6) Algebra Verification")
    print("=" * 50)

    passed, total, failed = verify_algebra()
    print(f"  {passed}/{total} checks passed")
    if failed:
        print(f"  FAILURES: {failed[:5]}")
    else:
        print("  All checks passed [OK]")

    print()
    R = Multivector.master_equation()
    print(f"Master rotor: cosh(δ)={R.scalar_part:.6f}, sinh(δ)·B̂ grade-2 norm={R.grade_norm(2):.6f}")
    print(f"Mixing ratio (sinh/cosh = tanh): {R.mixing_ratio():.6f}")
    print(f"Expected tanh(δ): {TANH_DELTA:.6f}")
    print()

    # Grade structure
    print("Basis count per grade:")
    for k in range(8):
        print(f"  grade {k}: {GRADE_DIMS[k]} elements")
    print(f"  total: {sum(GRADE_DIMS)}")

    # Bivector sectors
    lorentz = [p for p in BIVECTOR_BASES if bivector_sector(p) == 'lorentz']
    gauge = [p for p in BIVECTOR_BASES if bivector_sector(p) == 'gauge']
    compact = [p for p in BIVECTOR_BASES if bivector_sector(p) == 'compact']
    print(f"\nBivector decomposition: {len(lorentz)} Lorentz + {len(gauge)} gauge + {len(compact)} compact = {len(BIVECTOR_BASES)}")

    # Trivector split
    print(f"Trivector split: {len(HYPERBOLIC_TRIVECTORS)} hyperbolic (T²=+1) + {len(CIRCULAR_TRIVECTORS)} circular (T²=-1) = {len(TRIVECTOR_BASES)}")
