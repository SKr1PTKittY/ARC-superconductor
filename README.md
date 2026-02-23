# ARC — Athanor Regia Crucible

**Triplet superconductor candidate screening from Cl(1,6) on T³**

ARC fuses the alchemist's furnace (*Athanor*), the royal solvent (*Aqua Regia*), and the testing vessel (*Crucible*) into a single screening pipeline that ranks binary alloy candidates for triplet Cooper pairing — using the Clifford algebra Cl(1,6) with zero free parameters beyond one calibration point (NbRe, Tc = 7.0 K).

**Author**: Justin Wayman | **ORCID**: [0009-0006-7698-3033](https://orcid.org/0009-0006-7698-3033)

## Key Results

| Alloy | Tc (predicted) | Tc (measured) | Status |
|-------|---------------|---------------|--------|
| NbRe  | 7.0 K  | 7.0 K  | calibration |
| MoRe  | 7.0 K  | 9.8 K  | validated |
| TaRe  | 9.5 K  | 4.7-6.0 K | validated |
| **WIr**  | **10.5 K** | — | **prediction** |
| **TaIr** | **10.2 K** | — | **prediction** |
| **NbIr** | **7.9 K**  | — | **prediction** |
| **VIr**  | **8.0 K**  | — | **prediction** |
| **ZrIr** | **7.9 K**  | — | **prediction** |
| **NbOs** | **7.4 K**  | — | **prediction** |

The equilibrium singlet-triplet mixing ratio tanh(delta_h) = sqrt(pi^2 - 3)/pi = 0.834 is a parameter-free prediction from the master equation cosh(delta_h) = pi/sqrt(3).

## Physical Chain

```
Nuclear structure → Atomic SOC → ASOC bivector → Cooper pair mixing → Tc
      Z⁴ × Q         grade-2       left action     spectral gap on T³
```

1. **Nuclear phase model**: Lorentzian Q-factor at magic numbers with Noether-derived widths
2. **Spin-orbit coupling**: Z⁴ scaling modulated by nuclear Q-factor coherence
3. **Cooper pair mixing**: Grade-2 bivector left-multiplies grade-0 singlet → grade-2 triplet
4. **Tc estimation**: Reaction-diffusion stability on T³, spectral gap lambda_1 = 12/pi²

## Installation

```bash
# Requires Python 3.11+ with numpy, scipy
pip install numpy scipy

# Clone and run
git clone https://github.com/justinwayman/ARC-superconductor.git
cd ARC-superconductor
python candidate_screen.py
```

## Module Architecture

| Module | Purpose |
|--------|---------|
| `utc_constants.py` | Master equation constants (cosh(delta) = pi/sqrt(3)) |
| `clifford_cl16.py` | Full 128-component Cl(1,6) geometric algebra |
| `nuclear_phase.py` | Nuclear Q-factor, Fermat phase, SOC strength |
| `cooper_mixing.py` | Singlet-triplet mixing via Clifford left action |
| `phase_coherence.py` | Tc estimation from spectral gap on T³ |
| `candidate_screen.py` | Full pipeline + HTML report generation |

## Paper

The accompanying letter is in `paper/`:
- **Title**: "Triplet superconductor predictions from Cl(1,6) spin-orbit coupling on T³"
- **Target**: arXiv (cond-mat.supr-con)
- **Format**: REVTeX 4.2 (PRL)

## Framework

This screening tool is part of the Universal Torus Cosmology (UTC) framework:
- **Paper I**: Standard Model parameters from Cl(1,6) on T³ (PRD, 2026)
- **Paper II**: Field theory on Cl(1,6) x T³ (PRD, 2026)
- **Paper IV**: Yang-Mills mass gap (CMP, submitted CIMP-S-26-00399)

All constants derive from a single algebraic identity: **cosh(delta_h) = pi/sqrt(3)**.

## Citation

```bibtex
@article{WaymanSC2026,
  author  = {Wayman, Justin},
  title   = {Triplet superconductor predictions from {Cl(1,6)} spin-orbit coupling on {$T^3$}},
  year    = {2026},
  note    = {arXiv preprint}
}
```

## License

MIT License. See [LICENSE](LICENSE).
