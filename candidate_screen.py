"""
Candidate Screening Pipeline — Full UTC superconductor analysis.

Chains: (Z1, Z2) -> nuclear_phase -> cooper_mixing -> phase_coherence -> ranked output

Generates: results/screening_report.html

Author: Justin Wayman
"""

import sys, io
import json
import os
import numpy as np
from datetime import datetime

from utc_constants import *
from nuclear_phase import (
    nuclear_phase_report, alloy_soc, alloy_Q,
    effective_soc_strength, STABLE_N, Z_MAGIC, GRADES
)
from cooper_mixing import mix_cooper_pair, triplet_score
from phase_coherence import analytical_Tc

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE, 'results')
DATA_DIR = os.path.join(BASE, 'data')
os.makedirs(RESULTS_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
#  ELEMENT DATABASE
# ═══════════════════════════════════════════════════════════════

SYMBOLS = {
    1:'H',2:'He',3:'Li',4:'Be',5:'B',6:'C',7:'N',8:'O',9:'F',10:'Ne',
    11:'Na',12:'Mg',13:'Al',14:'Si',15:'P',16:'S',17:'Cl',18:'Ar',
    19:'K',20:'Ca',21:'Sc',22:'Ti',23:'V',24:'Cr',25:'Mn',26:'Fe',
    27:'Co',28:'Ni',29:'Cu',30:'Zn',31:'Ga',32:'Ge',33:'As',34:'Se',
    35:'Br',36:'Kr',37:'Rb',38:'Sr',39:'Y',40:'Zr',41:'Nb',42:'Mo',
    43:'Tc',44:'Ru',45:'Rh',46:'Pd',47:'Ag',48:'Cd',49:'In',50:'Sn',
    51:'Sb',52:'Te',53:'I',54:'Xe',55:'Cs',56:'Ba',57:'La',58:'Ce',
    59:'Pr',60:'Nd',61:'Pm',62:'Sm',63:'Eu',64:'Gd',65:'Tb',66:'Dy',
    67:'Ho',68:'Er',69:'Tm',70:'Yb',71:'Lu',72:'Hf',73:'Ta',74:'W',
    75:'Re',76:'Os',77:'Ir',78:'Pt',79:'Au',80:'Hg',81:'Tl',82:'Pb',
    83:'Bi',84:'Po',85:'At',86:'Rn',87:'Fr',88:'Ra',89:'Ac',90:'Th',
    91:'Pa',92:'U',93:'Np',94:'Pu',95:'Am',96:'Cm',97:'Bk',98:'Cf',
    99:'Es',100:'Fm',101:'Md',102:'No',103:'Lr',104:'Rf',105:'Db',
    106:'Sg',107:'Bh',108:'Hs',109:'Mt',110:'Ds',111:'Rg',112:'Cn',
    113:'Nh',114:'Fl',115:'Mc',116:'Lv',117:'Ts',118:'Og',
}


# ═══════════════════════════════════════════════════════════════
#  SCREENING FUNCTION
# ═══════════════════════════════════════════════════════════════

def screen_alloy(Z1, Z2, x=0.5):
    """Full screening analysis for a binary alloy."""
    sym1 = SYMBOLS.get(Z1, f'Z{Z1}')
    sym2 = SYMBOLS.get(Z2, f'Z{Z2}')
    name = f"{sym1}{sym2}"

    # Nuclear phase
    nuc1 = nuclear_phase_report(Z1)
    nuc2 = nuclear_phase_report(Z2)

    # Alloy properties
    xi = alloy_soc(Z1, Z2, x)
    Q = alloy_Q(Z1, Z2, x)

    # Cooper pair mixing
    mixing = mix_cooper_pair(Z1, Z2, x)

    # Triplet score
    score, _ = triplet_score(Z1, Z2, x)

    # Tc estimate
    Tc = analytical_Tc(Z1, Z2, x)

    # NCS check from data file
    ncs_status = check_ncs(Z1, Z2)

    return {
        'name': name,
        'Z1': Z1, 'Z2': Z2, 'x': x,
        'sym1': sym1, 'sym2': sym2,
        'xi_soc': xi,
        'Q_alloy': Q,
        'triplet_fraction': mixing['triplet_fraction'],
        'mixing_ratio': mixing['triplet_ratio'],
        'mixing_angle_deg': mixing['mixing_angle_deg'],
        'triplet_score': score,
        'Tc_K': Tc,
        'ncs_status': ncs_status,
        'nuc1': nuc1,
        'nuc2': nuc2,
    }


def check_ncs(Z1, Z2):
    """Check if alloy is in the NCS database."""
    ncs_file = os.path.join(DATA_DIR, 'ncs_alloys.json')
    if not os.path.exists(ncs_file):
        return 'unknown'
    with open(ncs_file) as f:
        data = json.load(f)
    for alloy in data['alloys']:
        z1, z2 = alloy['Z1'], alloy['Z2']
        if (Z1 == z1 and Z2 == z2) or (Z1 == z2 and Z2 == z1):
            if alloy['ncs'] is True:
                return 'NCS confirmed'
            elif alloy['ncs'] is False:
                return 'centrosymmetric'
            else:
                return 'NCS unknown'
    return 'not in database'


# ═══════════════════════════════════════════════════════════════
#  BROAD SCREENING
# ═══════════════════════════════════════════════════════════════

def broad_screen(min_Z_heavy=50, max_Z=82):
    """Screen all binary alloys where one component has strong SOC.

    Strategy: pair a light superconductor (Z=20-50) with a heavy SOC element (Z>=50).
    """
    # Light superconductor candidates (known Tc > 0)
    light = [23, 40, 41, 42, 44, 45, 46, 47, 48, 50]  # V,Zr,Nb,Mo,Ru,Rh,Pd,Ag,Cd,Sn

    # Heavy SOC elements
    heavy = list(range(min_Z_heavy, max_Z + 1))

    results = []
    for Z1 in light:
        for Z2 in heavy:
            if Z1 == Z2:
                continue
            r = screen_alloy(Z1, Z2)
            results.append(r)

    # Also screen heavy-heavy pairs
    heavy_sc = [73, 74, 75, 76, 77, 78]  # Ta,W,Re,Os,Ir,Pt
    for i, Z1 in enumerate(heavy_sc):
        for Z2 in heavy_sc[i+1:]:
            r = screen_alloy(Z1, Z2)
            results.append(r)

    # Sort by triplet score
    results.sort(key=lambda r: r['triplet_score'], reverse=True)
    return results


# ═══════════════════════════════════════════════════════════════
#  HTML REPORT
# ═══════════════════════════════════════════════════════════════

def generate_html(results, top_n=50):
    """Generate screening report as HTML."""

    top = results[:top_n]

    rows = ""
    for i, r in enumerate(top, 1):
        ncs_class = ''
        if 'NCS confirmed' in r['ncs_status']:
            ncs_class = ' style="background:#e8f5e9"'
        elif 'centrosymmetric' in r['ncs_status']:
            ncs_class = ' style="background:#ffebee"'

        rows += f"""<tr{ncs_class}>
<td>{i}</td>
<td><b>{r['name']}</b></td>
<td>{r['Z1']}</td><td>{r['Z2']}</td>
<td>{r['xi_soc']:.3f}</td>
<td>{r['triplet_fraction']:.3f}</td>
<td>{r['mixing_angle_deg']:.1f}</td>
<td>{r['Tc_K']:.1f}</td>
<td>{r['triplet_score']:.4f}</td>
<td>{r['ncs_status']}</td>
</tr>\n"""

    # NbRe reference
    nbRe = screen_alloy(41, 75)

    html = f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8">
<title>ARC Superconductor Screening Report</title>
<style>
body {{ font-family: 'Segoe UI', system-ui, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #fafafa; }}
h1 {{ color: #1a237e; border-bottom: 3px solid #1a237e; padding-bottom: 10px; }}
h2 {{ color: #283593; margin-top: 30px; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
th {{ background: #1a237e; color: white; padding: 8px 12px; text-align: left; }}
td {{ padding: 6px 12px; border-bottom: 1px solid #ddd; }}
tr:hover {{ background: #e8eaf6; }}
.key {{ background: #e3f2fd; padding: 15px; border-left: 4px solid #1565c0; margin: 15px 0; }}
.pred {{ background: #fff3e0; padding: 15px; border-left: 4px solid #e65100; margin: 15px 0; }}
.eq {{ font-family: 'Cambria Math', serif; font-size: 1.1em; padding: 10px; background: #f5f5f5; margin: 10px 0; text-align: center; }}
code {{ background: #e8eaf6; padding: 2px 6px; border-radius: 3px; }}
</style>
</head><body>

<h1>ARC — Superconductor Candidate Screening</h1>
<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<p>Framework: Cl(1,6) on T&sup3; | Master equation: cosh(&delta;) = &pi;/&radic;3 | Zero free parameters</p>

<h2>Method</h2>
<div class="key">
<p><b>Physical chain:</b> Nuclear structure &rarr; atomic SOC &rarr; ASOC bivector &rarr; Cooper pair mixing &rarr; triplet fraction &rarr; T<sub>c</sub></p>
<ol>
<li><b>Nuclear phase</b>: Lorentzian Q-factor at magic numbers (Noether-derived widths) + Fermat phase compatibility</li>
<li><b>Spin-orbit coupling</b>: Z&sup4; scaling modulated by nuclear Q-factor coherence</li>
<li><b>Cooper pair mixing</b>: ASOC bivector (grade-2) left-multiplies singlet (grade-0) &rarr; triplet (grade-2)</li>
<li><b>T<sub>c</sub> estimation</b>: Linearized stability of order parameter on T&sup3;, calibrated to NbRe = 7.0 K</li>
</ol>
<p>Triplet score = triplet_fraction &times; SOC_strength &times; (1 + Q_lattice)</p>
</div>

<div class="eq">
exp(&alpha; &middot; B&#x0302;) &middot; &Psi;<sub>singlet</sub> = cosh(&alpha;) &middot; &Psi;<sub>singlet</sub> + sinh(&alpha;) &middot; B&#x0302; &middot; &Psi;<sub>triplet</sub>
</div>

<h2>Reference: NbRe (Calibration Point)</h2>
<table>
<tr><th>Property</th><th>Value</th><th>Source</th></tr>
<tr><td>T<sub>c</sub></td><td>{nbRe['Tc_K']:.1f} K</td><td>Calibration anchor</td></tr>
<tr><td>&xi;<sub>SOC</sub></td><td>{nbRe['xi_soc']:.4f}</td><td>Nuclear phase model</td></tr>
<tr><td>Triplet fraction</td><td>{nbRe['triplet_fraction']:.4f}</td><td>Cl(1,6) mixing</td></tr>
<tr><td>Mixing angle</td><td>{nbRe['mixing_angle_deg']:.1f}&deg;</td><td>arctan(triplet/singlet)</td></tr>
<tr><td>NCS status</td><td>{nbRe['ncs_status']}</td><td>Literature</td></tr>
<tr><td>Experimental evidence</td><td colspan="2">Colangelo et al., PRL 135, 226002 (2025)</td></tr>
</table>

<h2>Top {top_n} Candidates (ranked by triplet score)</h2>
<table>
<tr>
<th>#</th><th>Alloy</th><th>Z<sub>1</sub></th><th>Z<sub>2</sub></th>
<th>&xi;<sub>SOC</sub></th><th>f<sub>trip</sub></th>
<th>&theta;<sub>mix</sub></th><th>T<sub>c</sub>(K)</th>
<th>Score</th><th>NCS Status</th>
</tr>
{rows}
</table>

<div class="pred">
<h3>Key Predictions</h3>
<ul>
<li><b>Equilibrium mixing ratio</b>: tanh(&delta;<sub>h</sub>) = {TANH_DELTA:.6f} (testable via gap symmetry measurement)</li>
<li><b>NbIr</b>: predicted triplet fraction = {screen_alloy(41,77)['triplet_fraction']:.3f}, T<sub>c</sub> = {screen_alloy(41,77)['Tc_K']:.1f} K (Ir provides 13% more SOC than Re)</li>
<li><b>TaRe</b>: both heavy elements, predicted T<sub>c</sub> = {screen_alloy(73,75)['Tc_K']:.1f} K</li>
<li>All candidates with &xi;<sub>SOC</sub> &gt; 0.5 and NCS crystal structure warrant experimental investigation</li>
</ul>
</div>

<h2>Constants (all from cosh(&delta;) = &pi;/&radic;3)</h2>
<table>
<tr><th>Constant</th><th>Value</th><th>Role</th></tr>
<tr><td>&delta;<sub>h</sub></td><td>{DELTA_H:.10f}</td><td>Master hyperbolic angle</td></tr>
<tr><td>tanh(&delta;<sub>h</sub>)</td><td>{TANH_DELTA:.10f}</td><td>Diffusion / equilibrium mixing</td></tr>
<tr><td>sech(&delta;<sub>h</sub>)</td><td>{SECH_DELTA:.10f}</td><td>Order parameter decay</td></tr>
<tr><td>&lambda;<sub>1</sub>(T&sup3;)</td><td>{12.0/np.pi**2:.10f}</td><td>Spectral gap (12/&pi;&sup2;)</td></tr>
<tr><td>Noether scale</td><td>{(11.0/25.0)*SECH_DELTA:.10f}</td><td>Shell broadening (11/25)&middot;sech(&delta;)</td></tr>
</table>

<p style="color:#888; margin-top:30px; font-size:0.9em;">
UTC Framework: Cl(1,6) on T&sup3; | Author: Justin Wayman | ORCID: 0009-0006-7698-3033
</p>

</body></html>"""

    return html


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    print("ARC — Superconductor Candidate Screening")
    print("=" * 60)

    # Quick screen of named candidates
    named = [
        (41, 75, 'NbRe'),  (41, 77, 'NbIr'),  (73, 75, 'TaRe'),
        (42, 75, 'MoRe'),  (73, 78, 'TaPt'),   (23, 77, 'VIr'),
        (41, 76, 'NbOs'),  (40, 77, 'ZrIr'),   (73, 77, 'TaIr'),
        (74, 77, 'WIr'),
    ]

    print(f"\n{'Alloy':>6s} {'xi':>6s} {'f_trip':>6s} {'Tc(K)':>6s} {'Score':>7s} {'NCS':>15s}")
    print("-" * 55)

    for Z1, Z2, name in named:
        r = screen_alloy(Z1, Z2)
        print(f"{name:>6s} {r['xi_soc']:6.3f} {r['triplet_fraction']:6.3f} "
              f"{r['Tc_K']:6.1f} {r['triplet_score']:7.4f} {r['ncs_status']:>15s}")

    # Broad screening
    print("\nRunning broad screen (light SC + heavy SOC)...")
    all_results = broad_screen(min_Z_heavy=50, max_Z=82)
    print(f"Screened {len(all_results)} alloy combinations")

    # Top 20
    print(f"\nTop 20 by triplet score:")
    print(f"{'#':>3s} {'Alloy':>6s} {'xi':>6s} {'f_trip':>6s} {'Tc(K)':>6s} {'Score':>7s}")
    print("-" * 40)
    for i, r in enumerate(all_results[:20], 1):
        print(f"{i:3d} {r['name']:>6s} {r['xi_soc']:6.3f} {r['triplet_fraction']:6.3f} "
              f"{r['Tc_K']:6.1f} {r['triplet_score']:7.4f}")

    # Generate HTML report
    html = generate_html(all_results)
    out_path = os.path.join(RESULTS_DIR, 'screening_report.html')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\nHTML report: {out_path}")
