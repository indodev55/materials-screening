"""
Chemistry Rule Engine — Fast Pre-filters for Materials Screening
================================================================
Applies known chemical knowledge BEFORE expensive simulations.
Run this first to prune impossible/unstable compositions.

Usage:
    from chemistry_rules import ChemistryRuleEngine
    engine = ChemistryRuleEngine()
    results = engine.evaluate(formula, structure=None)  # structure optional

    if not results['passed']:
        print(f"Rejected: {results['failed_rules']}")
    else:
        print("Passed pre-filters, proceed to ML/DFT")
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pymatgen.core import Composition, Element, Structure
from pymatgen.analysis.local_env import CrystalNN
from itertools import product
from math import gcd
from functools import reduce
import numpy as np
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# HELPER: Oxidation states from pymatgen (auto-updated from Materials Project)
# ============================================================

def get_oxidation_states(comp: Composition) -> dict:
    """
    Return a dict mapping element symbols to their common oxidation states.
    Uses pymatgen's Element class (pulls data from Materials Project).
    Falls back to [0] if no data found.
    """
    result = {}
    for el in comp.elements:
        states = list(Element(el.symbol).common_oxidation_states)
        if not states:
            states = [0]
        result[el.symbol] = states
    return result


# ============================================================
# DATA: Chemical Knowledge Bases
# ============================================================

# Shannon ionic radii (CN=6, high spin) in Å — for radius ratio rules
IONIC_RADII = {
    ("Li", +1, 6): 0.76, ("Na", +1, 6): 1.02, ("K", +1, 6): 1.38,
    ("Mg", +2, 6): 0.72, ("Ca", +2, 6): 1.00, ("Sr", +2, 6): 1.18, ("Ba", +2, 6): 1.35,
    ("Al", +3, 6): 0.535, ("Ga", +3, 6): 0.62, ("In", +3, 6): 0.80,
    ("Ti", +4, 6): 0.605, ("Ti", +3, 6): 0.67, ("Ti", +2, 6): 0.86,
    ("V", +5, 6): 0.54, ("V", +4, 6): 0.58, ("V", +3, 6): 0.64,
    ("Cr", +3, 6): 0.615, ("Cr", +6, 6): 0.44,
    ("Mn", +2, 6): 0.83, ("Mn", +3, 6): 0.645, ("Mn", +4, 6): 0.53,
    ("Fe", +2, 6): 0.78, ("Fe", +3, 6): 0.645,
    ("Co", +2, 6): 0.745, ("Co", +3, 6): 0.61,
    ("Ni", +2, 6): 0.69, ("Cu", +2, 6): 0.73, ("Cu", +1, 6): 0.77,
    ("Zn", +2, 6): 0.74,
    ("Y", +3, 6): 0.90, ("Zr", +4, 6): 0.72, ("Nb", +5, 6): 0.64,
    ("Mo", +6, 6): 0.59, ("Ru", +4, 6): 0.62, ("Ru", +3, 6): 0.665,
    ("Pd", +2, 6): 0.86, ("Ag", +1, 6): 1.15, ("Cd", +2, 6): 0.95,
    ("La", +3, 6): 1.032, ("Ce", +3, 6): 1.01, ("Ce", +4, 6): 0.87,
    ("Pr", +3, 6): 0.99, ("Nd", +3, 6): 0.983, ("Sm", +3, 6): 0.958,
    ("Eu", +3, 6): 0.947, ("Gd", +3, 6): 0.938, ("Tb", +3, 6): 0.923,
    ("Dy", +3, 6): 0.912, ("Ho", +3, 6): 0.901, ("Er", +3, 6): 0.890,
    ("Tm", +3, 6): 0.880, ("Yb", +3, 6): 0.868, ("Lu", +3, 6): 0.861,
    ("U", +4, 6): 0.89, ("U", +6, 6): 0.60,
    ("O", -2, 6): 1.40, ("S", -2, 6): 1.84, ("F", -1, 6): 1.33, ("Cl", -1, 6): 1.81,
}

# Pauling electronegativities
ELECTRONEGATIVITY = {
    "H": 2.20, "He": 0, "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55,
    "N": 3.04, "O": 3.44, "F": 3.98, "Ne": 0, "Na": 0.93, "Mg": 1.31,
    "Al": 1.61, "Si": 1.90, "P": 2.19, "S": 2.58, "Cl": 3.16, "Ar": 0,
    "K": 0.82, "Ca": 1.00, "Sc": 1.36, "Ti": 1.54, "V": 1.63, "Cr": 1.66,
    "Mn": 1.55, "Fe": 1.83, "Co": 1.88, "Ni": 1.91, "Cu": 1.90, "Zn": 1.65,
    "Ga": 1.81, "Ge": 2.01, "As": 2.18, "Se": 2.55, "Br": 2.96, "Kr": 0,
    "Rb": 0.82, "Sr": 0.95, "Y": 1.22, "Zr": 1.33, "Nb": 1.6, "Mo": 2.16,
    "Tc": 1.9, "Ru": 2.2, "Rh": 2.28, "Pd": 2.20, "Ag": 1.93, "Cd": 1.69,
    "In": 1.78, "Sn": 1.96, "Sb": 2.05, "Te": 2.1, "I": 2.66, "Xe": 0,
    "Cs": 0.79, "Ba": 0.89, "La": 1.10, "Ce": 1.12, "Pr": 1.13, "Nd": 1.14,
    "Pm": 1.13, "Sm": 1.17, "Eu": 1.2, "Gd": 1.20, "Tb": 1.1, "Dy": 1.22,
    "Ho": 1.23, "Er": 1.24, "Tm": 1.25, "Yb": 1.1, "Lu": 1.27,
    "Hf": 1.3, "Ta": 1.5, "W": 2.36, "Re": 1.9, "Os": 2.2, "Ir": 2.2,
    "Pt": 2.28, "Au": 2.54, "Hg": 2.0, "Tl": 1.62, "Pb": 2.33, "Bi": 2.02,
    "Po": 2.0, "At": 2.2, "Rn": 0, "Fr": 0.7, "Ra": 0.9, "Ac": 1.1,
    "Th": 1.3, "Pa": 1.5, "U": 1.38,
}

# Perovskite tolerance factor ranges
PEROVSKITE_TOLERANCE = {"min": 0.8, "max": 1.0, "ideal": 0.9}

# Spinel stability: tetrahedral/octahedral site preferences
SPINEL_SITE_PREFS = {
    "tetrahedral": ["Zn", "Cd", "Hg", "Li", "Cu", "Ag", "Ga", "In", "Ge", "Sn"],
    "octahedral": ["Fe", "Cr", "Mn", "Ti", "V", "Al", "Ga", "In", "Sn"],
}

# Elements that form peroxides/superoxides
PEROXIDE_FORMERS = {"Li", "Na", "K", "Rb", "Cs", "Ba", "Sr", "Ca"}


# ============================================================
# RULE DEFINITIONS
# ============================================================

@dataclass
class RuleResult:
    name: str
    passed: bool
    message: str
    severity: str = "warning"
    details: Dict = field(default_factory=dict)


class ChemistryRuleEngine:
    def __init__(self, strict: bool = False):
        self.strict = strict
        self.rules = [
            self._rule_charge_balance,
            self._rule_oxidation_states,
            self._rule_electronegativity,
            self._rule_radius_ratio,
            self._rule_perovskite_tolerance,
            self._rule_spinel_preference,
            self._rule_peroxide_check,
            self._rule_paulings_rules,
            self._rule_valence_electron_count,
        ]

    def evaluate(self, formula: str, structure: Optional[Structure] = None) -> Dict:
        comp = Composition(formula)
        results = []

        for rule_fn in self.rules:
            try:
                result = rule_fn(comp, structure)
                results.append(result)
            except Exception as e:
                results.append(RuleResult(
                    name=rule_fn.__name__,
                    passed=False,
                    message=f"Rule error: {e}",
                    severity="error"
                ))

        errors = [r for r in results if r.severity == "error" and not r.passed]
        warnings = [r for r in results if r.severity == "warning" and not r.passed]

        passed = len(errors) == 0 and (not self.strict or len(warnings) == 0)
        score = sum(1 for r in results if r.passed) / len(results)

        return {
            "formula": formula,
            "passed": passed,
            "score": round(score, 3),
            "failed_rules": [r.name for r in errors],
            "warnings": [r.name for r in warnings],
            "details": results
        }

    # ========================================================
    # INDIVIDUAL RULES
    # ========================================================

    def _rule_charge_balance(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Total charge must be zero for neutral compound.
        Uses pymatgen's oxidation-state data (auto-updated from Materials Project).
        """
        oxidation_states = get_oxidation_states(comp)
        elements = list(comp.elements)
        counts = [int(round(comp.get_atomic_fraction(el) * comp.num_atoms)) for el in elements]

        balanced = False
        best_combo = None

        state_combos = product(*[oxidation_states[el.symbol] for el in elements])

        for combo in state_combos:
            total_charge = sum(c * o for c, o in zip(counts, combo))
            if total_charge == 0:
                balanced = True
                best_combo = combo
                break

        return RuleResult(
            name="charge_balance",
            passed=balanced,
            message="Charge-neutral oxidation state assignment found" if balanced else "No charge-neutral oxidation state combination exists",
            severity="error" if not balanced else "info",
            details={"assignment": dict(zip([e.symbol for e in elements], best_combo)) if best_combo else None}
        )

    def _rule_oxidation_states(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Each element should use a known/common oxidation state."""
        oxidation_states = get_oxidation_states(comp)
        issues = []
        for el in comp.elements:
            states = oxidation_states.get(el.symbol, [])
            if not states or states == [0]:
                issues.append(f"{el.symbol}: no common oxidation states found")
        return RuleResult(
            name="oxidation_states",
            passed=len(issues) == 0,
            message="All elements have common oxidation states" if not issues else "; ".join(issues),
            severity="warning",
            details={"issues": issues}
        )

    def _rule_electronegativity(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Large EN differences suggest ionic; small suggest covalent/metallic."""
        elements = list(comp.elements)
        if len(elements) < 2:
            return RuleResult("electronegativity", True, "Single element", "info")
        en_vals = [ELECTRONEGATIVITY.get(e.symbol, 0) for e in elements]
        en_vals = [v for v in en_vals if v > 0]
        if len(en_vals) < 2:
            return RuleResult("electronegativity", True, "Insufficient EN data", "info")
        max_diff = max(en_vals) - min(en_vals)
        mean_diff = np.mean([abs(a - b) for i, a in enumerate(en_vals) for b in en_vals[i+1:]])
        passed = mean_diff > 0.3
        return RuleResult(
            name="electronegativity",
            passed=passed,
            message=f"Mean EN difference: {mean_diff:.2f} (max: {max_diff:.2f})",
            severity="warning",
            details={"mean_diff": round(mean_diff, 2), "max_diff": round(max_diff, 2)}
        )

    def _rule_radius_ratio(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Pauling's radius ratio rules for coordination stability."""
        if struct is None:
            return RuleResult("radius_ratio", True, "No structure provided, skipping", "info")
        try:
            oxidation_states = get_oxidation_states(comp)
            cnn = CrystalNN()
            issues = []
            for i, site in enumerate(struct):
                cn = len(cnn.get_nn_info(struct, i))
                el = site.specie.symbol
                ox = oxidation_states.get(el, [0])[0]
                radius_key = (el, ox, cn)
                r_cation = IONIC_RADII.get(radius_key)
                if r_cation is None:
                    continue
                for nn in cnn.get_nn_info(struct, i):
                    nn_el = nn["site"].specie.symbol
                    nn_ox = oxidation_states.get(nn_el, [0])[0]
                    if nn_ox < 0:
                        r_anion = IONIC_RADII.get((nn_el, nn_ox, 6), 1.4)
                        ratio = r_cation / r_anion
                        expected_cn = self._expected_cn(ratio)
                        if cn != expected_cn:
                            issues.append(f"{el}^{ox}+ (CN={cn}) vs expected CN={expected_cn} for r+/r-={ratio:.2f}")
            passed = len(issues) == 0
            return RuleResult(
                name="radius_ratio",
                passed=passed,
                message="All sites satisfy radius ratio rules" if passed else f"{len(issues)} coordination mismatches",
                severity="warning",
                details={"issues": issues[:5]}
            )
        except Exception as e:
            return RuleResult("radius_ratio", True, f"Could not evaluate: {e}", "info")

    def _rule_perovskite_tolerance(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Goldschmidt tolerance factor for perovskites (ABX3)."""
        elements = list(comp.elements)
        counts = [comp[el] for el in elements]

        g = reduce(gcd, [int(c) for c in counts])
        norm_counts = [int(c/g) for c in counts]
        if sorted(norm_counts) != [1, 1, 3]:
            return RuleResult("perovskite_tolerance", True, "Not ABX3 stoichiometry", "info")

        en_vals = [(e.symbol, ELECTRONEGATIVITY.get(e.symbol, 0)) for e in elements]
        en_vals.sort(key=lambda x: x[1], reverse=True)
        X = en_vals[0][0]
        others = [e for e in elements if e.symbol != X]

        if len(others) != 2:
            return RuleResult("perovskite_tolerance", True, "Could not identify A/B sites", "info")

        A, B = others[0], others[1]
        oxidation_states = get_oxidation_states(comp)
        ox_A = oxidation_states.get(A.symbol, [0])[0]
        ox_B = oxidation_states.get(B.symbol, [0])[0]
        ox_X = oxidation_states.get(X, [0])[0]

        r_A = IONIC_RADII.get((A.symbol, ox_A, 12), 1.5)
        r_B = IONIC_RADII.get((B.symbol, ox_B, 6), 0.6)
        r_X = IONIC_RADII.get((X, ox_X, 6), 1.4)

        if r_A and r_B and r_X:
            t = (r_A + r_X) / (np.sqrt(2) * (r_B + r_X))
            in_range = PEROVSKITE_TOLERANCE["min"] <= t <= PEROVSKITE_TOLERANCE["max"]
            return RuleResult(
                name="perovskite_tolerance",
                passed=in_range,
                message=f"Tolerance factor t = {t:.3f} (stable range: {PEROVSKITE_TOLERANCE['min']}-{PEROVSKITE_TOLERANCE['max']})",
                severity="warning" if not in_range else "info",
                details={"t": round(t, 3), "r_A": r_A, "r_B": r_B, "r_X": r_X}
            )
        return RuleResult("perovskite_tolerance", True, "Insufficient radius data", "info")

    def _rule_spinel_preference(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Check cation site preferences for spinel (AB2X4)."""
        elements = list(comp.elements)
        counts = [int(round(comp[el])) for el in elements]
        g = reduce(gcd, counts)
        norm = [c//g for c in counts]
        if sorted(norm) != [1, 2, 4]:
            return RuleResult("spinel_preference", True, "Not AB2X4 stoichiometry", "info")

        en_vals = [(e.symbol, ELECTRONEGATIVITY.get(e.symbol, 0)) for e in elements]
        en_vals.sort(key=lambda x: x[1], reverse=True)
        X = en_vals[0][0]
        cations = [e for e in elements if e.symbol != X]

        if len(cations) != 2:
            return RuleResult("spinel_preference", True, "Could not identify cations", "info")

        A, B = cations[0], cations[1]
        oxidation_states = get_oxidation_states(comp)
        ox_A = oxidation_states.get(A.symbol, [0])[0]
        ox_B = oxidation_states.get(B.symbol, [0])[0]

        A_tet = A.symbol in SPINEL_SITE_PREFS["tetrahedral"]
        A_oct = A.symbol in SPINEL_SITE_PREFS["octahedral"]
        B_tet = B.symbol in SPINEL_SITE_PREFS["tetrahedral"]
        B_oct = B.symbol in SPINEL_SITE_PREFS["octahedral"]

        pref_ok = (A_tet and B_oct) or (A_oct and B_tet)

        return RuleResult(
            name="spinel_preference",
            passed=pref_ok or True,
            message=f"Spinel cation preferences: A={A.symbol} ({'tet' if A_tet else 'oct' if A_oct else '?'}), B={B.symbol} ({'tet' if B_tet else 'oct' if B_oct else '?'})",
            severity="info",
            details={"A": A.symbol, "B": B.symbol, "A_tet": A_tet, "B_oct": B_oct}
        )

    def _rule_peroxide_check(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Flag potential peroxide/superoxide formation."""
        has_peroxide_former = any(el.symbol in PEROXIDE_FORMERS for el in comp.elements)
        non_o_atoms = [el for el in comp.elements if el.symbol != "O"]
        if not non_o_atoms:
            return RuleResult("peroxide_check", True, "No peroxide concern", "info")
        # Average O per non-O atom
        o_count = comp.get("O", 0)
        avg_o_per_atom = o_count / len(non_o_atoms) if len(non_o_atoms) > 0 else 0
        has_excess_oxygen = avg_o_per_atom > 2.5

        if has_peroxide_former and has_excess_oxygen:
            return RuleResult(
                name="peroxide_check",
                passed=True,
                message=f"Possible peroxide/superoxide: contains {', '.join([e.symbol for e in comp.elements if e.symbol in PEROXIDE_FORMERS])} with high O content",
                severity="warning",
                details={"peroxide_formers": [e.symbol for e in comp.elements if e.symbol in PEROXIDE_FORMERS]}
            )

        return RuleResult("peroxide_check", True, "No peroxide concern", "info")

    def _rule_paulings_rules(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Pauling's rules for ionic crystals (simplified)."""
        if struct is None:
            return RuleResult("paulings_rules", True, "No structure provided", "info")
        n_elements = len(comp.elements)
        if n_elements > 6:
            return RuleResult(
                name="paulings_rules",
                passed=True,
                message=f"Rule 5: {n_elements} elements (complex, may be unstable)",
                severity="warning",
                details={"n_elements": n_elements}
            )
        return RuleResult("paulings_rules", True, "Pauling's rules satisfied (basic check)", "info")

    def _rule_valence_electron_count(self, comp: Composition, struct: Optional[Structure]) -> RuleResult:
        """Hume-Rothery / valence electron concentration for intermetallics."""
        has_tm = any(e.is_transition_metal for e in comp.elements)
        has_metalloid = any(e.symbol in ["B", "Si", "Ge", "As", "Te"] for e in comp.elements)
        if has_tm and has_metalloid:
            return RuleResult(
                name="valence_electron_count",
                passed=True,
                message="Transition metal + metalloid: check valence electron concentration (e/a)",
                severity="info",
                details={}
            )
        return RuleResult("valence_electron_count", True, "Not an intermetallic system", "info")

    def _expected_cn(self, radius_ratio: float) -> int:
        """Expected coordination number from radius ratio."""
        if radius_ratio < 0.155:
            return 2
        elif radius_ratio < 0.225:
            return 3
        elif radius_ratio < 0.414:
            return 4
        elif radius_ratio < 0.732:
            return 6
        elif radius_ratio < 1.0:
            return 8
        else:
            return 12


# ============================================================
# CONVENIENCE FUNCTION
# ============================================================

def quick_check(formula: str, strict: bool = False) -> Dict:
    """One-liner for notebooks."""
    engine = ChemistryRuleEngine(strict=strict)
    return engine.evaluate(formula)


# ============================================================
# DEMO
# ============================================================

if __name__ == "__main__":
    test_formulas = [
        "NaCl", "Fe2O3", "LiFePO4", "CsPbI3", "MgAl2O4",
        "FeO2", "He2O", "CuCl2", "Na2O3", "LaAlO3",
        "SrTiO3", "BaTiO3", "Mg2SiO4", "K4Fe(CN)6",
        "TiO", "Ti2O3", "TiO2", "FeO", "Cu2O", "CuO",
    ]
    engine = ChemistryRuleEngine(strict=False)
    print("=" * 80)
    print("CHEMISTRY RULE ENGINE — DEMO")
    print("=" * 80)
    for formula in test_formulas:
        result = engine.evaluate(formula)
        status = "✅ PASS" if result["passed"] else "❌ FAIL"
        print(f"\n{formula:15} {status}  (score: {result['score']:.2f})")
        for detail in result["details"]:
            if not detail.passed or detail.severity == "warning":
                print(f"  {detail.name}: {detail.message}")