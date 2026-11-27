"""
Streamlit Web App for Materials Screening
==========================================
Deploy to Streamlit Cloud (free) for a public link:
1. Push this folder to GitHub
2. Go to share.streamlit.io → New app → Select repo
3. Get a public URL like: https://your-name-materials-screening.streamlit.app

Run locally: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import json
import time
from typing import Dict, List, Optional

# ─── Page Config ───
st.set_page_config(
    page_title="Materials Screening",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───
st.markdown("""
<style>
    .stAlert > div { padding: 0.5rem 1rem; }
    .rule-pass { color: #28a745; font-weight: 500; }
    .rule-fail { color: #dc3545; font-weight: 500; }
    .rule-warn { color: #ffc107; font-weight: 500; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #007bff;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { padding: 8px 16px; }
</style>
""", unsafe_allow_html=True)

# ─── Import Rule Engine ───
@st.cache_resource
def load_rule_engine():
    """Load the chemistry rule engine (cached)."""
    try:
        from chemistry_rules import ChemistryRuleEngine
        return ChemistryRuleEngine(strict=False)
    except Exception as e:
        st.error(f"Failed to load rule engine: {e}")
        return None

engine = load_rule_engine()

# ─── Session State ───
if "screening_results" not in st.session_state:
    st.session_state.screening_results = []
if "current_formula" not in st.session_state:
    st.session_state.current_formula = ""

# ─── Sidebar ───
with st.sidebar:
    st.title("🧪 Materials Screening")
    st.caption("Chemistry rules + ML screening")

    st.divider()

    # Mode selector
    mode = st.radio(
        "Mode",
        ["Single Formula", "Chemical System", "Batch Upload"],
        help="Choose screening mode"
    )

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")
    strict_mode = st.checkbox("Strict mode (warnings = failures)", value=False)
    if strict_mode and engine:
        engine.strict = True
    elif engine:
        engine.strict = False

    show_details = st.checkbox("Show rule details", value=True)

    st.divider()

    # Info
    with st.expander("ℹ️ About"):
        st.markdown("""
        **Rules Applied:**
        - Charge balance
        - Oxidation states
        - Electronegativity
        - Radius ratio (with structure)
        - Perovskite tolerance factor
        - Spinel site preferences
        - Peroxide/superoxide check
        - Pauling's rules
        - Valence electron count

        **Data Sources:**
        - Materials Project (structures, Pourbaix)
        - MACE ML potentials (relaxation)
        - ICSD statistics (oxidation states)
        """)

# ─── Main Content ───
st.title("🔬 Materials Stability Screening")
st.caption("Fast chemical feasibility check → ML relaxation → Thermodynamic stability")

# ─── Tabs ───
tab1, tab2, tab3, tab4 = st.tabs([
    "🧪 Single Formula",
    "📊 Chemical System",
    "📈 Results History",
    "📚 Rule Reference"
])

# ═══════════════════════════════════════════════════════
# TAB 1: SINGLE FORMULA
# ═══════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Input Formula")

        formula = st.text_input(
            "Chemical formula",
            value=st.session_state.current_formula,
            placeholder="e.g., CsPbI3, LiFePO4, NaCl, BaTiO3",
            help="Enter any chemical formula. Charge balance will be checked."
        ).strip()

        # Quick examples
        st.caption("Quick examples:")
        example_cols = st.columns(4)
        examples = ["CsPbI3", "LiFePO4", "NaCl", "BaTiO3", "Fe2O3", "MgAl2O4", "SrTiO3", "LaAlO3"]
        for i, ex in enumerate(examples):
            with example_cols[i % 4]:
                if st.button(ex, key=f"ex_{ex}", use_container_width=True):
                    st.session_state.current_formula = ex
                    st.rerun()

        # Structure input (optional)
        st.divider()
        st.subheader("Optional: Structure")
        struct_input = st.radio(
            "Structure source",
            ["None (composition only)", "Upload CIF", "From Materials Project (needs API key)"],
            horizontal=False
        )

        structure = None
        if struct_input == "Upload CIF":
            uploaded = st.file_uploader("Upload CIF file", type=["cif"])
            if uploaded:
                try:
                    from pymatgen.core import Structure
                    structure = Structure.from_str(uploaded.read().decode(), fmt="cif")
                    st.success(f"Loaded: {structure.composition.reduced_formula} ({len(structure)} atoms)")
                except Exception as e:
                    st.error(f"Failed to parse CIF: {e}")

        elif struct_input == "From Materials Project (needs API key)":
            mp_key = st.text_input("MP API Key", type="password", placeholder="Get from materialsproject.org/open")
            mp_formula = st.text_input("MP Formula to fetch", placeholder="e.g., CsPbI3")
            if st.button("Fetch from MP") and mp_key and mp_formula:
                try:
                    from pymatgen.ext.matproj import MPRester
                    with MPRester(mp_key) as mpr:
                        docs = mpr.materials.summary.search(
                            formula=mp_formula,
                            fields=["material_id", "structure", "energy_above_hull"]
                        )
                        if docs:
                            structure = docs[0].structure
                            st.success(f"Fetched {docs[0].material_id}: E_hull={docs[0].energy_above_hull:.4f} eV")
                        else:
                            st.warning("No structures found")
                except Exception as e:
                    st.error(f"MP fetch failed: {e}")

        # Run button
        st.divider()
        run_btn = st.button("🚀 Run Screening", type="primary", use_container_width=True, disabled=not formula)

    with col2:
        st.subheader("Results")

        if run_btn and formula and engine:
            with st.spinner("Running chemistry rules..."):
                result = engine.evaluate(formula, structure=structure)

            # Store in history
            st.session_state.screening_results.insert(0, {
                "formula": formula,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "result": result
            })
            st.session_state.current_formula = formula

            # Display
            passed = result["passed"]
            score = result["score"]

            # Big status
            if passed:
                st.success(f"## ✅ PASSED (Score: {score:.0%})")
            else:
                st.error(f"## ❌ FAILED (Score: {score:.0%})")

            # Metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Rules Passed", f"{int(score * len(result['details']))}/{len(result['details'])}")
            m2.metric("Errors", len(result["failed_rules"]))
            m3.metric("Warnings", len(result["warnings"]))

            # Rule details
            if show_details:
                st.divider()
                st.subheader("Rule Breakdown")

                for detail in result["details"]:
                    icon = "✅" if detail.passed else ("⚠️" if detail.severity == "warning" else "❌")
                    severity_class = "rule-pass" if detail.passed else ("rule-warn" if detail.severity == "warning" else "rule-fail")

                    with st.expander(f"{icon} {detail.name.replace('_', ' ').title()}", expanded=not detail.passed):
                        st.markdown(f"<span class='{severity_class}'>{detail.message}</span>", unsafe_allow_html=True)
                        if detail.details:
                            st.json(detail.details)

            # Next steps
            st.divider()
            st.subheader("🎯 Next Steps")
            if passed:
                st.info("""
                **This composition passes chemical feasibility rules.** Next steps for full screening:
                1. **Structure generation** — prototype substitution or ML generation
                2. **ML relaxation** — MACE/CHGNet (seconds on GPU)
                3. **Convex hull** — vs Materials Project (thermodynamic stability)
                4. **Pourbaix diagram** — aqueous stability
                5. **Hydrolysis screening** — moisture degradation
                6. **Phonons** — thermal stability (needs DFT)
                """)
            else:
                st.warning("""
                **Fix the failed rules first:**
                - **Charge balance**: Adjust stoichiometry or oxidation states
                - **Oxidation states**: Use common states from the reference table
                - **Radius ratio**: Check coordination environment matches ionic radii
                """)

# ═══════════════════════════════════════════════════════
# TAB 2: CHEMICAL SYSTEM (Enumeration)
# ═══════════════════════════════════════════════════════
with tab2:
    st.subheader("Screen a Chemical System")

    col1, col2 = st.columns([1, 2])

    with col1:
        chemsys = st.text_input(
            "Chemical system (elements separated by -)",
            value="Li-Fe-O",
            placeholder="e.g., Li-Fe-O, Cs-Pb-I, Ba-Ti-O"
        )

        max_atoms = st.slider("Max atoms per formula", 4, 20, 8)
        max_compositions = st.slider("Max compositions to test", 10, 200, 50)

        if st.button("🔍 Enumerate & Screen", type="primary", disabled=not chemsys):
            if not engine:
                st.error("Rule engine not loaded")
            else:
                with st.spinner("Enumerating compositions..."):
                    # Enumerate
                    from pymatgen.core import Composition, Element
                    from itertools import product

                    elements = [Element(el.strip()) for el in chemsys.split("-")]
                    compositions = []

                    ox_states = {}
                    for el in elements:
                        ox_states[el.symbol] = el.common_oxidation_states or [0]

                    n_elements = len(elements)
                    for counts in product(range(1, max_atoms), repeat=n_elements):
                        if sum(counts) > max_atoms:
                            continue

                        # Charge balance check
                        balanced = False
                        for ox_combo in product(*[ox_states[el.symbol] for el in elements]):
                            total = sum(c * o for c, o in zip(counts, ox_combo))
                            if total == 0:
                                balanced = True
                                break
                        if not balanced:
                            continue

                        formula_parts = []
                        for el, count in zip(elements, counts):
                            if count > 0:
                                formula_parts.append(f"{el.symbol}{count if count > 1 else ''}")
                        formula = "".join(formula_parts)
                        anon = Composition(formula).anonymized_formula
                        compositions.append((formula, anon))

                    # Deduplicate
                    unique = list(dict.fromkeys(compositions))[:max_compositions]

                    # Screen each
                    results = []
                    progress = st.progress(0)
                    for i, (formula, anon) in enumerate(unique):
                        result = engine.evaluate(formula)
                        results.append({
                            "formula": formula,
                            "anon": anon,
                            "passed": result["passed"],
                            "score": result["score"],
                            "errors": len(result["failed_rules"]),
                            "warnings": len(result["warnings"])
                        })
                        progress.progress((i + 1) / len(unique))

                    st.session_state[f"system_results_{chemsys}"] = results
                    st.success(f"Screened {len(results)} compositions")

    with col2:
        # Show results if exist
        key = f"system_results_{chemsys}"
        if key in st.session_state:
            results = st.session_state[key]
            df = pd.DataFrame(results)
            df = df.sort_values(["passed", "score"], ascending=[False, False])

            # Summary
            passed_count = df["passed"].sum()
            st.metric("Passed", f"{passed_count}/{len(df)}")

            # Table with coloring
            def color_passed(val):
                if val == True:
                    return "background-color: #d4edda"
                return "background-color: #f8d7da"

            st.dataframe(
                df.style.applymap(color_passed, subset=["passed"]).format({"score": "{:.0%}"}),
                use_container_width=True,
                height=400
            )

            # Download
            csv = df.to_csv(index=False)
            st.download_button(
                "📥 Download CSV",
                csv,
                f"screening_{chemsys.replace('-', '_')}.csv",
                "text/csv"
            )

# ═══════════════════════════════════════════════════════
# TAB 3: RESULTS HISTORY
# ═══════════════════════════════════════════════════════
with tab3:
    st.subheader("Screening History")

    if st.session_state.screening_results:
        for i, entry in enumerate(st.session_state.screening_results):
            with st.expander(f"{entry['formula']} — {entry['timestamp']} — {'✅' if entry['result']['passed'] else '❌'} ({entry['result']['score']:.0%})"):
                result = entry["result"]
                col1, col2, col3 = st.columns(3)
                col1.metric("Score", f"{result['score']:.0%}")
                col2.metric("Errors", len(result["failed_rules"]))
                col3.metric("Warnings", len(result["warnings"]))

                if result["failed_rules"]:
                    st.error("Failed: " + ", ".join(result["failed_rules"]))
                if result["warnings"]:
                    st.warning("Warnings: " + ", ".join(result["warnings"]))
    else:
        st.info("No screening history yet. Run a formula or chemical system first.")

# ═══════════════════════════════════════════════════════
# TAB 4: RULE REFERENCE
# ═══════════════════════════════════════════════════════
with tab4:
    st.subheader("Chemistry Rule Reference")

    rules_info = [
        ("Charge Balance", "error", "Total oxidation states must sum to zero. Checks all common oxidation state combinations."),
        ("Oxidation States", "warning", "Each element should use a known/common oxidation state from ICSD statistics."),
        ("Electronegativity", "warning", "Mean Pauling EN difference > 0.3 between elements (ensures bonding)."),
        ("Radius Ratio", "warning", "Pauling's rules: cation/anion radius ratio predicts coordination number. Needs structure."),
        ("Perovskite Tolerance", "warning", "Goldschmidt factor t = (r_A + r_X) / √2(r_B + r_X) for ABX₃. Stable: 0.8–1.0."),
        ("Spinel Preference", "info", "Cation site preferences in AB₂X₄: Zn/Cd/Li prefer tetrahedral; Fe/Cr/Mn prefer octahedral."),
        ("Peroxide Check", "warning", "Flags excess oxygen with peroxide formers (Li, Na, K, Rb, Cs, Ba, Sr, Ca)."),
        ("Pauling's Rules", "warning", "Basic ionic crystal rules: ≤6 elements, electrostatic valence, polyhedra sharing."),
        ("Valence Electron Count", "info", "Hume-Rothery e/a ratio for transition metal + metalloid intermetallics."),
    ]

    for name, severity, desc in rules_info:
        badge = "🔴" if severity == "error" else ("🟡" if severity == "warning" else "🔵")
        with st.expander(f"{badge} {name} ({severity})"):
            st.write(desc)

# ─── Footer ───
st.divider()
st.caption("🧪 Materials Screening • Built with Streamlit • Chemistry rules from Pauling, Goldschmidt, Shannon, ICSD statistics")