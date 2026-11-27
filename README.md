# 🧪 Materials Screening Web App

Fast chemical feasibility screening for materials discovery. Checks 9 chemistry rules instantly, screens entire chemical systems, and provides a path to full ML/DFT stability analysis.

## 🚀 Quick Start

### Local
```bash
# Clone
git clone https://github.com/YOUR_USERNAME/materials-screening.git
cd materials-screening

# Install dependencies
pip install -r requirements.txt

# Run
streamlit run streamlit_app.py
```
Opens at **http://localhost:8501**

### Deploy to Streamlit Cloud (Free Public URL)
1. Fork this repo to your GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → Sign in with GitHub
3. Click **"New app"** → Select repo → Main file: `streamlit_app.py`
4. Click **Deploy** → Get URL like `https://yourname-materials-screening.streamlit.app`

## 📁 Project Structure

```
materials-screening/
├── streamlit_app.py       # Main web app (Streamlit)
├── chemistry_rules.py     # Rule engine (9 chemistry rules)
├── requirements.txt       # Python dependencies
├── prototype_materials_screening.ipynb  # Full ML/DFT pipeline (Colab)
├── materials_screening_design.md        # Production architecture doc
└── README.md              # This file
```

## 🔬 Features

### Single Formula Screening
- Type any formula (e.g., `CsPbI3`, `LiFePO4`, `BaTiO3`)
- Instant 9-rule check:
  - ✅ Charge balance
  - ✅ Oxidation states (ICSD statistics)
  - ✅ Electronegativity (Pauling)
  - ✅ Radius ratio / coordination (Pauling's rules)
  - ✅ Perovskite tolerance factor (Goldschmidt)
  - ✅ Spinel site preferences
  - ✅ Peroxide/superoxide risk
  - ✅ Pauling's rules (ionic crystals)
  - ✅ Valence electron count (Hume-Rothery)
- Optional: Upload CIF or fetch from Materials Project for structure-based rules

### Chemical System Enumeration
- Enter system like `Li-Fe-O` or `Cs-Pb-I`
- Auto-generates charge-balanced compositions
- Screens all at once → download CSV results

### Results History
- Tracks all screenings in session
- Expandable detail view for each

## ⚙️ Configuration

### Materials Project API Key (Optional)
For structure fetching and full stability analysis:
1. Get free key at [materialsproject.org/open](https://materialsproject.org/open)
2. Enter in app sidebar → "From Materials Project"

### Strict Mode
Sidebar checkbox: treats warnings as failures (for production screening pipelines)

## 🧪 Full ML/DFT Pipeline (Notebook)

The `prototype_materials_screening.ipynb` includes the complete pipeline:
1. Chemistry rules pre-filter
2. Prototype substitution from Materials Project
3. MACE ML potential relaxation (GPU, seconds/structure)
4. Convex hull stability vs MP database
5. Pourbaix diagrams (aqueous stability)
6. Hydrolysis/degradation screening
7. Phonon workflow (thermal stability - needs VASP/QE)

**Run in Google Colab** (free GPU) or locally.

## 🏗️ Production Architecture

See `materials_screening_design.md` for:
- 16-week implementation roadmap
- Database schema (PostgreSQL + MongoDB + S3)
- Cloud deployment (AWS Batch / GCP Batch)
- FireWorks workflow orchestration
- FastAPI + React dashboard design

## 📚 Rule References

| Rule | Basis |
|------|-------|
| Charge Balance | Fundamental |
| Oxidation States | ICSD statistics (most frequent states) |
| Electronegativity | Pauling scale |
| Radius Ratio | Pauling, *J. Am. Chem. Soc.* (1929) |
| Perovskite Tolerance | Goldschmidt, *Naturwissenschaften* (1926) |
| Spinel Preference | Shannon radii + site preference data |
| Peroxide Check | Known peroxide formers |
| Pauling's Rules | Pauling (1929) - 5 rules for ionic crystals |
| Valence Electron Count | Hume-Rothery rules for intermetallics |

## 🛠️ Development

### Recommended IDE: **VS Code** (free) or **PyCharm Community** (free)
- Both have excellent Python support, Jupyter integration, Git
- VS Code: lighter, great extensions (Python, Pylance, Jupyter)
- PyCharm: more built-in refactoring, database tools

### Not Notepad
Notepad lacks syntax highlighting, linting, debugging, Git integration. Use a proper IDE.

## 📄 License

MIT — Use freely for research and commercial projects.

## 🤝 Contributing

Issues and PRs welcome! Areas to expand:
- More structure types (antiperovskite, Ruddlesden-Popper, etc.)
- ML formation energy pre-screen
- Integration with `atomate2`/`FireWorks` for DFT workflows
- Authentication/multi-user for deployed version