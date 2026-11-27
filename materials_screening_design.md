# High-Throughput Computational Materials Screening Platform
## Technical Design Document

---

## Executive Summary

**Goal**: Build an automated platform to screen hypothetical chemical compositions for thermodynamic stability, phase behavior, and environmental degradation (air/moisture/heat) with experimental-grade accuracy.

**Target**: Screen 10,000–100,000 hypothetical compositions per campaign on cloud GPUs.

**Accuracy Tier**: Experimental-grade → DFT (PBE+U, SCAN, or r2SCAN) with phonon validation for key candidates, ML potentials (MACE/CHGNet/Orb) for high-throughput pre-screening.

---

## 1. System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ORCHESTRATION LAYER                          │
│  FireWorks / AiiDA / Prefect → DAG of workflows, retry logic,       │
│  resource allocation, provenance tracking                           │
└─────────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│  STRUCTURE    │    │   DFT/ML      │    │  ANALYSIS     │
│  GENERATION   │    │   ENGINE      │    │  PIPELINE     │
│               │    │               │    │               │
│ • Enumerate   │───▶│ • VASP/QE     │───▶│ • Convex hull │
│   compositions│    │ • MACE/CHGNet │    │ • Pourbaix    │
│ • Prototype   │    │ • Phonons     │    │ • Degradation │
│   substitution│    │ • NEB         │    │   pathways    │
│ • ML-guided   │    │ • MD          │    │ • Phase diag. │
└───────────────┘    └───────────────┘    └───────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                                   │
│  PostgreSQL (metadata, workflows) + MongoDB (structures, outputs)  │
│  S3/MinIO (CHGCAR, WAVECAR, trajectories)                          │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core Workflows

### 2.1 Composition Enumeration
- **Input**: Chemical space definition (e.g., "A₂BB'X₆ perovskites", "ternary oxides")
- **Strategy**: 
  - Prototype substitution from ICSD/MP structures
  - Charge-balanced combinatorial enumeration
  - ML-guided candidate prioritization (formation energy predictor)
- **Output**: List of composition + prototype structure pairs

### 2.2 Relaxation & Static Calculations (DFT)
```
Structure → PBE Relax → PBE Static → (SCAN/r2SCAN single-point) → Phonons (if stable)
```
- **Convergence**: ENCUT ≥ 520 eV, k-spacing ≤ 0.03 Å⁻¹, EDIFF = 1e-6
- **Hubbard U**: Anisotropic U for transition metals (from Materials Project)
- **Output**: Final structure, total energy, forces, stress, band gap, magnetic moment

### 2.3 ML Potential Pre-screening (100–1000× speedup)
- **Models**: MACE-MP-0, CHGNet, Orb-v2, or SevenNet
- **Workflow**: ML relax → filter (E_hull < 100 meV/atom) → DFT refine
- **Uncertainty quantification**: Ensemble variance or MACE committee

### 2.4 Thermodynamic Stability
- **Convex hull**: pymatgen `PhaseDiagram` against all competing phases (MP + OQMD)
- **Metrics**: 
  - Energy above hull (E_hull) 
  - Decomposition reaction
  - Metastability threshold: ≤ 50 meV/atom (synthesizable), ≤ 100 meV/atom (possible)

### 2.5 Environmental Stability
| Environment | Method | Output |
|-------------|--------|--------|
| **O₂ (oxidation)** | Pourbaix diagram (pymatgen + Materials Project redox couples) | Stability window in (pH, V) space |
| **H₂O (hydrolysis)** | Reaction energy: compound + H₂O → oxides/hydroxides | ΔG_rxn, kinetic barriers (NEB) |
| **CO₂ (carbonation)** | Reaction with CO₂ → carbonates | ΔG, T-P phase boundary |
| **Thermal** | Phonons (finite displacement) + QHA | T-dependent free energy, melting T estimate |
| **Mechanical** | Elastic tensor → Born criteria, Debye T | Ductility, hardness, thermal conductivity |

### 2.6 Degradation Pathway Mapping
- **Reactant generation**: All possible products from MP within chemical system
- **Reaction network**: Graph of decomposition reactions (kinetic + thermodynamic)
- **Rate estimation**: NEB barriers → Arrhenius → lifetime at target T

---

## 3. Computational Resource Estimates

| Task | CPU-hours/structure | GPU-hours (ML) | Notes |
|------|---------------------|----------------|-------|
| ML relax (MACE) | — | 0.01–0.05 | 100 atoms, 100 steps |
| PBE relax (VASP) | 2–20 | — | 20–100 atoms |
| SCAN static | 10–50 | — | Single-point |
| Phonons (finite diff) | 50–500 | — | 2×3N displacements |
| NEB (5 images) | 50–200 | — | Per reaction |
| **Full DFT campaign (1000 cand.)** | **~50,000** | — | Need HPC or cloud batch |
| **ML pre-screen (10,000)** | — | **~200** | Single A100 |

**Cloud Strategy** (AWS Batch / GCP Batch / Azure Batch):
- DFT: `c5.24xlarge` (96 vCPU) or `hpc6a.48xlarge` (192 vCPU, AMD EPYC)
- ML: `g5.xlarge` (1×A10G) or `p4d.24xlarge` (8×A100)
- Spot instances for fault-tolerant workloads (80% cost savings)

---

## 4. Database Schema

### PostgreSQL (Workflow & Metadata)
```sql
-- Compositions to screen
CREATE TABLE compositions (
    id UUID PRIMARY KEY,
    formula VARCHAR(50),
    anonymous_formula VARCHAR(50),
    chemical_system VARCHAR(100),
    prototype_id UUID REFERENCES prototypes(id),
    spacegroup INT,
    source VARCHAR(50),  -- 'enum', 'ml_proposed', 'user'
    priority FLOAT,
    status VARCHAR(20),  -- 'pending', 'running', 'completed', 'failed'
    created_at TIMESTAMP
);

-- DFT calculations
CREATE TABLE calculations (
    id UUID PRIMARY KEY,
    composition_id UUID REFERENCES compositions(id),
    task_type VARCHAR(30),  -- 'relax', 'static', 'phonon', 'neb', 'pourbaix'
    code VARCHAR(20),       -- 'vasp', 'qe', 'mace', 'chgnet'
    parameters JSONB,       -- input settings
    status VARCHAR(20),
    energy_per_atom FLOAT,
    forces_max FLOAT,
    stress_max FLOAT,
    band_gap FLOAT,
    magnetic_moment FLOAT,
    output_path TEXT,       -- S3 path to outputs
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    error_message TEXT
);

-- Phase diagram entries
CREATE TABLE phase_stability (
    id UUID PRIMARY KEY,
    composition_id UUID REFERENCES compositions(id),
    e_hull_meV FLOAT,
    decomp_reaction TEXT,
    is_stable BOOLEAN,
    metastable_limit_meV FLOAT,  -- 50 or 100
    competing_phases JSONB,      -- list of {formula, energy, amount}
    calculated_at TIMESTAMP
);

-- Environmental stability
CREATE TABLE environmental_stability (
    id UUID PRIMARY KEY,
    composition_id UUID REFERENCES compositions(id),
    env_type VARCHAR(20),  -- 'pourbaix', 'hydrolysis', 'carbonation', 'thermal'
    conditions JSONB,      -- {pH: 7, T: 298, pO2: 0.21, pH2O: 0.03}
    stable BOOLEAN,
    delta_g FLOAT,         -- reaction free energy (eV/atom)
    barrier_eV FLOAT,      -- NEB barrier if computed
    lifetime_hours FLOAT,  -- estimated at conditions
    products JSONB
);
```

### MongoDB (Structures & Large Arrays)
```javascript
// structures collection
{
  _id: ObjectId,
  composition_id: UUID,
  calculation_id: UUID,
  structure: {  // pymatgen Structure.as_dict()
    lattice: {a, b, c, alpha, beta, gamma},
    sites: [{species: [{element, ocu}], coords, label}],
    charge: 0
  },
  forces: [[fx, fy, fz], ...],  // only if needed
  stress: [[xx, xy, xz], ...],
  charge_density_path: "s3://bucket/chgcar/...",
  wavefunction_path: "s3://bucket/wavecar/..."
}

// trajectories collection (for MD/NEB)
{
  _id: ObjectId,
  calculation_id: UUID,
  frames: [{
    step: 0,
    structure: {...},
    energy: -123.45,
    forces: [...],
    temperature: 300
  }]
}
```

---

## 5. Software Stack

| Layer | Technology | Rationale |
|-------|------------|-----------|
| **Orchestration** | FireWorks + FWQueueAdapter | Battle-tested at MP, handles HPC queues |
| **DFT** | VASP 6.x (primary), Quantum ESPRESSO (backup) | VASP: best PAW, performance, support |
| **ML Potentials** | MACE (MP-0), CHGNet, Orb, SevenNet | MACE: best accuracy/speed for solids |
| **Analysis** | pymatgen, mp-api, phonopy, pymatgen.analysis.pourbaix | Standard ecosystem |
| **Database** | PostgreSQL + MongoDB + S3/MinIO | Relational metadata + flexible structures |
| **API/Backend** | FastAPI + SQLAlchemy + Celery | Async, type-safe, scalable |
| **Frontend** | React + MUI + Plotly/D3 | Interactive phase diagrams, Pourbaix plots |
| **Deployment** | Terraform + Kubernetes (EKS/GKE) or AWS Batch | Reproducible, scalable |
| **Monitoring** | Prometheus + Grafana + Sentry | Observability |

---

## 6. Key Python Packages & Versions

```toml
# pyproject.toml core dependencies
[project]
dependencies = [
    "pymatgen>=2024.2.20",
    "mp-api>=0.35.0",
    "phonopy>=2.23.0",
    "ase>=3.23.0",
    "mace-torch>=0.3.0",
    "chgnet>=0.1.0",
    "orb-models>=0.1.0",
    "fireworks>=2.0.3",
    "atomate2>=0.0.12",
    "custodian>=2024.1.0",
    "pymongo>=4.6.0",
    "sqlalchemy>=2.0.0",
    "asyncpg>=0.29.0",
    "fastapi>=0.109.0",
    "uvicorn>=0.27.0",
    "boto3>=1.34.0",
    "minio>=7.2.0",
    "numpy>=1.26.0",
    "scipy>=1.12.0",
    "pandas>=2.1.0",
    "plotly>=5.18.0",
    "pyyaml>=6.0",
    "python-dotenv>=1.0.0",
]
```

---

## 7. Implementation Roadmap

### Phase 1: Foundation (Weeks 1–3)
- [ ] Set up cloud infrastructure (VPC, batch queues, S3, RDS PostgreSQL, DocumentDB)
- [ ] Deploy FireWorks + MongoDB (launchpad)
- [ ] Implement composition enumeration (prototype substitution + charge balance)
- [ ] Basic DFT workflow: relax → static → parse → store

### Phase 2: ML Pre-screening (Weeks 3–5)
- [ ] Integrate MACE-MP-0 / CHGNet for fast relaxation
- [ ] Uncertainty quantification (ensemble variance)
- [ ] Active learning loop: ML → filter → DFT → retrain

### Phase 3: Stability Analysis (Weeks 5–8)
- [ ] Convex hull against MP + OQMD (via mp-api)
- [ ] Pourbaix diagrams (aqueous stability)
- [ ] Hydrolysis/carbonation reaction screening
- [ ] Phonon workflow (phonopy + VASP) for thermal stability

### Phase 4: Degradation Pathways (Weeks 8–12)
- [ ] Automated reaction network generation
- [ ] NEB calculations for key degradation reactions
- [ ] Kinetic modeling (Arrhenius → lifetime)
- [ ] T-P-X phase diagrams

### Phase 5: Platform Polish (Weeks 12–16)
- [ ] FastAPI backend + React dashboard
- [ ] Campaign management UI
- [ ] Results visualization (phase diagrams, Pourbaix, degradation trees)
- [ ] Export to CSV/JSON for publications
- [ ] Documentation + CI/CD

---

## 8. Minimal Working Prototype (Start Here)

See `prototype/` directory for a runnable Colab notebook that demonstrates:
1. Composition enumeration for a chemical system
2. MACE relaxation + hull distance (via MP)
3. Pourbaix diagram generation
4. Hydrolysis reaction screening

**This is your Week 1 deliverable.**

---

## 9. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| VASP license / access | High | Blocker | Use QE as fallback; negotiate VASP access early |
| DFT convergence failures | High | Delay | Custodian error handlers; robust INCAR defaults |
| ML potential hallucination | Medium | Wrong candidates | Uncertainty quantification; DFT validation gate |
| Cloud cost overrun | Medium | Budget | Spot instances; budget alerts; max concurrent limits |
| Data volume (TB scale) | Medium | Storage cost | Compress CHGCAR; lifecycle policies to Glacier |
| MP API rate limits | Low | Delay | Local MP mirror; cache aggressively |

---

## 10. References & Prior Art

- **Materials Project** (Jain et al., APL Materials 2013) – the gold standard
- **OQMD** (Kirklin et al., JOM 2015) – alternative database
- **MPComplete** (Saal et al., 2013) – workflow automation
- **atomate2** (Mathew et al., 2023) – FireWorks-based DFT workflows
- **MACE** (Batatia et al., NeurIPS 2022) – equivariant ML potential
- **CHGNet** (Deng et al., Nat. Mach. Intell. 2023) – graph neural network
- **Pourbaix** (Persson et al., PRB 2012) – aqueous stability
- **Phonopy** (Togo & Tanaka, Scr. Mater. 2015) – phonons

---

*Document version: 1.0 | Created: 2026-11-27*