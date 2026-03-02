# GCAM-Virginia Uncertainty Analysis

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-TBD-blue.svg)](LICENSE)

Computational framework for the paper **"The Coupled Uncertainty of Carbon Removal and the Power Sector in Decarbonization Planning for Virginia."**  
This repository provides the code and workflow for large-ensemble Monte Carlo uncertainty quantification and variance-based Global Sensitivity Analysis (GSA) using the state-level Integrated Assessment Model **GCAM-USA**, with neural network surrogates making the GSA tractable.

**Journal:** Energy (Elsevier) — Submitted  
**Authors:** Kamiar Khayambashi¹, Parisa Javadi¹, Jay Fuhrman², Andres F. Clarens¹, Negin Alemazkoor¹  

¹ Department of Civil and Environmental Engineering, University of Virginia, Charlottesville, VA  
² School of Public Policy, University of Maryland, College Park, MD  

**Keywords:** Global Sensitivity Analysis, Integrated Assessment Model, Carbon Dioxide Removal, Decarbonization Pathways, Uncertainty Quantification, Energy Systems

---

## Summary

Climate mitigation requires integrating decarbonization plans with Carbon Dioxide Removal (CDR), but success depends on regional resources and is subject to deep uncertainties in technology availability, policy, and power-sector pathways. This study fills a gap in existing uncertainty analyses—which often focus on a narrow set of parameters—by developing a framework that integrates **GCAM-USA** for Virginia with:

1. **Large-ensemble Monte Carlo analysis** — thousands of plausible futures with unique combinations of technology costs, resource limits, and policy timelines  
2. **High-fidelity neural network surrogates** — fast, accurate emulators of GCAM-USA for sequestration and electricity outputs  
3. **Variance-based Global Sensitivity Analysis (GSA)** — Sobol total-effect indices to rank the uncertain inputs that drive outcomes  

**Main finding:** The commercial availability (emergence timing) of CDR technologies—rather than generator cost assumptions—dominates variance in both total CO₂ sequestration and electricity generation. Carbon-policy stringency and biomass availability play secondary roles. By reducing a high-dimensional problem to a small set of key drivers, the work supports robust, adaptive decarbonization planning (e.g., Virginia’s Clean Economy Act).

---

## What This Repository Implements

- **Monte Carlo engine:** Latin Hypercube Sampling over 70+ uncertain parameters (CDR and electricity costs, resource constraints, technology emergence years, CO₂ constraint trend); automated modification of GCAM XML inputs and parallel execution of GCAM-USA (2020–2050).  
- **Surrogate models:** Deep neural networks (PyTorch) with entity embeddings for categorical inputs (e.g., deployment years) and Min–Max scaling for numerical inputs; 5-fold cross-validation, early stopping, and evaluation via R² and related metrics.  
- **GSA:** Sobol method (SALib, Saltelli sampling); Total-Effect Index (ST_i) to identify and rank drivers of variance in sequestration and generation.  
- **Post-processing:** Correlation analysis (e.g., CDR–generation linkages), box plots (probabilistic vs. median-path comparison), and sensitivity plots (individual and aggregated by portfolio).

The workflow follows the paper’s methodology: define/sample uncertain inputs → run Monte Carlo with GCAM-USA → train and validate surrogates → run GSA on surrogates → analyze and visualize results.

---

## Repository Structure

```
gcam-virginia/
├── README.md                   # This file
├── MANIFEST.md                 # File inventory and workflow details
├── config.py                   # Paths, constants, directory setup
├── requirements.txt            # Python dependencies
├── .gitattributes              # Git LFS configuration
├── .gitignore
│
├── GCAM.zip (670 MB)           # GCAM installation used in the study (Git LFS)
│
├── gcamreader/                 # Local gcamreader package for GCAM I/O
│   ├── querymi.py              # GCAM database query interface
│   ├── ModelInterface/         # Java tools (BaseX, ModelInterface.jar)
│   └── tests/data/             # ⚠️ Place Monte Carlo .txt outputs HERE
│
├── data/                       # Input data (included)
│   ├── desal_states.csv
│   ├── NREL_ATB_GCAM_Techs_Params.xlsx   # Technology cost parameters (incl. skewed-normal fits)
│   ├── NREL_ATB_GCAM_Techs_Raw.xlsx      # Raw NREL ATB for distribution fitting
│   └── 2023-ATB-Data_Master_v9.0.xlsx    # NREL ATB 2023 (Git LFS)
│
└── src/
    ├── preprocessing/          # Extraction, outlier filtering, skewed-normal fitting (NREL/EIA)
    ├── modeling/               # Surrogate training, ONNX export, metrics aggregation
    ├── sensitivity/            # Sobol GSA (global_sensitivity_analysis.py)
    ├── post_processing/        # Correlation, box plots, Sobol plotting
    └── simulation/             # Monte Carlo runner (GCAM-USA)
```

The `results/` directory (figures, models, Sobol outputs) is created by `config.py` and is not in the repository.

---

## Installation

### Prerequisites

- Python 3.7+
- Java Runtime Environment (for GCAM and BaseX)
- Git LFS (for cloning; handles large files)

### Setup

```bash
# 1. Clone (Git LFS will fetch GCAM.zip and large data files)
git clone https://github.com/your-username/gcam-virginia-uncertainty.git
cd gcam-virginia-uncertainty

# 2. Dependencies
pip install -r requirements.txt

# 3. Create output directories (results/, results/models/, etc.)
python config.py

# 4. Extract GCAM
unzip GCAM.zip

# 5. Monte Carlo outputs: place all .txt outputs in gcamreader/tests/data/
```

---

## Usage

### End-to-end workflow (as in the paper)

```bash
# 1. Preprocessing (after Monte Carlo .txt files are in gcamreader/tests/data/)
python src/preprocessing/input_extraction.py
python src/preprocessing/output_extraction.py
python src/preprocessing/outlier_detection.py

# 2. Train surrogate models (DNNs, 5-fold CV)
python src/modeling/surrogate_training.py

# 3. GSA (Sobol on surrogates)
python src/sensitivity/global_sensitivity_analysis.py
python src/post_processing/sobol_plotting_cumulative.py

# 4. Post-processing and figures
python src/post_processing/correlation_analysis.py
python src/post_processing/box_plot_multipanel.py
```

### Running Monte Carlo simulations

```bash
# Requires GCAM extracted from GCAM.zip
python src/simulation/monte_carlo_runner.py
```

---

## Key technologies (paper-aligned)

- **GCAM-USA:** State-level IAM (energy, economy, land, climate); dynamic-recursive equilibrium; state-level resolution for Virginia and resource/policy heterogeneity.  
- **Uncertainty parameterization:** Skewed-normal fits to NREL ATB and EIA cost projections; PMFs for technology emergence years and CO₂ constraint trend; LHS over 70+ parameters.  
- **Surrogates:** PyTorch DNNs with embedding layers for categorical inputs; R² as primary fidelity metric (paper reports average R² ≈ 0.75 across outputs).  
- **GSA:** Sobol total-effect indices via SALib (Saltelli sampling); identification of a small set of drivers (e.g., CDR emergence, carbon policy, biomass) that explain most variance.

---

## Critical requirements

### Monte Carlo output location

All Monte Carlo output `.txt` files must be placed in:

```
gcamreader/tests/data/
```

The included `gcamreader` package locates these files via this path. Use this directory for the 25+ technology output files and input parameter files produced by the Monte Carlo runner.

### Git LFS

Large files are tracked with Git LFS:

- `GCAM.zip` (670 MB)
- `data/2023-ATB-Data_Master_v9.0.xlsx` (4.8 MB)

Install Git LFS before clone/push: <https://git-lfs.github.com/> → `git lfs install`.

---

## Citation

```bibtex
@article{khayambashi2026coupled,
  title={The Coupled Uncertainty of Carbon Removal and the Power Sector in Decarbonization Planning for Virginia},
  author={Khayambashi, Kamiar and Javadi, Parisa and Fuhrman, Jay and Clarens, Andres F and Alemazkoor, Negin},
  journal={Energy},
  year={2026},
  publisher={Elsevier},
  note={Submitted}
}
```

---

## License

MIT License. See [LICENSE](LICENSE).

---

## Contact

- **Kamiar Khayambashi** — University of Virginia  
- **Negin Alemazkoor** — University of Virginia  

---

## Acknowledgments

This work was supported by the **Climate Restoration Initiative (CRI)** of the University of Virginia Environmental Institute. The authors thank the GCAM development team at JGCRI and NREL’s Annual Technology Baseline for technology cost data.

---

For file-level descriptions and workflow details, see [MANIFEST.md](MANIFEST.md).  
For the exact chain of scripts (run order, inputs, and outputs), see [WORKFLOW_CHAIN.md](WORKFLOW_CHAIN.md).
