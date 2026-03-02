# Repository Manifest

Complete inventory of all files in the GCAM-Virginia uncertainty analysis repository.

---

## Configuration Files (Root)

| File | Purpose |
|------|---------|
| `config.py` | Central configuration for all paths, constants, and directory structure |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project overview, setup, and citation |
| `MANIFEST.md` | This file — full repository inventory |
| `WORKFLOW_CHAIN.md` | Script run order and I/O summary |
| `LICENSE` | MIT License |
| `.gitattributes` | Git LFS configuration for large files (GCAM.zip, ATB master) |
| `.gitignore` | Git ignore rules (excludes results/, __pycache__, etc.) |

---

## Data Files

### GCAM Installation
| File | Size | Storage | Description |
|------|------|---------|-------------|
| `GCAM.zip` | 670 MB | Git LFS | Complete GCAM v6.0+ installation used in study |

### Input Data (`data/`)
| File | Size | Description |
|------|------|-------------|
| `desal_states.csv` | 800 bytes | State desalination reference data |
| `NREL_ATB_GCAM_Techs_Params.xlsx` | 59 KB | Technology cost parameters for Monte Carlo sampling |
| `NREL_ATB_GCAM_Techs_Raw.xlsx` | 59 KB | Raw NREL ATB data for distribution fitting |
| `2023-ATB-Data_Master_v9.0.xlsx` | 4.8 MB | NREL Annual Technology Baseline 2023 master dataset |

---

## Source Code (`src/`)

### Preprocessing Module (`src/preprocessing/`)
Data extraction and filtering from Monte Carlo simulation outputs.

| Script | Purpose | Inputs | Outputs |
|--------|---------|--------|---------|
| `input_extraction.py` | Extract input parameters from MC .txt files | `gcamreader/tests/data/*.txt` | `results/inputs.xlsx`, `results/inputs_processed.xlsx` |
| `output_extraction.py` | Extract technology outputs from MC .txt files | `gcamreader/tests/data/*.txt` | `results/*_0.xlsx` (25 files) |
| `file_combination.py` | Combine multiple MC run batches | Multiple MC result folders | Combined .txt files |
| `outlier_detection.py` | Filter statistical outliers | `results/inputs_processed.xlsx`, `results/*_0.xlsx` | `results/inputs_processed_filtered.xlsx`, `results/*_filtered.xlsx` |
| `outputs_grouping.py` | Group filtered outputs into workbook | `results/*_filtered.xlsx` | `results/outputs_processed_filtered.xlsx` |
| `skewed_normal_fitting.py` | Fit skewed-normal distributions to NREL ATB | `data/NREL_ATB_GCAM_Techs_Raw.xlsx` | `data/NREL_ATB_GCAM_Techs_Params.xlsx` (updated) |

### Modeling Module (`src/modeling/`)
Neural network surrogate model training and export.

| Script | Purpose | Inputs | Outputs |
|--------|---------|--------|---------|
| `surrogate_training.py` | Train PyTorch neural networks (K-fold CV) | `results/inputs_processed_filtered.xlsx`, `results/*_filtered.xlsx` | `results/models/*.pth`, `results/models/scalers/`, `results/models/metrics_report_*.txt` |
| `pytorch_onnx_conversion.py` | Export trained models to ONNX format | `results/models/*.pth` | `results/models/*.onnx` |
| `surrogate_metrics_aggregation.py` | Aggregate model performance metrics | `results/models/metrics_report_*.txt` | `results/models/aggregated_metrics_new.xlsx` |

### Sensitivity Analysis Module (`src/sensitivity/`)
Global sensitivity analysis using Sobol variance decomposition.

| Script | Purpose | Inputs | Outputs |
|--------|---------|--------|---------|
| `global_sensitivity_analysis.py` | Compute Sobol S1 and ST indices | `results/models/*.pth`, `results/models/scalers/` | `results/sobol/*_sobol_indices.csv` (150+ files) |

### Post-processing Module (`src/post_processing/`)
Publication-ready figures and analysis plots (visualization + Sobol plotting).

| Script | Purpose | Inputs | Outputs |
|--------|---------|--------|---------|
| `correlation_analysis.py` | CDR-generation correlation matrices over time | `results/outputs_processed_filtered.xlsx` | `results/figures/correlation_plots/*.png` |
| `box_plot_multipanel.py` | Box plots: individual per tech + grouped multi-panel (prob vs deterministic) | `results/*_filtered.xlsx` | `results/figures/box_plots/*.png` |
| `sobol_plotting.py` | Individual technology Sobol index plots (all variables per tech) | `results/sobol/*_sobol_indices.csv` | `results/figures/gsa_plots/*_ST_indices.png` |
| `sobol_plotting_cumulative.py` | Grouped portfolio plots, per-tech top-15, and multi-panel GSA figures | `results/sobol/*_sobol_indices.csv` | `results/figures/gsa_plots/*_grouped.png`, `*_averaged_ST_indices.png`, `*_multipanel.png` |

### Simulation Module (`src/simulation/`)
Monte Carlo simulation framework for GCAM.

| Script | Purpose | Inputs | Outputs |
|--------|---------|--------|---------|
| `monte_carlo_runner.py` | Parallelized GCAM Monte Carlo framework | `data/NREL_ATB_GCAM_Techs_Params.xlsx`, GCAM installation, XML configs | `gcamreader/tests/data/*.txt` (25+ files) |

---

## gcamreader Package (`gcamreader/`)

Local copy of the gcamreader package for GCAM database queries.

| Component | Description |
|-----------|-------------|
| `__init__.py` | Package initialization |
| `querymi.py` | Core GCAM BaseX database query interface |
| `ModelInterface/` | Java-based GCAM query tools |
| `ModelInterface/ModelInterface.jar` | Main Java interface |
| `ModelInterface/jars/BaseX-9.5.0.jar` | BaseX XML database |
| `tests/data/` | **Critical:** Place all Monte Carlo .txt output files here |
| `tests/test_querymi.py` | Unit tests for query interface |

---

## Workflow Overview

### 1. Monte Carlo Simulation
Run GCAM with probabilistic input sampling (requires GCAM installation):
```bash
python src/simulation/monte_carlo_runner.py
```
**Outputs:** 25+ technology .txt files → `gcamreader/tests/data/`

### 2. Data Preprocessing
Extract and filter Monte Carlo results:
```bash
python src/preprocessing/input_extraction.py
python src/preprocessing/output_extraction.py
python src/preprocessing/outlier_detection.py
```
**Outputs:** Cleaned datasets → `results/`

### 3. Surrogate Training
Train neural network emulators:
```bash
python src/modeling/surrogate_training.py
```
**Outputs:** Trained models → `results/models/`

### 4. Sensitivity Analysis
Compute Sobol indices and generate plots:
```bash
python src/sensitivity/global_sensitivity_analysis.py
python src/post_processing/sobol_plotting_cumulative.py
```
**Outputs:** Sensitivity results → `results/sobol/`, plots → `results/figures/`

### 5. Post-processing
Generate publication figures:
```bash
python src/post_processing/correlation_analysis.py
python src/post_processing/box_plot_multipanel.py
```
**Outputs:** Figures → `results/figures/`

---

## Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/your-username/gcam-virginia-uncertainty.git
cd gcam-virginia-uncertainty
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Create Output Directories
```bash
python config.py
# Creates: results/, results/models/, results/sobol/, results/figures/
```

### 4. Extract GCAM
```bash
unzip GCAM.zip
```

### 5. Place Monte Carlo Outputs
Copy all `.txt` files from your GCAM Monte Carlo runs to:
```
gcamreader/tests/data/
```

**Required files:**
- 25 technology output files (e.g., `biomass_base_IGCC_CCSs_0.txt`)
- Input parameter files (e.g., `biomass_inputs_0.txt`, `dac_ssp1_input1s_0.txt`)

---

## Git LFS Setup (For Publishing)

This repository uses Git LFS for large files (GCAM.zip - 670 MB).

### Publishing to GitHub:
```bash
# Install Git LFS: https://git-lfs.github.com/
git lfs install

# Initialize and push
git init
git add .
git commit -m "Initial commit: GCAM-Virginia uncertainty analysis"
git remote add origin https://github.com/your-username/gcam-virginia-uncertainty.git
git push -u origin main
```

Git LFS automatically handles large files. See `.gitattributes` for tracked files.

---

## Configuration

All paths and constants are centralized in `config.py`:

```python
# Key configuration variables:
PROJECT_ROOT          # Auto-detected repository root
DATA_DIR              # data/
RESULTS_DIR           # results/ (created by setup)
MODELS_DIR            # results/models/
GCAMREADER_TESTS_DATA # gcamreader/tests/data/ (MC outputs location)
NREL_ATB_PARAMS       # data/NREL_ATB_GCAM_Techs_Params.xlsx
```

Modify `config.py` to customize directory structure or add new technologies.

---

## Technologies Analyzed

### CDR Technologies (16)
- Biomass with CCS (BECCS): IGCC, conventional, hydrogen production
- Direct Air Capture (DAC): High-temp (NG/elec), low-temp (heat pumps)
- Direct Ocean Capture (DOC): Stand-alone, co-located
- Enhanced Rock Weathering (ERW)
- Biochar (slow pyrolysis)
- Biofuels with CCS: FT biofuels, cellulosic ethanol (2 capture levels each)

### Electricity Generation (9)
- Natural gas, coal, biomass
- Nuclear, hydropower
- Solar (utility, rooftop PV, concentrating)
- Wind
- Refined liquids

---

## Key Features

- **Parallelized Monte Carlo:** Multi-worker GCAM execution with probabilistic sampling
- **Categorical Embeddings:** Neural networks handle discrete policy choices (technology emergence)
- **Robust Training:** K-fold cross-validation, early stopping, target scaling
- **Comprehensive GSA:** Sobol indices for all technologies across 6 time periods (2025-2050)
- **Automated Visualization:** Publication-ready plots with customizable styling

---

## Performance Notes

- **Monte Carlo Simulation:** Hours to days (HPC recommended)
- **Data Preprocessing:** 5-20 minutes
- **Surrogate Training:** 2-6 hours (25 models, 3000 epochs each)
- **Sensitivity Analysis:** 30-60 minutes (N=1024 samples)
- **Visualization:** 5-15 minutes per script

---

## Troubleshooting

### "File not found" errors
**Solution:** Ensure MC output `.txt` files are in `gcamreader/tests/data/`

### Import errors
**Solution:** Run scripts from project root, not from subdirectories

### CUDA/GPU errors
**Solution:** PyTorch automatically uses CPU if CUDA unavailable

### Memory errors during training
**Solution:** Set `USE_N_ROWS = 1000` in `surrogate_training.py` for testing

---

## Citation

If you use this code, please cite:

> Khayambashi, K., Javadi, P., Fuhrman, J., Clarens, A.F., Alemazkoor, N. (2026). The Coupled Uncertainty of Carbon Removal and the Power Sector in Decarbonization Planning for Virginia. *Energy* (Elsevier). [Submitted]

---

## Additional Resources

- **GCAM Documentation:** http://jgcri.github.io/gcam-doc/
- **NREL ATB:** https://atb.nrel.gov/
- **SALib Documentation:** https://salib.readthedocs.io/

---

**Repository Version:** 1.0.0  
**Last Updated:** March 2026  
**Status:** Research code for submitted manuscript
