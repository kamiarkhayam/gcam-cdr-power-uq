# Workflow Chain: Script Order, Inputs, and Outputs

This document describes **the order to run each script**, **where each script reads from**, and **what it writes**. Paths are relative to the project root (directory containing `config.py`).

---

## One-time setup

| Step | Command / action | Purpose |
|------|------------------|--------|
| 0a | `python config.py` | Creates `results/`, `results/models/`, `results/figures/`, etc. |
| 0b | `unzip GCAM.zip` | Extracts GCAM (e.g. to `GCAM/`) for the Monte Carlo runner. |
| 0c | *(Optional)* `python src/preprocessing/skewed_normal_fitting.py` | Reads **`data/NREL_ATB_GCAM_Techs_Raw.xlsx`** → fits skewed-normal params → **writes/updates `data/NREL_ATB_GCAM_Techs_Params.xlsx`**. Only needed if (re)generating the params file. |

---

## Where do Monte Carlo `.txt` files come from?

You need **all Monte Carlo output `.txt` files** in **`gcamreader/tests/data/`** before running the preprocessing chain below.

- **Option A — You run the Monte Carlo runner:**  
  `python src/simulation/monte_carlo_runner.py`  
  - **Reads:** `data/NREL_ATB_GCAM_Techs_Params.xlsx`, GCAM at `GCAM_SOURCE_DIR` (e.g. `GCAM/`), config (`MC_WORK_PARENT`, `GCAMREADER_TESTS_DATA`).  
  - **Writes:** `.txt` files to **`MC_WORK_PARENT/MC_Results_net_zero_Median/`** (and worker repos under `MC_WORK_PARENT/MC_Repos_net_zero_Median/`).  
  - **You must then copy** the `.txt` files from `MC_Results_net_zero_Median/` **into `gcamreader/tests/data/`** so the next steps can read them.

- **Option B — You already have `.txt` files:**  
  Put them directly in **`gcamreader/tests/data/`**.

- **Option C — You have multiple MC run folders to merge:**  
  Run **`python src/preprocessing/file_combination.py`**.  
  - **Reads:** Folders **`MC_Results_net_zero_1`**, **`MC_Results_net_zero_2`**, … under **`PROJECT_ROOT`** (config: `PROJECT_ROOT`).  
  - **Writes:** Combined `.txt` files into **`results/`**.  
  - **You must then copy** those `.txt` from **`results/`** into **`gcamreader/tests/data/`** so the extraction scripts (steps 1–2) can read them.

---

## Main chain (run in this order)

### 1. Input extraction  
**Script:** `python src/preprocessing/input_extraction.py`

| | |
|---|---|
| **Reads** | **`gcamreader/tests/data/*.txt`** (all input-parameter `.txt` files; excludes technology output files like `biomass_base_IGCC_CCSs_0.txt` and `log_file_worker_0.txt`). |
| **Writes** | **`results/inputs.xlsx`**, **`results/inputs_processed.xlsx`** |

---

### 2. Output extraction  
**Script:** `python src/preprocessing/output_extraction.py`

| | |
|---|---|
| **Reads** | **`gcamreader/tests/data/*.txt`** (technology output files only, e.g. `biomass_base_IGCC_CCSs_0.txt`, `gas_generations_0.txt`, etc.). |
| **Writes** | **`results/<tech>_0.xlsx`** (one Excel per technology, e.g. `results/biomass_base_IGCC_CCSs_0.xlsx`, `results/gas_generations_0.xlsx`, …). |

---

### 3. Outlier detection  
**Script:** `python src/preprocessing/outlier_detection.py`

| | |
|---|---|
| **Reads** | **`results/inputs_processed.xlsx`**, **`results/<tech>_0.xlsx`** (all technology output workbooks from step 2). |
| **Writes** | **`results/inputs_processed_filtered.xlsx`**, **`results/<tech>_0_filtered.xlsx`** (filtered versions of inputs and each technology output). |

---

### 4. Outputs grouping  
**Script:** `python src/preprocessing/outputs_grouping.py`

| | |
|---|---|
| **Reads** | **`results/*_0_filtered.xlsx`** (all filtered technology workbooks from step 3). |
| **Writes** | **`results/outputs_processed_filtered.xlsx`** (single workbook with one sheet per technology). |

---

### 5. Surrogate training  
**Script:** `python src/modeling/surrogate_training.py`

| | |
|---|---|
| **Reads** | **`results/inputs_processed_filtered.xlsx`**, **`results/<tech>_0_filtered.xlsx`** (filtered inputs and technology outputs from step 3). |
| **Writes** | **`results/models/*.pth`** (one PyTorch model per technology), **`results/models/scalers/*.pkl`** (metadata, scalers), **`results/models/metrics_report_*.txt`** (metrics). |

---

### 6. Global sensitivity analysis  
**Script:** `python src/sensitivity/global_sensitivity_analysis.py`

| | |
|---|---|
| **Reads** | **`results/models/*.pth`**, **`results/models/scalers/`** (trained surrogates and their scalers/metadata from step 5). |
| **Writes** | **`results/sobol/<tech>_sobol_indices.csv`** (Sobol total-effect indices per technology). |

---

### 7. Post-processing and figures (order optional)

These can be run in any order after step 6, using outputs from steps 4, 5, and 6.

| Script | Reads | Writes |
|--------|--------|--------|
| `python src/post_processing/sobol_plotting.py` | **`results/sobol/*_sobol_indices.csv`** | **`results/figures/gsa_plots/*_ST_indices.png`** (one per tech) |
| `python src/post_processing/sobol_plotting_cumulative.py` | **`results/sobol/*_sobol_indices.csv`** | **`results/figures/gsa_plots/*_grouped*.png`**, **`*_averaged_ST_indices.png`**, **`*_multipanel.png`** |
| `python src/post_processing/correlation_analysis.py` | **`results/outputs_processed_filtered.xlsx`** (from step 4) | **`results/figures/correlation_plots/*.png`** |
| `python src/post_processing/box_plot_multipanel.py` | **`results/*_0_filtered.xlsx`**, optionally **`results/deterministic/<tech>_0.xlsx`** | **`results/figures/box_plots/*.png`** (individual + non_generation_technologies.png, generation_technologies.png) |

---

## Optional / utility scripts

| Script | Reads | Writes |
|--------|--------|--------|
| `python src/modeling/pytorch_onnx_conversion.py` | **`results/models/*.pth`** | **`results/models/*.onnx`** (ONNX export of surrogates). |
| `python src/modeling/surrogate_metrics_aggregation.py` | **`results/models/metrics_report_*.txt`** | **`results/models/aggregated_metrics_new.xlsx`** (combined metrics table). |

---

## Visual summary of the chain

```
Setup:
  config.py                    → creates results/, results/models/, ...
  [Optional] skewed_normal_fitting.py   data/NREL_ATB_GCAM_Techs_Raw.xlsx → data/NREL_ATB_GCAM_Techs_Params.xlsx
  [Optional] monte_carlo_runner.py      data/NREL_ATB_*.xlsx, GCAM/ → MC_Results_net_zero_Median/*.txt
                                        → copy *.txt to gcamreader/tests/data/
  [Optional] file_combination.py        MC_Results_net_zero_1/, ... → results/*.txt
                                        → copy results/*.txt to gcamreader/tests/data/

Main chain:
  (1) input_extraction.py      gcamreader/tests/data/*.txt        → results/inputs.xlsx, results/inputs_processed.xlsx
  (2) output_extraction.py     gcamreader/tests/data/*.txt       → results/<tech>_0.xlsx
  (3) outlier_detection.py     results/inputs_processed.xlsx, results/*_0.xlsx
                                                                    → results/inputs_processed_filtered.xlsx, results/*_0_filtered.xlsx
  (4) outputs_grouping.py      results/*_0_filtered.xlsx          → results/outputs_processed_filtered.xlsx
  (5) surrogate_training.py    results/inputs_processed_filtered.xlsx, results/*_0_filtered.xlsx
                                                                    → results/models/*.pth, results/models/scalers/*, results/models/metrics_report_*.txt
  (6) global_sensitivity_analysis.py   results/models/*.pth, results/models/scalers/
                                                                    → results/sobol/*_sobol_indices.csv

Post-processing (any order after 6):
  sobol_plotting*.py            results/sobol/*.csv                → results/figures/gsa_plots/*.png
  correlation_analysis.py      results/outputs_processed_filtered.xlsx → results/figures/correlation_plots/*.png
  box_plot_*.py                results/*_0_filtered.xlsx          → results/figures/box_plots/*.png
```

---

## Quick reference: where inputs live

| Input | Location |
|-------|----------|
| Monte Carlo `.txt` (input params + tech outputs) | **`gcamreader/tests/data/`** |
| NREL ATB raw (for skewed-normal fitting) | **`data/NREL_ATB_GCAM_Techs_Raw.xlsx`** |
| NREL ATB params (for MC runner & fitting) | **`data/NREL_ATB_GCAM_Techs_Params.xlsx`** |
| GCAM installation | **`GCAM/`** (or path set in config as `GCAM_SOURCE_DIR`) |
| All other inputs to later steps | **`results/`** (produced by earlier steps in the chain) |

---

## Quick reference: where outputs go

| Output | Location |
|--------|----------|
| Extracted/processed inputs and tech outputs | **`results/`** (Excel workbooks) |
| Combined filtered outputs | **`results/outputs_processed_filtered.xlsx`** |
| Trained surrogates and scalers | **`results/models/`** (`.pth`, `.pkl`, metrics) |
| Sobol indices | **`results/sobol/`** (`.csv`) |
| Figures | **`results/figures/`** (`gsa_plots/`, `correlation_plots/`, `box_plots/`) |
| Monte Carlo runner raw outputs (before copy) | **`MC_WORK_PARENT/MC_Results_net_zero_Median/`** (default: project root) |
