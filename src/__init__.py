"""
GCAM-Virginia Uncertainty Analysis Package
==========================================

Core computational workflow for uncertainty quantification in carbon dioxide removal (CDR)
and electricity generation scenarios for Virginia decarbonization planning.

Package Structure:
-----------------

preprocessing/
    - input_extraction: Extract GCAM input parameters from Monte Carlo outputs
    - output_extraction: Extract GCAM technology outputs from text files
    - file_combination: Combine multiple Monte Carlo run results
    - outlier_detection: Identify and filter statistical outliers
    - outputs_grouping: Group filtered outputs into workbooks
    - skewed_normal_fitting: Fit skewed-normal distributions to NREL ATB data

modeling/
    - surrogate_training: Train neural network surrogate models
    - pytorch_onnx_conversion: Export models to ONNX format
    - surrogate_metrics_aggregation: Aggregate model performance metrics

sensitivity/
    - global_sensitivity_analysis: Perform Sobol variance-based GSA

post_processing/
    - correlation_analysis: CDR-generation correlation matrices
    - box_plot_multipanel: Box plots (individual + grouped multi-panel)
    - sobol_plotting: Individual Sobol index plots per technology
    - sobol_plotting_cumulative: Grouped portfolio, per-tech top-15, and multi-panel GSA figures

simulation/
    - monte_carlo_runner: Parallelized GCAM Monte Carlo framework

Usage:
------
Run scripts from the project root directory to ensure config.py is accessible.

Example:
    python src/preprocessing/input_extraction.py
    python src/preprocessing/skewed_normal_fitting.py
    python src/modeling/surrogate_training.py
    python src/sensitivity/global_sensitivity_analysis.py
    python src/post_processing/sobol_plotting_cumulative.py
"""

import sys
import os

# Add parent directory to path for config import
_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

__version__ = "1.0.0"
__author__ = "Kamiar Khayambashi, Parisa Javadi, Jay Fuhrman, Andres F. Clarens, Negin Alemazkoor"
__paper__ = "The Coupled Uncertainty of Carbon Removal and the Power Sector in Decarbonization Planning for Virginia"
__journal__ = "Energy (Elsevier)"
__status__ = "Submitted"
