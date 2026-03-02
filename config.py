"""
Configuration file for GCAM-Virginia Analysis
Defines project directory structure and paths
"""
import os
import sys

# Get the project root directory (where this config.py file is located)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Add local gcamreader package to Python path
GCAMREADER_DIR = os.path.join(PROJECT_ROOT, 'gcamreader')
if GCAMREADER_DIR not in sys.path:
    sys.path.insert(0, GCAMREADER_DIR)

# Add src directory to Python path for imports
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Directory structure
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
MODELS_DIR = os.path.join(RESULTS_DIR, 'models')
SCALERS_DIR = os.path.join(MODELS_DIR, 'scalers')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')

# GCAM Reader package directories
# IMPORTANT: Monte Carlo output files (.txt) must be placed in gcamreader/tests/data/
# This is a limitation of the gcamreader package which uses pkg_resources to locate files
GCAMREADER_TESTS_DATA = os.path.join(GCAMREADER_DIR, 'tests', 'data')
GCAMREADER_OUTPUT_DIR = GCAMREADER_TESTS_DATA  # Alias for clarity

# Monte Carlo runner: parent dir for MC_Repos_* and MC_Results_* folders; GCAM source (extract GCAM.zip here or set path)
MC_WORK_PARENT = PROJECT_ROOT
GCAM_SOURCE_DIR = os.path.join(PROJECT_ROOT, 'GCAM')  # Extract GCAM.zip to this location

# Input data files
DESAL_STATES_CSV = os.path.join(DATA_DIR, 'desal_states.csv')
NREL_ATB_PARAMS = os.path.join(DATA_DIR, 'NREL_ATB_GCAM_Techs_Params.xlsx')
NREL_ATB_RAW = os.path.join(DATA_DIR, 'NREL_ATB_GCAM_Techs_Raw.xlsx')
NREL_ATB_MASTER = os.path.join(DATA_DIR, '2023-ATB-Data_Master_v9.0.xlsx')

# Processed data files
INPUTS_PROCESSED = os.path.join(RESULTS_DIR, 'inputs_processed.xlsx')
INPUTS_PROCESSED_FILTERED = os.path.join(RESULTS_DIR, 'inputs_processed_filtered.xlsx')

# Technology output file names
CDR_TECHNOLOGIES = [
    'biomass_base_IGCC_CCSs_0',
    'biomass_int_IGCC_CCSs_0',
    'biomass_base_conv_CCSs_0',
    'biomass_int_conv_CCSs_0',
    'hightemp_dac_NGs_0',
    'hightemp_dac_elecs_0',
    'lowtemp_DAC_heatpumps_0',
    'rock_weatherings_0',
    'biomass_H_CCSs_0',
    'FT_biofuels_CCS_level1s_0',
    'FT_biofuels_CCS_level2s_0',
    'cellulosic_ethanol_CCS_level1s_0',
    'cellulosic_ethanol_CCS_level2s_0',
    'direct_ocean_captures_0',
    'direct_ocean_captures_colocated_0',
    'slow_pyrolysis_biochars_0'
]

GENERATION_TECHNOLOGIES = [
    'gas_generations_0',
    'biomass_generations_0',
    'coal_generations_0',
    'hydro_generations_0',
    'nuclear_generations_0',
    'refined_liquids_generations_0',
    'rooftop_pv_generations_0',
    'solar_generations_0',
    'wind_generations_0'
]

ALL_TECHNOLOGIES = CDR_TECHNOLOGIES + GENERATION_TECHNOLOGIES

# Technology groupings for visualization
TECHNOLOGY_GROUPS = {
    "Biofuel CCS": [
        "FT_biofuels_CCS_level1s_0",
        "FT_biofuels_CCS_level2s_0",
        "cellulosic_ethanol_CCS_level1s_0",
        "cellulosic_ethanol_CCS_level2s_0"
    ],
    "DAC": [
        "hightemp_dac_NGs_0",
        "hightemp_dac_elecs_0",
        "lowtemp_DAC_heatpumps_0",
        "direct_ocean_captures_0"
    ],
    "Weathering": [
        "rock_weatherings_0"
    ],
    "Biochar": [
        "slow_pyrolysis_biochars_0"
    ],
    "Biomass H2": [
        "biomass_H_CCSs_0"
    ],
    "BECCS_Power": [
        "biomass_base_IGCC_CCSs_0",
        "biomass_int_IGCC_CCSs_0",
        "biomass_base_conv_CCSs_0",
        "biomass_int_conv_CCSs_0"
    ],
    "DOC": [
        "direct_ocean_captures_colocated_0"
    ]
}

# Categorical columns for ML models
CATEGORICAL_COLUMNS = [
    'Biomass supply elasticity, Global',
    'Land Use Change, Global',
    'CCS Storage, USA',
    'Net Zero trend, USA'
]

# Create directories if they don't exist
def setup_directories():
    """Create all necessary project directories"""
    directories = [
        DATA_DIR,
        RESULTS_DIR,
        MODELS_DIR,
        SCALERS_DIR,
        FIGURES_DIR
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("Project directories created successfully!")
    print(f"  - {DATA_DIR}")
    print(f"  - {RESULTS_DIR}")
    print(f"  - {MODELS_DIR}")
    print(f"  - {SCALERS_DIR}")
    print(f"  - {FIGURES_DIR}")

if __name__ == "__main__":
    setup_directories()
