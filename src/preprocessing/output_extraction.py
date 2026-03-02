"""
Output Extraction Script
========================

Extracts GCAM technology deployment outputs from Monte Carlo simulation text files.

⚠️ CRITICAL REQUIREMENT:
All Monte Carlo output .txt files MUST be placed in: gcamreader/tests/data/

This is a structural limitation of the gcamreader package which uses pkg_resources
to locate files. The package cannot read files from other directories.

Required files in gcamreader/tests/data/:
- biomass_base_IGCC_CCSs_0.txt (and 24 other technology output files)
- See DATA_REQUIREMENTS.md for complete list

Output:
- Saves extracted data as Excel files in results/ directory
"""

import os
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import GCAMREADER_TESTS_DATA, RESULTS_DIR

# Define the directory path
# IMPORTANT: Monte Carlo output .txt files must be placed in gcamreader/tests/data/
# This is a requirement of the gcamreader package structure
base_directory = GCAMREADER_TESTS_DATA
print(f"Reading Monte Carlo outputs from: {base_directory}")
print("Ensure all .txt files are in gcamreader/tests/data/ directory!")

# Define the file names
file_names = [
    'biomass_base_IGCC_CCSs_0.txt',
    'biomass_int_IGCC_CCSs_0.txt',
    'biomass_base_conv_CCSs_0.txt',
    'biomass_int_conv_CCSs_0.txt',
    'hightemp_dac_NGs_0.txt',
    'hightemp_dac_elecs_0.txt',
    'lowtemp_DAC_heatpumps_0.txt',
    'rock_weatherings_0.txt',
    'biomass_H_CCSs_0.txt',
    'FT_biofuels_CCS_level1s_0.txt',
    'FT_biofuels_CCS_level2s_0.txt',
    'cellulosic_ethanol_CCS_level1s_0.txt',
    'cellulosic_ethanol_CCS_level2s_0.txt',
    'direct_ocean_captures_0.txt', 
    'slow_pyrolysis_biochars_0.txt'
]

# Initialize a dictionary to store data frames for each file, removing the .txt extension from the key
data_frames = {os.path.splitext(name)[0]: pd.DataFrame() for name in file_names}

# Iterate over each file name
for file_name in file_names:
    file_path = os.path.join(base_directory, file_name)
    
    # Check if the file exists
    if os.path.exists(file_path):
        with open(file_path, 'r') as file:
            content = file.read().strip()
            
            if 'Name: value, dtype: float64' in content:
                # Process as Series (pandas format)
                series_data = content.split('Name: value, dtype: float64')
                data = []
                for series in series_data:
                    # Split the series into lines and process if not empty
                    lines = series.strip().split('\n')
                    if lines and lines[0].strip():
                        # Extract the values from the lines
                        values = [float(line.split()[1]) for line in lines if line.strip()]
                        data.append(values)
                
                # Convert the list of lists to a DataFrame
                data_frames[os.path.splitext(file_name)[0]] = pd.DataFrame(data)
            
            else:
                # Process as list of numbers (the default format)
                data = []
                for line in content.splitlines():
                    values = eval(line.strip())
                    data.append(values)
                
                # Convert the data into a DataFrame
                data_frames[os.path.splitext(file_name)[0]] = pd.DataFrame(data)
    
# Save data to Excel files
results_dir = RESULTS_DIR
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

for key, df in data_frames.items():
    if not df.empty:
        excel_path = os.path.join(results_dir, f"{key}.xlsx")
        df.to_excel(excel_path, index=False, header=False)
        print(f"Data saved to {excel_path}")
