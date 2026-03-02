import os
import re
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_DIR

# Directory containing the result files
directory = MODELS_DIR

# Mapping for row names
plot_titles = {
    'biomass_base_IGCC_CCSs_0_filtered': 'Biomass Base IGCC with CCS',
    'biomass_int_IGCC_CCSs_0_filtered': 'Biomass Intermediate IGCC with CCS',
    'biomass_base_conv_CCSs_0_filtered': 'Biomass Base Conventional with CCS',
    'biomass_int_conv_CCSs_0_filtered': 'Biomass Intermediate Conventional with CCS',
    'direct_ocean_captures_0_filtered': 'Direct Ocean Capture (Stand-alone)',
    'direct_ocean_captures_colocated_0_filtered': 'Direct Ocean Capture (Co-located)',
    'hightemp_dac_NGs_0_filtered': 'High-Temperature DAC using Natural Gas',
    'hightemp_dac_elecs_0_filtered': 'High-Temperature DAC using Electricity',
    'lowtemp_DAC_heatpumps_0_filtered': 'Low-Temperature DAC using Heat Pumps',
    'rock_weatherings_0_filtered': 'Rock Weathering',
    'biomass_H_CCSs_0_filtered': 'Biomass Hydrogen with CCS',
    'FT_biofuels_CCS_level1s_0_filtered': 'FT Biofuels CCS Level 1',
    'FT_biofuels_CCS_level2s_0_filtered': 'FT Biofuels CCS Level 2',
    'cellulosic_ethanol_CCS_level1s_0_filtered': 'Cellulosic Ethanol CCS Level 1',
    'cellulosic_ethanol_CCS_level2s_0_filtered': 'Cellulosic Ethanol CCS Level 2',
    'slow_pyrolysis_biochars_0_filtered': 'Slow Pyrolysis Biochar',
    'gas_generations_0_filtered': 'Natural Gas Generation',
    'biomass_generations_0_filtered': 'Natural Gas Generation',
    'coal_generations_0_filtered': 'Coal Generation',
    'hydro_generations_0_filtered': 'Hydropower Generation',
    'nuclear_generations_0_filtered': 'Nuclear Generation',
    'refined_liquids_generations_0_filtered': 'Refined Liquids Generation',
    'rooftop_pv_generations_0_filtered': 'Rooftop PV Generation',
    'solar_generations_0_filtered': 'Utility Solar Generation',
    'wind_generations_0_filtered': 'Wind Generation'
}

# Updated regex patterns to capture metrics correctly
metrics_patterns = {
    "MSE_Mean": r"MSE: Mean = ([\d.e+-]+)",
    "MSE_Std": r"MSE: Mean = [\d.e+-]+, Std = ([\d.e+-]+)",
    "MAE_Mean": r"MAE: Mean = ([\d.e+-]+)",
    "MAE_Std": r"MAE: Mean = [\d.e+-]+, Std = ([\d.e+-]+)",
    "NRMSE_Mean": r"NRMSE: Mean = ([\d.e+-]+)",
    "NRMSE_Std": r"NRMSE: Mean = [\d.e+-]+, Std = ([\d.e+-]+)",
    "R2_Mean": r"R2: Mean = ([\d.e+-]+)",
    "R2_Std": r"R2: Mean = [\d.e+-]+, Std = ([\d.e+-]+)",
    "Test_MSE": r"Test Loss with unscaled values \(MSE\): ([\d.e+-]+)",
    "Test_MAE": r"Test Loss with unscaled values \(MAE\): ([\d.e+-]+)",
    "Test_NRMSE": r"Test Loss with unscaled values \(NRMSE\): ([\d.e+-]+)",
    "Test_RMSLE": r"Test RMSLE: ([\d.e+-]+)",
    "Test_R2": r"Test R2 Score: ([\d.e+-]+)"
}

# List to store extracted data
data = []

# Iterate over files in the directory
for filename in os.listdir(directory):
    if filename.endswith(".txt"):
        file_path = os.path.join(directory, filename)

        # Extract the base name from the file to match plot_titles
        base_name = filename.replace("metrics_report_", "").replace(".txt", "")

        # Skip if file name is not in mapping
        if base_name not in plot_titles:
            continue
        
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

            # Extract metrics using regex
            extracted_metrics = {"Category": plot_titles[base_name]}  # Use mapped name
            for key, pattern in metrics_patterns.items():
                match = re.search(pattern, content)
                extracted_metrics[key] = float(match.group(1)) if match else None
            
            # Append to data list
            data.append(extracted_metrics)

# Convert data into a Pandas DataFrame
df = pd.DataFrame(data)

# Save to Excel
output_file = os.path.join(directory, "aggregated_metrics_new.xlsx")
df.to_excel(output_file, index=False)

print(f"Aggregated metrics report saved as: {output_file}")
