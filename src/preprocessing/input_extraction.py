"""
Input Extraction Script
=======================

Extracts GCAM input parameters from Monte Carlo simulation text files.

⚠️ CRITICAL REQUIREMENT:
All Monte Carlo input .txt files MUST be placed in: gcamreader/tests/data/

This is a structural limitation of the gcamreader package which uses pkg_resources
to locate files. The package cannot read files from other directories.

Required files in gcamreader/tests/data/:
- biomass_inputs_0.txt
- rockweathering_inputs_0.txt
- land_carbon_inputs_0.txt
- co2_storage_inputs_0.txt
- dac_ssp1_input1s_0.txt
- And other input parameter files
- See DATA_REQUIREMENTS.md for complete list

Output:
- Saves extracted inputs as inputs.xlsx and inputs_processed.xlsx in results/
"""

import os
import pandas as pd
import ast
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import GCAMREADER_TESTS_DATA, RESULTS_DIR

# Define the main directory containing the txt files
# IMPORTANT: Monte Carlo output .txt files must be placed in gcamreader/tests/data/
# This is a requirement of the gcamreader package structure
main_dir = GCAMREADER_TESTS_DATA
print(f"Reading Monte Carlo inputs from: {main_dir}")
print("Ensure all .txt files are in gcamreader/tests/data/ directory!")

# Define the results directory where the Excel files will be saved
results_dir = RESULTS_DIR

# Ensure the results directory exists; if not, create it
os.makedirs(results_dir, exist_ok=True)

# List of file names to exclude
file_names_to_exclude = [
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
    'slow_pyrolysis_biochars_0.txt',
    'log_file_worker_0.txt'
]
# Define special files and their processing rules
special_files = {
    'net_zero_trend_inputs_0.txt': 'string',           # Each line is a string
    'rockweathering_inputs_0.txt': 'indices_0_1'     # Take values at index 0 and 1
}

# Initialize a dictionary to hold data from each file
data_dict = {}

# Iterate over all files in the main directory
for file in os.listdir(main_dir):
    # Process only .txt files
    if file.endswith('.txt'):
        # Skip the files that are in the exclusion list
        if file not in file_names_to_exclude:
            file_path = os.path.join(main_dir, file)
            try:
                with open(file_path, 'r') as f:
                    lines = f.readlines()

                # Check if the file is a special file
                if file in special_files:
                    processing_type = special_files[file]
                    if processing_type == 'string':
                        # Each line is a string; store as-is
                        column_name = os.path.splitext(file)[0]
                        data_dict[column_name] = [line.strip() for line in lines if line.strip()]
                    
                    elif processing_type == 'last_value':
                        # Each line is a list; extract the last value
                        column_name = os.path.splitext(file)[0]
                        extracted_values = []
                        for line in lines:
                            line = line.strip()
                            if line:
                                try:
                                    # Safely evaluate the list
                                    list_values = ast.literal_eval(line)
                                    if isinstance(list_values, list) and len(list_values) > 0:
                                        last_val = list_values[-1]
                                        extracted_values.append(last_val)
                                    else:
                                        extracted_values.append(None)
                                except (ValueError, SyntaxError):
                                    extracted_values.append(None)
                        data_dict[column_name] = extracted_values

                    elif processing_type == 'indices_0_1':
                        # Each line is a list; extract values at index 15 and 31
                        column_name_0 = os.path.splitext(file)[0] + '_0'
                        column_name_1 = os.path.splitext(file)[0] + '_1'
                        extracted_values_0 = []
                        extracted_values_1 = []
                        for line in lines:
                            line = line.strip()
                            if line:
                                try:
                                    list_values = ast.literal_eval(line)
                                    # Extract value at index 15
                                    if len(list_values) > 0:
                                        val_0 = list_values[0]
                                    else:
                                        val_0 = None
                                    # Extract value at index 31
                                    if len(list_values) > 1:
                                        val_1 = list_values[1]
                                    else:
                                        val_1 = None
                                except (ValueError, SyntaxError):
                                    val_0 = None
                                    val_1 = None
                                extracted_values_0.append(val_0)
                                extracted_values_1.append(val_1)
                        data_dict[column_name_0] = extracted_values_0
                        data_dict[column_name_1] = extracted_values_1

                else:
                    # General case: assume each line contains a single numerical value
                    column_name = os.path.splitext(file)[0]
                    extracted_values = []
                    for line in lines:
                        line = line.strip()
                        if line:
                            try:
                                num = float(line)
                                extracted_values.append(num)
                            except ValueError:
                                extracted_values.append(None)  # or handle as needed
                    data_dict[column_name] = extracted_values

            except Exception as e:
                print(f"Error processing {file}: {e}")

# Check if any data was collected
if not data_dict:
    print("No data files found after excluding specified files.")
else:
    # Create a DataFrame from the dictionary
    df = pd.DataFrame(data_dict)

    # Define the output Excel path for the unprocessed data
    output_excel = os.path.join(results_dir, 'inputs.xlsx')

    try:
        # Save the DataFrame to Excel
        df.to_excel(output_excel, index=False)
        print(f"Excel file 'inputs.xlsx' has been successfully saved to {results_dir}")
    except Exception as e:
        print(f"Error saving Excel file: {e}")

    # -----------------------------------------------
    # Begin Post-Processing Steps
    # -----------------------------------------------

    # Load the unprocessed Excel file
    try:
        df_processed = pd.read_excel(output_excel)
        print("Loaded 'inputs.xlsx' for post-processing.")
    except Exception as e:
        print(f"Error loading 'inputs.xlsx': {e}")
        df_processed = None

    if df_processed is not None:
        # 1. Map specific columns with values [2025, 2030, 2035, 2040] to [1, 2, 3, 4]
        mapping_years = {2020: 0, 2025: 1, 2030: 2, 2035: 3, 2040: 4}
        columns_to_map = [
            'biofuel_CCS1_inputs_0',
            'biofuel_CCS2_inputs_0',
            'biomass_conv_inputs_0',
            'biomass_H2_CCS_inputs_0',
            'biomass_igcc_inputs_0',
            'cell_ethanol_CCS1_inputs_0',
            'cell_ethanol_CCS2_inputs_0',
            'dac_ssp1_input1s_0',
            'dac_ssp1_input2s_0',
            'en_transformation_biochar_USA_f3_inputs_0',
            'weathering_flatlow_inputs_0'
        ]

        for col in columns_to_map:
            if col in df_processed.columns:
                df_processed[col] = df_processed[col].map(mapping_years)
                print(f"Mapped values in column '{col}' to categorical integers.")
            else:
                print(f"Column '{col}' not found in the DataFrame.")

        # 2. Encode 'net_zero_trend_inputs_0' as categorical integers
        categorical_column = 'net_zero_trend_inputs_0'
        if categorical_column in df_processed.columns:
            # Convert to category and then to codes (starting from 1 for consistency)
            df_processed[categorical_column] = df_processed[categorical_column].astype('category')
            df_processed[categorical_column] = df_processed[categorical_column].cat.codes + 1
            print(f"Encoded categorical column '{categorical_column}' to integers.")
        else:
            print(f"Column '{categorical_column}' not found in the DataFrame.")

        # 3. Min-Max Scaling for specific columns
        scaling_columns = {
            'biomass_inputs_0': [61.1517, 81.615],
            'land_carbon_inputs_0': [0.8, 1.0],
            'rockweathering_inputs_0_0': [100.5777, 563.230],
            'rockweathering_inputs_0_1': [0.022, 25]
        }

        for col, (new_min, new_max) in scaling_columns.items():
            if col in df_processed.columns:               

                # Apply Min-Max Scaling to the specified range
                df_processed[col] = df_processed[col].apply(
                    lambda x: (x - new_min) / (new_max - new_min) if pd.notnull(x) else x
                )
                print(f"Scaled column '{col}' to range [{new_min}, {new_max}].")
            else:
                print(f"Column '{col}' not found in the DataFrame.")

        # Define the output Excel path for the processed data
        output_processed_excel = os.path.join(results_dir, 'inputs_processed.xlsx')

        try:
            # Save the processed DataFrame to Excel
            df_processed.to_excel(output_processed_excel, index=False)
            print(f"Excel file 'inputs_processed.xlsx' has been successfully saved to {results_dir}")
        except Exception as e:
            print(f"Error saving processed Excel file: {e}")
