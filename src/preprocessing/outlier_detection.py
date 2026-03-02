import os
import numpy as np
import pandas as pd
import ast
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from scipy import stats
import torch
from torch import nn
import torch.optim as optim
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import PROJECT_ROOT, RESULTS_DIR, INPUTS_PROCESSED, INPUTS_PROCESSED_FILTERED

# ------------------------------
# Configuration Parameters
# ------------------------------

# Define the main directory containing the processed inputs and output files
base_directory = PROJECT_ROOT

# Define the path to the processed inputs Excel file
inputs_processed_path = INPUTS_PROCESSED

# Define the list of output Excel file names
output_file_names = [ 
    'biomass_base_IGCC_CCSs_0.xlsx',
    'biomass_int_IGCC_CCSs_0.xlsx',
    'biomass_base_conv_CCSs_0.xlsx',
    'biomass_int_conv_CCSs_0.xlsx',
    'hightemp_dac_NGs_0.xlsx',
    'hightemp_dac_elecs_0.xlsx',
    'lowtemp_DAC_heatpumps_0.xlsx',
    'rock_weatherings_0.xlsx',
    'biomass_H_CCSs_0.xlsx',
    'FT_biofuels_CCS_level1s_0.xlsx',
    'FT_biofuels_CCS_level2s_0.xlsx',
    'cellulosic_ethanol_CCS_level1s_0.xlsx',
    'cellulosic_ethanol_CCS_level2s_0.xlsx',
    'direct_ocean_captures_0.xlsx', 
    'direct_ocean_captures_colocated_0.xlsx',
    'slow_pyrolysis_biochars_0.xlsx',
    'gas_generations_0.xlsx',
    'biomass_generations_0.xlsx',
    'coal_generations_0.xlsx',
    'hydro_generations_0.xlsx',
    'nuclear_generations_0.xlsx',
    'refined_liquids_generations_0.xlsx',
    'rooftop_pv_generations_0.xlsx',
    'solar_generations_0.xlsx',
    'wind_generations_0.xlsx'
]

# Define the path to save the trained models
models_dir = os.path.join(base_directory, 'results', 'models')
os.makedirs(models_dir, exist_ok=True)

# Define the list of categorical columns to encode (from input_extraction)
categorical_columns = [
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
    'weathering_flatlow_inputs_0',
]

# Define random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ------------------------------
# Step 1: Output Extraction
# ------------------------------

print("Starting Output Extraction...")

# Define the file names (original .txt)
output_txt_files = [ 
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
    'direct_ocean_captures_colocated_0.txt',
    'slow_pyrolysis_biochars_0.txt',
    'gas_generations_0.txt',
    'biomass_generations_0.txt',
    'coal_generations_0.txt',
    'hydro_generations_0.txt',
    'nuclear_generations_0.txt',
    'refined_liquids_generations_0.txt',
    'rooftop_pv_generations_0.txt',
    'solar_generations_0.txt',
    'wind_generations_0.txt'
]

# Initialize a dictionary to store data frames for each file, removing the .txt extension from the key
data_frames = {os.path.splitext(name)[0]: pd.DataFrame() for name in output_txt_files}

# Iterate over each file name
for file_name in output_txt_files:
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
results_dir_output = os.path.join(base_directory, 'results')
if not os.path.exists(results_dir_output):
    os.makedirs(results_dir_output)

for key, df in data_frames.items():
    if not df.empty:
        # Rename columns to include the output file's base name as a prefix
        original_columns = df.columns.tolist()
        new_columns = [f"{key}_col{col}" for col in original_columns]  # Ensures unique names
        df.columns = new_columns
        
        excel_path = os.path.join(results_dir_output, f"{key}.xlsx")
        df.to_excel(excel_path, index=False, header=True)  # Header is True for clarity
        print(f"Data saved to {excel_path}")

print("Output Extraction Completed.\n")

# ------------------------------
# Step 2: Input Extraction
# ------------------------------

print("Starting Input Extraction...")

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
    'direct_ocean_captures_colocated_0.txt',
    'slow_pyrolysis_biochars_0.txt',
    'gas_generations_0.txt',
    'biomass_generations_0.txt',
    'coal_generations_0.txt',
    'hydro_generations_0.txt',
    'nuclear_generations_0.txt',
    'refined_liquids_generations_0.txt',
    'rooftop_pv_generations_0.txt',
    'solar_generations_0.txt',
    'wind_generations_0.txt',
    'log_file_worker_0.txt'
]

# Define special files and their processing rules
special_files = {
    'rockweathering_inputs_0.txt': 'indices_0_1'
}


# Initialize a dictionary to hold data from each file
data_dict = {}

# Iterate over all files in the main directory
for file in os.listdir(base_directory):
    # Process only .txt files
    if file.endswith('.txt'):
        # Skip the files that are in the exclusion list
        if file not in file_names_to_exclude:
            file_path = os.path.join(base_directory, file)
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
                        # Extract values at index 15 and 31 and name them *_15 and *_31
                        column_name_15 = os.path.splitext(file)[0] + '_15'
                        column_name_31 = os.path.splitext(file)[0] + '_31'
                        extracted_values_15 = []
                        extracted_values_31 = []
                        for line in lines:
                            line = line.strip()
                            if line:
                                try:
                                    list_values = ast.literal_eval(line)
                                    val_15 = list_values[15] if isinstance(list_values, list) and len(list_values) > 15 else None
                                    val_31 = list_values[31] if isinstance(list_values, list) and len(list_values) > 31 else None
                                except (ValueError, SyntaxError):
                                    val_15 = None
                                    val_31 = None
                                extracted_values_15.append(val_15)
                                extracted_values_31.append(val_31)
                        data_dict[column_name_15] = extracted_values_15
                        data_dict[column_name_31] = extracted_values_31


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
    df_inputs = pd.DataFrame(data_dict)

    # Define the output Excel path for the unprocessed data
    output_excel = os.path.join(results_dir_output, 'inputs.xlsx')

    try:
        # Save the DataFrame to Excel
        df_inputs.to_excel(output_excel, index=False)
        print(f"Excel file 'inputs.xlsx' has been successfully saved to {results_dir_output}")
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
        # 1. Map specific columns with values [2020, 2025, 2030, 2035, 2040] to [0, 1, 2, 3, 4]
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


        # 3. Min-Max Scaling for specific columns
        scaling_columns = {
            'biomass_inputs_0': [61.1517, 81.615],
            'land_carbon_inputs_0': [0.8, 1.0],
            'rockweathering_inputs_0_15': [100.5777, 563.230],
            'rockweathering_inputs_0_31': [0.022, 25],
            'net_zero_end_value_inputs_0': [0, 0.8]  # fill in actual range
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
        output_processed_excel = os.path.join(results_dir_output, 'inputs_processed.xlsx')

        try:
            # Save the processed DataFrame to Excel
            df_processed.to_excel(output_processed_excel, index=False)
            print(f"Excel file 'inputs_processed.xlsx' has been successfully saved to {results_dir_output}")
        except Exception as e:
            print(f"Error saving processed Excel file: {e}")

print("Input Extraction Completed.\n")

# ------------------------------
# Step 3: Outlier Detection and Removal (per-technology, 2050-only, no cap)
# ------------------------------

print("Starting Outlier Detection and Removal (per-tech 2050 percentiles, no cap)...")

P_LOW, P_HIGH = 0.01, 0.99  # 1st and 99th percentiles

# Load the processed inputs
try:
    df_inputs_processed = pd.read_excel(inputs_processed_path)
    print("Loaded 'inputs_processed.xlsx' for outlier detection.")
except Exception as e:
    print(f"Error loading 'inputs_processed.xlsx': {e}")
    df_inputs_processed = None

# Load each technology's (unfiltered) outputs
processed_output_dfs = {}
for output_excel in output_file_names:
    output_excel_path = os.path.join(results_dir_output, f"{os.path.splitext(output_excel)[0]}.xlsx")
    if os.path.exists(output_excel_path):
        try:
            df_output = pd.read_excel(output_excel_path, header=0)
            processed_output_dfs[output_excel] = df_output
            print(f"Loaded output data from '{output_excel_path}'.")
        except Exception as e:
            print(f"Error loading '{output_excel_path}': {e}")
    else:
        print(f"Output Excel file '{output_excel_path}' does not exist. Skipping.")

# Sanity: ensure we have data and a consistent length
if df_inputs_processed is None or not processed_output_dfs:
    print("Insufficient data for outlier detection. Please check inputs and outputs.")
else:
    # Assume all outputs share the same row order/length
    n_rows = None
    for df in processed_output_dfs.values():
        n_rows = len(df) if n_rows is None else n_rows
        if len(df) != n_rows:
            raise ValueError("Output files have different row counts; cannot align masks reliably.")

    # Global boolean mask of rows to drop (union across techs), initialized to False
    drop_mask = pd.Series(False, index=range(n_rows))

    print("\n[TECH 2050 OUTLIER CHECK]")
    for tech_name, df_out in processed_output_dfs.items():
        # Expect 6 columns (2025..2050). We’ll take the **last** column as 2050.
        if df_out.shape[1] < 1:
            print(f"  {tech_name}: no columns found, skipping.")
            continue
        if df_out.shape[1] not in (5, 6, 7):
            print(f"  {tech_name}: unexpected shape {df_out.shape}, taking last column as 2050 anyway.")

        col_2050 = df_out.iloc[:, -1]  # robust: last column = 2050
        # Compute percentiles on full (unfiltered) data
        p1 = col_2050.quantile(P_LOW)
        p99 = col_2050.quantile(P_HIGH)

        # Build mask of rows outside [p1, p99]; ignore NaNs
        tech_mask = col_2050.notna() & ((col_2050 < p1) | (col_2050 > p99))

        # Diagnostics per tech
        flagged = int(tech_mask.sum())
        min_v = float(col_2050.min(skipna=True)) if col_2050.notna().any() else float("nan")
        med_v = float(col_2050.median(skipna=True)) if col_2050.notna().any() else float("nan")
        max_v = float(col_2050.max(skipna=True)) if col_2050.notna().any() else float("nan")
        print(f"  {os.path.splitext(tech_name)[0]:35s} "
              f"p1={p1:.6g}  p99={p99:.6g}  flagged={flagged:4d}  "
              f"min/med/max={min_v:.6g}/{med_v:.6g}/{max_v:.6g}")

        # Union into global mask
        drop_mask |= tech_mask

    total_flagged = int(drop_mask.sum())
    print(f"\n[SUMMARY] total unique rows flagged across all technologies (2050): {total_flagged} / {n_rows}")

    # Remove all flagged rows (NO CAP)
    keep_mask = ~drop_mask

    # Filter inputs
    df_inputs_filtered = df_inputs_processed.loc[keep_mask].reset_index(drop=True)
    print(f"Filtered inputs: kept {df_inputs_filtered.shape[0]} rows (removed {total_flagged}).")
    filtered_inputs_path = INPUTS_PROCESSED_FILTERED
    df_inputs_filtered.to_excel(filtered_inputs_path, index=False)
    print(f"Saved filtered inputs → {filtered_inputs_path}")

    # Filter and save each output (write “…_filtered.xlsx”)
    for tech_name, df_out in processed_output_dfs.items():
        df_out_filt = df_out.loc[keep_mask].reset_index(drop=True)
        out_path = os.path.join(
            results_dir_output,
            f"{os.path.splitext(tech_name)[0]}_filtered.xlsx"
        )
        df_out_filt.to_excel(out_path, index=False)
        print(f"Saved filtered outputs for {tech_name} → {out_path}")

    # Save the removed rows for inspection
    outliers_path = os.path.join(results_dir_output, 'outliers_2050_union.xlsx')
    df_outliers_inputs = df_inputs_processed.loc[drop_mask].reset_index(drop=True)
    # concat all original outputs (unfiltered) for the removed rows
    df_outliers_outputs = pd.concat(processed_output_dfs.values(), axis=1).loc[drop_mask].reset_index(drop=True)
    pd.concat([df_outliers_inputs, df_outliers_outputs], axis=1).to_excel(outliers_path, index=False)
    print(f"Saved removed rows (inputs + all outputs) → {outliers_path}")

    print("\nOutlier Detection and Removal (per-tech 2050) Completed.\n")


# ------------------------------
# Step 4: Finalizing
# ------------------------------
print("All processes completed successfully.")

