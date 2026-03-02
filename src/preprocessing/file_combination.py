import os
import csv
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import RESULTS_DIR, PROJECT_ROOT

# Directories: MC run folders (e.g. MC_Results_net_zero_1) live under PROJECT_ROOT by default
base_dir = PROJECT_ROOT
output_dir = RESULTS_DIR
os.makedirs(output_dir, exist_ok=True)

# Adjusted folder list
folders = [f'MC_Results_net_zero_{i}' for i in range(1, 26) if i!=21]

# Identify the folder to exclude from line removal
excluded_folder = "MC_Results_net_zero555"

output_file_names = [ 
    'biomass_base_IGCC_CCSs_0.txt','biomass_int_IGCC_CCSs_0.txt',
    'biomass_base_conv_CCSs_0.txt','biomass_int_conv_CCSs_0.txt',
    'hightemp_dac_NGs_0.txt','hightemp_dac_elecs_0.txt',
    'lowtemp_DAC_heatpumps_0.txt','rock_weatherings_0.txt',
    'biomass_H_CCSs_0.txt','FT_biofuels_CCS_level1s_0.txt',
    'FT_biofuels_CCS_level2s_0.txt','cellulosic_ethanol_CCS_level1s_0.txt',
    'cellulosic_ethanol_CCS_level2s_0.txt','direct_ocean_captures_0.txt',
    'direct_ocean_captures_colocated_0.txt','slow_pyrolysis_biochars_0.txt',
    'gas_generations_0.txt','biomass_generations_0.txt',
    'coal_generations_0.txt','hydro_generations_0.txt',
    'nuclear_generations_0.txt','refined_liquids_generations_0.txt',
    'rooftop_pv_generations_0.txt','solar_generations_0.txt',
    'wind_generations_0.txt'
]

file_names_to_exclude = output_file_names + ['log_file_worker_0.txt']

# Get all unique file names from one folder
all_files = []
sample_folder = os.path.join(base_dir, folders[0])
for file_name in os.listdir(sample_folder):
    if file_name.endswith('.txt'):
        all_files.append(file_name)

# Count how many folders will have line removal applied
removable_folders = [folder for folder in folders if folder != excluded_folder]
num_removable_folders = len(removable_folders)

# --- NEW: open a CSV file to log counts ---
log_path = os.path.join(output_dir, "line_counts.csv")
with open(log_path, "w", newline="") as log_f:
    writer = csv.writer(log_f)
    writer.writerow(["Folder", "File", "Type", "LineCount"])  # header row

    # Process each folder and record line counts
    for folder in folders:
        folder_path = os.path.join(base_dir, folder)
        print(f"\nFolder: {folder}")
        for file_name in all_files:
            file_path = os.path.join(folder_path, file_name)
            if os.path.exists(file_path):
                with open(file_path, 'r') as f:
                    lines = [line.rstrip('\n') for line in f if line.strip() != '']
                num_lines = len(lines)

                if file_name in output_file_names:
                    file_type = "Output"
                    print(f"  Output file '{file_name}': {num_lines} lines")
                elif file_name not in file_names_to_exclude:
                    file_type = "Input"
                    print(f"  Input file '{file_name}': {num_lines} lines")
                else:
                    continue  # excluded
                # --- record in CSV ---
                writer.writerow([folder, file_name, file_type, num_lines])
            else:
                print(f"  File '{file_name}' not found in {folder}")
                writer.writerow([folder, file_name, "Missing", 0])

print(f"\nLine counts saved to {log_path}")

# --- Rest of your combining code follows here (unchanged) ---
for file_name in all_files:
    if not file_name.endswith('.txt'):
        continue
    combined_lines = []
    for folder in folders:
        file_path = os.path.join(base_dir, folder, file_name)
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                lines = [line.rstrip('\n') for line in f if line.strip() != '']
                combined_lines.extend(lines)
        else:
            print(f"File {file_name} not found in {folder}")

    if file_name not in file_names_to_exclude:
        total_lines_to_remove = num_removable_folders
        total_lines_to_keep = len(combined_lines) - total_lines_to_remove
        combined_lines = combined_lines[:total_lines_to_keep]

    output_file_path = os.path.join(output_dir, file_name)
    with open(output_file_path, 'w') as out_f:
        out_f.write('\n'.join(combined_lines))

print("\nFile merging complete.")
