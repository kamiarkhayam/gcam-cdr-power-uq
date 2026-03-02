import os
import glob
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import RESULTS_DIR

# Input/output: read filtered workbooks from results/, write combined workbook there
input_dir = RESULTS_DIR
output_dir = RESULTS_DIR

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Pattern to match files
pattern = os.path.join(input_dir, '*_0_filtered.xlsx')

# List of matching files
file_list = glob.glob(pattern)

# Path for combined output
output_file = os.path.join(output_dir, 'outputs_processed_filtered.xlsx')

# Create a writer object
with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    for file_path in file_list:
        # Extract sheet name: part before '_0_filtered.xlsx'
        base_name = os.path.basename(file_path)
        sheet_name = base_name.replace('_0_filtered.xlsx', '')
        
        # Read the first (and only) sheet
        df = pd.read_excel(file_path)
        
        # Write to the combined Excel under this sheet name
        df.to_excel(writer, sheet_name=sheet_name[:31], index=False)  # Sheet names max length is 31 chars

print(f"Combined Excel file saved to: {output_file}")
