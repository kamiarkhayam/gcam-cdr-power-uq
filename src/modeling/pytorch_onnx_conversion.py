import os
import torch
import torch.onnx
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import RESULTS_DIR, MODELS_DIR, INPUTS_PROCESSED_FILTERED

# ------------------------------
# Configuration Parameters
# ------------------------------

# Define the main directory containing the processed inputs and output files
results_dir = RESULTS_DIR

# Define the path to the processed inputs Excel file
inputs_processed_path = INPUTS_PROCESSED_FILTERED

# Define the path to the models directory
models_dir = MODELS_DIR

# Define the list of output Excel file names (for context; not directly used in this script)
output_file_names = [
    'biomass_base_IGCC_CCSs_0_filtered_filtered.xlsx',
    'biomass_int_IGCC_CCSs_0_filtered.xlsx',
    'biomass_base_conv_CCSs_0_filtered.xlsx',
    'biomass_int_conv_CCSs_0_filtered.xlsx',
    'hightemp_dac_NGs_0_filtered.xlsx',
    'hightemp_dac_elecs_0_filtered.xlsx',
    'lowtemp_DAC_heatpumps_0_filtered.xlsx',
    'rock_weatherings_0_filtered.xlsx',
    'biomass_H_CCSs_0_filtered.xlsx',
    'FT_biofuels_CCS_level1s_0_filtered.xlsx',
    'FT_biofuels_CCS_level2s_0_filtered.xlsx',
    'cellulosic_ethanol_CCS_level1s_0_filtered.xlsx',
    'cellulosic_ethanol_CCS_level2s_0_filtered.xlsx',
    'direct_ocean_captures_0_filtered.xlsx', 
    'slow_pyrolysis_biochars_0_filtered.xlsx'
]

# Define the list of categorical columns to encode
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
    'net_zero_trend_inputs_0'
]

# Define random seed for reproducibility (optional)
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ------------------------------
# Define the Neural Network Model
# ------------------------------

class NeuralNet(torch.nn.Module):
    def __init__(self, embedding_info, numerical_input_dim, output_dim):
        super(NeuralNet, self).__init__()
        self.embeddings = torch.nn.ModuleList()
        for num_categories in embedding_info.values():
            embedding_dim = min(10, (num_categories + 1) // 2)  # Reduced embedding dimensions
            self.embeddings.append(torch.nn.Embedding(num_categories, embedding_dim))

        # Calculate total embedding dimensions
        total_embedding_dim = sum([emb.embedding_dim for emb in self.embeddings])

        # Simplified network architecture
        self.fc1 = torch.nn.Linear(total_embedding_dim + numerical_input_dim, 128)  # Reduced neurons
        self.relu1 = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(128, 64)  # Reduced neurons
        self.relu2 = torch.nn.ReLU()
        self.fc3 = torch.nn.Linear(64, output_dim)  # Direct output layer

    def forward(self, x_cat, x_num):
        embeddings = []
        for i, emb in enumerate(self.embeddings):
            embeddings.append(emb(x_cat[:, i]))
        x = torch.cat(embeddings, dim=1)
        x = torch.cat([x, x_num], dim=1)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

    def forward_for_onnx(self, x_cat, x_num):
        return self.forward(x_cat, x_num)

# ------------------------------
# Step 1: Load and Preprocess Inputs
# ------------------------------

def load_embedding_info(inputs_path, categorical_cols):
    """
    Loads the processed inputs and determines the number of unique categories for each categorical column.

    Parameters:
    - inputs_path: Path to the inputs_processed_filtered.xlsx file.
    - categorical_cols: List of categorical column names.

    Returns:
    - embedding_info: Dictionary with categorical column names as keys and number of unique categories as values.
    - numerical_columns: List of numerical column names.
    """
    print("Loading and preprocessing input data...")
    try:
        # Load the processed inputs
        df_inputs = pd.read_excel(inputs_path)
        print(f"Loaded inputs from '{inputs_path}'.")
    except Exception as e:
        print(f"Error loading '{inputs_path}': {e}")
        exit(1)

    # Identify categorical columns and determine the number of unique categories
    embedding_info = {}
    for col in categorical_cols:
        if col in df_inputs.columns:
            num_categories = df_inputs[col].nunique()
            embedding_info[col] = num_categories
            print(f"Column '{col}' has {num_categories} unique categories.")
        else:
            print(f"Warning: Categorical column '{col}' not found in the DataFrame.")
            # Optionally, handle missing categorical columns here
            embedding_info[col] = 1  # Assigning 1 category as a fallback

    # Identify numerical columns (all columns except categorical)
    numerical_columns = [col for col in df_inputs.columns if col not in categorical_cols]
    numerical_input_dim = len(numerical_columns)
    print(f"Numerical columns ({numerical_input_dim}): {numerical_columns}")

    return embedding_info, numerical_columns

# ------------------------------
# Step 2: Export Model to ONNX
# ------------------------------

def export_model_to_onnx(model, onnx_path, embedding_info, numerical_input_dim, output_dim):
    """
    Exports a PyTorch model to ONNX format.

    Parameters:
    - model: The PyTorch model to export.
    - onnx_path: Path where the .onnx file will be saved.
    - embedding_info: Dictionary containing the number of categories for each categorical feature.
    - numerical_input_dim: Number of numerical features.
    - output_dim: Number of output neurons.
    """
    try:
        # Set the model to evaluation mode
        model.eval()

        # Create dummy inputs based on embedding_info and numerical_input_dim
        batch_size = 1  # Adjust if needed

        # Generate dummy categorical data
        dummy_x_cat = []
        for col in categorical_columns:
            num_categories = embedding_info[col]
            if num_categories <= 0:
                raise ValueError(f"Column '{col}' has non-positive number of categories.")
            # Generate random integers within the range [0, num_categories - 1]
            dummy_val = np.random.randint(0, num_categories, size=(batch_size,))
            dummy_x_cat.append(torch.tensor(dummy_val, dtype=torch.long))
        # Stack categorical inputs into a single tensor
        dummy_x_cat = torch.stack(dummy_x_cat, dim=1)  # Shape: (batch_size, num_categorical_features)

        # Generate dummy numerical data
        dummy_x_num = torch.randn(batch_size, numerical_input_dim, dtype=torch.float)

        # Export the model
        torch.onnx.export(
            model,
            (dummy_x_cat, dummy_x_num),
            onnx_path,
            export_params=True,
            opset_version=11,  # Ensure compatibility with MATLAB's ONNX importer
            do_constant_folding=True,
            input_names=['x_cat', 'x_num'],
            output_names=['output'],
            dynamic_axes={
                'x_cat': {0: 'batch_size'},
                'x_num': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        print(f"Successfully exported model to '{onnx_path}'.")
    except Exception as e:
        print(f"Failed to export model to '{onnx_path}': {e}")

# ------------------------------
# Step 3: Main Execution
# ------------------------------

def main():
    # Check if models directory exists
    if not os.path.isdir(models_dir):
        print(f"Models directory '{models_dir}' does not exist.")
        exit(1)

    # Load embedding_info and numerical_columns
    embedding_info, numerical_columns = load_embedding_info(inputs_processed_path, categorical_columns)
    numerical_input_dim = len(numerical_columns)

    # Determine output_dim based on your models
    # Assuming all models have the same output_dim (e.g., 7)
    # Adjust this if different output dimensions are used
    output_dim = 7

    # List all .pth files in the models directory ending with 'filtered_final.pth'
    pth_files = [f for f in os.listdir(models_dir) if f.endswith('filtered_final.pth')]
    if not pth_files:
        print(f"No '.pth' files ending with 'filtered_final.pth' found in '{models_dir}'.")
        exit(1)

    print(f"Found {len(pth_files)} '.pth' files ending with 'filtered_final.pth' in '{models_dir}'.")

    # Iterate through each .pth file and export to ONNX
    for pth_file in pth_files:
        pth_path = os.path.join(models_dir, pth_file)

        # Determine corresponding ONNX filename
        onnx_filename = os.path.splitext(pth_file)[0] + '.onnx'
        onnx_path = os.path.join(models_dir, onnx_filename)

        print(f"\nProcessing '{pth_file}'...")

        # Initialize the model
        model = NeuralNet(embedding_info, numerical_input_dim, output_dim)

        # Load the model state_dict
        try:
            model.load_state_dict(torch.load(pth_path, map_location=torch.device('cpu')))
            print(f"Loaded model weights from '{pth_path}'.")
        except Exception as e:
            print(f"Error loading '{pth_path}': {e}. Skipping.")
            continue

        # Export the model to ONNX
        export_model_to_onnx(model, onnx_path, embedding_info, numerical_input_dim, output_dim)

    print("\nAll 'filtered_final.pth' models have been processed and exported to ONNX format.")

if __name__ == "__main__":
    main()
