import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
import torch
from torch import nn
import torch.optim as optim
import pickle
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import RESULTS_DIR, MODELS_DIR, SCALERS_DIR, INPUTS_PROCESSED_FILTERED, ALL_TECHNOLOGIES

# ------------------------------
# Configuration Parameters
# ------------------------------
USE_N_ROWS = None  # Set to None to use all data, or specify number for testing

# Define the main directory containing the processed inputs and output files
results_dir = RESULTS_DIR

# Define the path to the processed inputs Excel file
inputs_processed_path = INPUTS_PROCESSED_FILTERED

# Define the list of output Excel file names
#output_file_names = ['cellulosic_ethanol_CCS_level1s_0_filtered.xlsx']
# Uncomment below to include all output files
output_file_names = [ 
    'biomass_base_IGCC_CCSs_0_filtered.xlsx',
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
    'direct_ocean_captures_colocated_0_filtered.xlsx',
    'slow_pyrolysis_biochars_0_filtered.xlsx',
    'gas_generations_0_filtered.xlsx',
    'biomass_generations_0_filtered.xlsx',
    'coal_generations_0_filtered.xlsx',
    'hydro_generations_0_filtered.xlsx',
    'nuclear_generations_0_filtered.xlsx',
    'refined_liquids_generations_0_filtered.xlsx',
    'rooftop_pv_generations_0_filtered.xlsx',
    'solar_generations_0_filtered.xlsx',
    'wind_generations_0_filtered.xlsx'
]

# Define the path to save the trained models
models_dir = MODELS_DIR
os.makedirs(models_dir, exist_ok=True)

# Define the path to save the scalers
scalers_dir = SCALERS_DIR
os.makedirs(scalers_dir, exist_ok=True)

# Define the scaling factor for target values to help model learn better
TARGET_SCALING_FACTOR = 100.0  # Multiply target values by 100 to make them larger

# Define the number of epochs for training
NUM_EPOCHS = 3000  # Increased from 500 to 1000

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
    'weathering_flatlow_inputs_0'
]


# Define the mapping between categorical inputs and outputs
mapping = {
    "biofuel_CCS1_inputs_0": [
        "FT_biofuels_CCS_level1s_0_filtered.xlsx"
    ],
    "biofuel_CCS2_inputs_0": [
        "FT_biofuels_CCS_level2s_0_filtered.xlsx"
    ],
    "cell_ethanol_CCS1_inputs_0": [
        "cellulosic_ethanol_CCS_level1s_0_filtered.xlsx"
    ],
    "cell_ethanol_CCS2_inputs_0": [
        "cellulosic_ethanol_CCS_level2s_0_filtered.xlsx"
    ],
    "dac_ssp1_input1s_0": [
        "hightemp_dac_NGs_0_filtered.xlsx",
        "hightemp_dac_elecs_0_filtered.xlsx",
        "lowtemp_DAC_heatpumps_0_filtered.xlsx",
        "direct_ocean_captures_0_filtered.xlsx"
    ],
    "weathering_flatlow_inputs_0": [
        "rock_weatherings_0_filtered.xlsx"
    ],
    "en_transformation_biochar_USA_f3_inputs_0": [
        "slow_pyrolysis_biochars_0_filtered.xlsx"
    ],
    "biomass_H2_CCS_inputs_0": [
        "biomass_H_CCSs_0_filtered.xlsx"
    ],
    "biomass_igcc_inputs_0": [
        "biomass_base_IGCC_CCSs_0_filtered.xlsx",
        "biomass_int_IGCC_CCSs_0_filtered.xlsx"
    ],
    "biomass_conv_inputs_0": [
        "biomass_base_conv_CCSs_0_filtered.xlsx",
        "biomass_int_conv_CCSs_0_filtered.xlsx"
    ],
    "dac_ssp1_input2s_0": [
    "direct_ocean_captures_colocated_0_filtered.xlsx"
    ]
    
}

# Define random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ------------------------------
# Initialize Metrics Report
# ------------------------------

# Removed the initialization of metrics_report_path here
# Instead, we'll initialize it inside the loop for each output file

# ------------------------------
# Step 1: Load and Preprocess Inputs
# ------------------------------

print("Loading and preprocessing input data...")

try:
    # Load the processed inputs
    df_inputs = pd.read_excel(inputs_processed_path)
    if USE_N_ROWS is not None:
        df_inputs = df_inputs.iloc[:USE_N_ROWS].copy()
    print(f"Loaded inputs from '{inputs_processed_path}' (rows used = {len(df_inputs)}).")

except Exception as e:
    print(f"Error loading inputs_processed.xlsx: {e}")
    exit(1)

# Identify categorical and numerical columns
embedding_info = {}
for col in categorical_columns:
    if col in df_inputs.columns:
        num_categories = df_inputs[col].nunique()
        embedding_info[col] = num_categories
        print(f"Column '{col}' has {num_categories} unique categories.")
    else:
        print(f"Warning: Categorical column '{col}' not found in the DataFrame.")

# Identify numerical columns (all columns except categorical)
numerical_columns = [col for col in df_inputs.columns if col not in categorical_columns]
print(f"Numerical columns: {numerical_columns}")

# Scale numerical features using Min-Max scaling, but keep net_zero_end_value_inputs_0 as pass-through (already 0–1)
PASS_THROUGH_NUMS = ['net_zero_end_value_inputs_0']
scaler_cols = [c for c in numerical_columns if c not in PASS_THROUGH_NUMS]

scaler = MinMaxScaler()
df_inputs[scaler_cols] = scaler.fit_transform(df_inputs[scaler_cols])

# Optional sanity check (won't raise unless something is off)
if 'net_zero_end_value_inputs_0' in df_inputs.columns:
    nz = df_inputs['net_zero_end_value_inputs_0']
    assert nz.min() >= 0 - 1e-6 and nz.max() <= 1 + 1e-6, "net_zero_end_value_inputs_0 escaped [0,1]!"

print(f"Applied Min-Max scaling to numerical features (excluding {PASS_THROUGH_NUMS}).")


# Save the input scaler for later use
input_scaler_path = os.path.join(scalers_dir, 'input_scaler.pkl')
with open(input_scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"Saved input scaler to {input_scaler_path}")

feature_meta = {
    "categorical_columns": categorical_columns,
    "numerical_columns": numerical_columns,
    "pass_through_numericals": PASS_THROUGH_NUMS,
    "scaler_columns": scaler_cols,          # <— add this
}

meta_path = os.path.join(scalers_dir, 'input_feature_metadata.pkl')
with open(meta_path, 'wb') as f:
    pickle.dump(feature_meta, f)
print(f"Saved input feature metadata to {meta_path}")


# Prepare input features
categorical_data = {}
for col in categorical_columns:
    if col in df_inputs.columns:
        categorical_data[col] = df_inputs[col].values.astype(int)
    else:
        categorical_data[col] = np.zeros(len(df_inputs))  # If missing, fill with zeros

numerical_data = df_inputs[numerical_columns].values.astype(float)
print(f"Shape of numerical data: {numerical_data.shape}")  # Expecting (num_samples, num_numerical_features)
print(f"First row of numerical data (sample): {numerical_data[0]}")  # Checking the new column values


# Convert categorical_data dict to a DataFrame
df_categorical = pd.DataFrame(categorical_data)
print(f"Categorical data shape: {df_categorical.shape}")  # Should be (num_samples, num_categorical_features)

# Convert DataFrame to NumPy array
X_cat = df_categorical.values  # Shape: (num_samples, num_categorical_features)

# Adjust categorical data to be 0-based if it's not already
for i, col in enumerate(categorical_columns):
    unique_vals = np.unique(X_cat[:, i])
    if unique_vals.min() != 0:
        X_cat[:, i] = X_cat[:, i] - unique_vals.min()
        print(f"{col}: adjusted to 0-based indexing.")
    else:
        print(f"{col}: already 0-based.")

# Verify the adjustment
for i, col in enumerate(categorical_columns):
    unique_vals = np.unique(X_cat[:, i])
    print(f"{col}: unique values after adjustment: {unique_vals}")

# Combine numerical and categorical data
X = np.concatenate([X_cat, numerical_data], axis=1)
print(f"Combined data shape: {X.shape}")  # (num_samples, num_categorical_features + num_numerical_features)

# ------------------------------
# Step 2: Define the Neural Network Model
# ------------------------------

class NeuralNet(nn.Module):
    def __init__(self, embedding_info, numerical_input_dim, output_dim):
        super(NeuralNet, self).__init__()
        self.embeddings = nn.ModuleList()
        for num_categories in embedding_info.values():
            embedding_dim = min(10, (num_categories + 1) // 2)  # Reduced embedding dimensions
            self.embeddings.append(nn.Embedding(num_categories, embedding_dim))

        # Calculate total embedding dimensions
        total_embedding_dim = sum([emb.embedding_dim for emb in self.embeddings])

        # Simplified network architecture
        self.fc1 = nn.Linear(total_embedding_dim + numerical_input_dim, 256)  # Reduced neurons
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 256)  # Reduced neurons
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(256, 128)  # Reduced neurons
        self.relu3 = nn.ReLU()
        self.fc4 = nn.Linear(128, output_dim)  # Direct output layer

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
        x = self.relu3(x)
        x = self.fc4(x)
        return x

# ------------------------------
# Step 3: Iterate Over Output Files and Train Models with K-Fold Cross-Validation
# ------------------------------

print("Starting to train models for each output file with K-Fold Cross-Validation...")

# Define the number of folds
n_splits = 5
kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

for output_file in output_file_names:
    output_path = os.path.join(results_dir, output_file)

    # Check if the output file exists
    if not os.path.isfile(output_path):
        print(f"\nOutput file '{output_file}' not found in '{results_dir}'. Skipping.")
        continue

    print(f"\nProcessing output file: '{output_file}'")

    try:
        df_output = pd.read_excel(output_path)
        df_output.columns = ['year_2020', 'year_2025', 'year_2030', 'year_2035', 'year_2040', 'year_2045', 'year_2050']
        if USE_N_ROWS is not None:
            df_output = df_output.iloc[:USE_N_ROWS].copy()
        df_output = df_output.drop(columns=['year_2020'])

        print(f"Loaded output data from '{output_file}' with assigned column names and dropped first column.")
        
        # Apply Min-Max scaling to output data
        output_scaler = MinMaxScaler()
        df_output_scaled = pd.DataFrame(output_scaler.fit_transform(df_output), columns=df_output.columns)
        print("Applied Min-Max scaling to output data. All output values are now between 0 and 1.")
        
        # Apply scaling factor to make target values larger for training only
        df_output_scaled_for_training = df_output_scaled * TARGET_SCALING_FACTOR
        print(f"Multiplied target values by {TARGET_SCALING_FACTOR} for training to help model learn better.")
        
        # Save the output scaler for later use
        output_scaler_path = os.path.join(scalers_dir, f'output_scaler_{os.path.splitext(output_file)[0]}.pkl')
        with open(output_scaler_path, 'wb') as f:
            pickle.dump(output_scaler, f)
        print(f"Saved output scaler to {output_scaler_path}")
        
    except Exception as e:
        print(f"Error loading '{output_file}': {e}. Skipping.")
        continue

    # Verify that the number of rows matches the inputs
    if df_output_scaled.shape[0] != df_inputs.shape[0]:
        print(f"Row mismatch: Inputs have {df_inputs.shape[0]} rows, but '{output_file}' has {df_output_scaled.shape[0]} rows. Skipping.")
        continue

    # Define target variables (all 6 columns after dropping year_2020)
    # Use the scaled version for training
    y = df_output_scaled_for_training.values.astype(float)  # Shape: (num_samples, 6)
    
    # Keep the unscaled version for comparison during validation
    y_unscaled = df_output_scaled.values.astype(float)  # Shape: (num_samples, 6)

    # Initialize metrics storage
    mse_list = []
    mae_list = []
    nrmse_list = []
    r2_list = []  # Add list to store R2 scores
    r2_per_column_list = []  # Add list to store R2 scores per column

    # ------------------------------
    # Initialize Metrics Report for Current Output File
    # ------------------------------
    
    # Define the metrics_report_path to include the model name
    model_base_name = os.path.splitext(output_file)[0]
    metrics_report_path = os.path.join(models_dir, f'metrics_report_{model_base_name}.txt')
    
    # Initialize the metrics report file for the current model
    with open(metrics_report_path, 'w') as f:
        f.write("=== Metrics Report ===\n\n")

    # Initialize K-Fold
    fold = 1
    for train_index, test_index in kf.split(X):
        print(f"\n--- Fold {fold}/{n_splits} ---")

        # Split data
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        # Convert data to tensors
        X_cat_train = torch.tensor(X_train[:, :len(categorical_columns)], dtype=torch.long)
        X_num_train = torch.tensor(X_train[:, len(categorical_columns):], dtype=torch.float)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float)

        X_cat_test = torch.tensor(X_test[:, :len(categorical_columns)], dtype=torch.long)
        X_num_test = torch.tensor(X_test[:, len(categorical_columns):], dtype=torch.float)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float)

        # ------------------------------
        # Step 4: Initialize the Model
        # ------------------------------

        numerical_input_dim = X_num_train.shape[1]
        output_dim = y_train.shape[1]  # Now this will be 6 instead of 7

        model = NeuralNet(embedding_info, numerical_input_dim, output_dim)
        print("Defined simplified Neural Network architecture.")

        # ------------------------------
        # Step 5: Define Loss Function and Optimizer
        # ------------------------------

        criterion = nn.MSELoss()
        mae_criterion = nn.L1Loss()
        optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)  # Added weight decay for regularization

        # ------------------------------
        # Step 6: Training Loop (Full-Batch Gradient Descent)
        # ------------------------------

        num_epochs = NUM_EPOCHS
        patience = 100  # For early stopping
        best_loss = np.inf
        patience_counter = 0

        print("Starting training...")

        for epoch in range(num_epochs):
            model.train()
            # Forward pass
            outputs = model(X_cat_train, X_num_train)
            loss = criterion(outputs, y_train_tensor)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Validation loss
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_cat_test, X_num_test)
                val_loss = criterion(val_outputs, y_test_tensor)
                val_mae = mae_criterion(val_outputs, y_test_tensor)

            #print(f"Epoch [{epoch+1}/{num_epochs}], Training Loss: {loss.item():.6f}, Validation Loss: {val_loss.item():.6f}, Validation MAE: {val_mae.item():.6f}")

            # Early Stopping
            if val_loss.item() < best_loss:
                best_loss = val_loss.item()
                patience_counter = 0
                # Save the best model weights for this fold
                best_model_state = model.state_dict()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping triggered.")
                    break

        # Load the best model weights
        model.load_state_dict(best_model_state)
        print(f"Best Validation Loss for Fold {fold}: {best_loss:.6f}")

        # ------------------------------
        # Step 7: Evaluate the Model
        # ------------------------------
        model.eval()
        with torch.no_grad():
            # Get raw model outputs
            test_outputs = model(X_cat_test, X_num_test)
            
            # Apply the rule based on categorical input values
            test_outputs_np = test_outputs.cpu().numpy()
            for i, sample_idx in enumerate(test_index):
                sample = X_cat[sample_idx]
                for cat_idx, cat_col in enumerate(categorical_columns):
                    if cat_col in mapping:
                        cat_value = sample[cat_idx] + 1  # Convert back to 1-based indexing
                        
                        # Check if the current output file is in the mapping for this categorical input
                        if any(output_file.lower() == mapped_file.lower() for mapped_file in mapping.get(cat_col, [])):
                            # Apply the rule based on categorical value
                            if cat_value == 1:
                                test_outputs_np[i, 0] = 0  # Set year_2025 to 0
                            elif cat_value == 2:
                                test_outputs_np[i, 0:2] = 0  # Set year_2025, year_2030 to 0
                            elif cat_value == 3:
                                test_outputs_np[i, 0:3] = 0  # Set year_2025, year_2030, year_2035 to 0
                            elif cat_value == 4:
                                test_outputs_np[i, 0:4] = 0  # Set year_2025, year_2030, year_2035, year_2040 to 0
            
            # Ensure all predictions are non-negative (clip any negative values to zero)
            test_outputs_np = np.maximum(test_outputs_np, 0)
            
            # Divide by scaling factor to make predictions comparable with unscaled targets
            test_outputs_np_unscaled = test_outputs_np / TARGET_SCALING_FACTOR
            
            # For loss calculation, we need to compare with the scaled targets
            test_outputs = torch.tensor(test_outputs_np, dtype=torch.float)
            test_mse = criterion(test_outputs, y_test_tensor).item()
            test_mae = mae_criterion(test_outputs, y_test_tensor).item()
            test_nrmse = np.sqrt(test_mse) / (np.mean(np.abs(y_test)) + 1e-8)
            
            # For comparison with previous results, get the unscaled test targets
            y_test_unscaled = torch.tensor(y_unscaled[test_index], dtype=torch.float)
            test_outputs_unscaled = torch.tensor(test_outputs_np_unscaled, dtype=torch.float)
            test_mse_unscaled = criterion(test_outputs_unscaled, y_test_unscaled).item()
            test_mae_unscaled = mae_criterion(test_outputs_unscaled, y_test_unscaled).item()
            test_nrmse_unscaled = np.sqrt(test_mse_unscaled) / (np.mean(np.abs(y_unscaled[test_index])) + 1e-8)
            
            # Calculate R2 score for unscaled values
            r2_unscaled = r2_score(y_test_unscaled.cpu().numpy(), test_outputs_unscaled.cpu().numpy())
            
            # Calculate R2 score for each output column separately
            r2_per_column_unscaled = []
            for col in range(y_test_unscaled.shape[1]):
                r2_col = r2_score(y_test_unscaled.cpu().numpy()[:, col], test_outputs_unscaled.cpu().numpy()[:, col])
                r2_per_column_unscaled.append(r2_col)
    
        print(f"Fold {fold} - Test Loss (MSE): {test_mse:.6f}, Test Loss (MAE): {test_mae:.6f}, Test NRMSE: {test_nrmse:.6f}")
        print(f"Fold {fold} - Unscaled Test Loss (MSE): {test_mse_unscaled:.6f}, Unscaled Test Loss (MAE): {test_mae_unscaled:.6f}, Unscaled Test NRMSE: {test_nrmse_unscaled:.6f}")
        print(f"Fold {fold} - Unscaled R2 Score: {r2_unscaled:.6f}")
        print(f"Fold {fold} - Unscaled R2 Score per column: {r2_per_column_unscaled}")
        
        # Insert sample actual vs. predicted values for the first fold
        if fold == 1:
            actual_vals = y_test_tensor.cpu().numpy()
            predicted_vals = test_outputs_np
            
            # Get unscaled values for comparison
            actual_vals_unscaled = y_test_unscaled.cpu().numpy()
            predicted_vals_unscaled = test_outputs_np_unscaled
            
            # Inverse transform to original scale
            actual_vals_original = output_scaler.inverse_transform(actual_vals_unscaled)
            predicted_vals_original = output_scaler.inverse_transform(predicted_vals_unscaled)
            
            print("Sample Actual vs Predicted values (Fold 1) - in original scale:")
            for i in range(min(5, len(actual_vals))):
                print(f"  Actual: {actual_vals_original[i]}, Predicted: {predicted_vals_original[i]}")
            
            print("Sample Actual vs Predicted values (Fold 1) - in normalized scale (0-1):")
            for i in range(min(5, len(actual_vals))):
                print(f"  Actual: {actual_vals_unscaled[i]}, Predicted: {predicted_vals_unscaled[i]}")
            
            print(f"Sample Actual vs Predicted values (Fold 1) - with scaling factor ({TARGET_SCALING_FACTOR}):")
            for i in range(min(5, len(actual_vals))):
                print(f"  Actual: {actual_vals[i]}, Predicted: {predicted_vals[i]}")
        
        # Store metrics
        mse_list.append(test_mse)
        mae_list.append(test_mae)
        nrmse_list.append(test_nrmse)
        r2_list.append(r2_unscaled)
        r2_per_column_list.append(r2_per_column_unscaled)
    
        # Save the model for this fold
        model_filename = os.path.splitext(output_file)[0] + f'_fold{fold}.pth'
        model_path = os.path.join(models_dir, model_filename)
        try:
            torch.save(model.state_dict(), model_path)
            print(f"Saved trained model for Fold {fold} to '{model_path}'.")
        except Exception as e:
            print(f"Error saving model '{model_filename}': {e}.")

        fold += 1

    # ------------------------------
    # Step 8: Aggregate and Report Metrics
    # ------------------------------

    mse_mean = np.mean(mse_list)
    mse_std = np.std(mse_list)
    mae_mean = np.mean(mae_list)
    mae_std = np.std(mae_list)
    nrmse_mean = np.mean(nrmse_list)
    nrmse_std = np.std(nrmse_list)  
    r2_mean = np.mean(r2_list)
    r2_std = np.std(r2_list)
    
    # Calculate mean and std for R2 per column
    r2_per_column_mean = np.mean(r2_per_column_list, axis=0)
    r2_per_column_std = np.std(r2_per_column_list, axis=0)

    print(f"\n--- Cross-Validation Results for '{output_file}' ---")
    print(f"MSE: Mean = {mse_mean:.6f}, Std = {mse_std:.6f}")
    print(f"MAE: Mean = {mae_mean:.6f}, Std = {mae_std:.6f}")
    print(f"NRMSE: Mean = {nrmse_mean:.6f}, Std = {nrmse_std:.6f}")
    print(f"R2: Mean = {r2_mean:.6f}, Std = {r2_std:.6f}")
    print(f"R2 per column: Mean = {r2_per_column_mean}, Std = {r2_per_column_std}")

    # Append metrics to the report file
    with open(metrics_report_path, 'a') as f:
        f.write(f"=== Output File: {output_file} ===\n")
        f.write(f"K-Fold Cross-Validation (K={n_splits}) Metrics:\n")
        f.write(f"MSE: Mean = {mse_mean:.6f}, Std = {mse_std:.6f}\n")
        f.write(f"MAE: Mean = {mae_mean:.6f}, Std = {mae_std:.6f}\n")
        f.write(f"NRMSE: Mean = {nrmse_mean:.6f}, Std = {nrmse_std:.6f}\n")
        f.write(f"R2: Mean = {r2_mean:.6f}, Std = {r2_std:.6f}\n")
        f.write(f"R2 per column: Mean = {r2_per_column_mean}, Std = {r2_per_column_std}\n\n")

    print(f"\nCompleted processing for '{output_file}'.\n")

    # ------------------------------
    # Step 9: Train Final Model on Entire Dataset
    # ------------------------------

    print(f"--- Training Final Model for '{output_file}' on Entire Dataset ---")

    try:
        # Load the output data again
        df_output = pd.read_excel(output_path)
        df_output.columns = ['year_2020', 'year_2025', 'year_2030', 'year_2035', 'year_2040', 'year_2045', 'year_2050']
        if USE_N_ROWS is not None:
            df_output = df_output.iloc[:USE_N_ROWS].copy()
        df_output = df_output.drop(columns=['year_2020'])

        
        # Apply the same scaling as before using the saved scaler
        with open(output_scaler_path, 'rb') as f:
            output_scaler = pickle.load(f)
        df_output_scaled = pd.DataFrame(output_scaler.transform(df_output), columns=df_output.columns)
        print("Applied Min-Max scaling to output data for final model training.")
        
        # Apply scaling factor to make target values larger for training only
        df_output_scaled_for_training = df_output_scaled * TARGET_SCALING_FACTOR
        print(f"Multiplied target values by {TARGET_SCALING_FACTOR} for training to help model learn better.")
        
    except Exception as e:
        print(f"Error loading '{output_file}' for final model training: {e}. Skipping.")
        continue

    # Define target variables
    # Use the scaled version for training
    y_final = df_output_scaled_for_training.values.astype(float)  # Shape: (num_samples, 6)
    
    # Keep the unscaled version for comparison during validation
    y_final_unscaled = df_output_scaled.values.astype(float)  # Shape: (num_samples, 6)

    # Combine all data for final training
    X_final_train = torch.tensor(X[:, :len(categorical_columns)], dtype=torch.long)
    X_final_num_train = torch.tensor(X[:, len(categorical_columns):], dtype=torch.float)
    y_final_train = torch.tensor(y_final, dtype=torch.float)

    # Initialize the final model
    final_model = NeuralNet(embedding_info, numerical_input_dim, output_dim)
    print("Defined Neural Network architecture for final training.")

    # Define loss and optimizer
    criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer = optim.Adam(final_model.parameters(), lr=0.005, weight_decay=5e-4)

    # Training parameters
    num_epochs = NUM_EPOCHS
    patience = 100
    best_loss = np.inf
    patience_counter = 0

    print("Starting final model training on entire dataset...")

    for epoch in range(num_epochs):
        final_model.train()
        # Forward pass
        outputs = final_model(X_final_train, X_final_num_train)
        loss = criterion(outputs, y_final_train)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Validation loss (using same data since all data is used for training)
        final_model.eval()
        with torch.no_grad():
            val_outputs = final_model(X_final_train, X_final_num_train)
            val_loss = criterion(val_outputs, y_final_train)
            val_mae = mae_criterion(val_outputs, y_final_train)

        #print(f"Epoch [{epoch+1}/{num_epochs}], Training Loss: {loss.item():.6f}, Validation Loss: {val_loss.item():.6f}, Validation MAE: {val_mae.item():.6f}")

        # Early Stopping
        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            patience_counter = 0
            # Save the best model weights
            best_final_model_state = final_model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered for final model.")
                break

    # Load the best model weights
    final_model.load_state_dict(best_final_model_state)
    print(f"Best Validation Loss for Final Model: {best_loss:.6f}")

    # ------------------------------
    # Step 10: Evaluate the Final Model
    # ------------------------------
    final_model.eval()
    with torch.no_grad():
        # Get raw model outputs
        test_outputs = final_model(X_final_train, X_final_num_train)
        test_outputs_np = test_outputs.cpu().numpy()
        
        # Apply the rule based on categorical input values
        for i, sample in enumerate(X_final_train):
            for cat_idx, cat_col in enumerate(categorical_columns):
                if cat_col in mapping:

                    cat_value = sample[cat_idx].item() + 1  # Convert back to 1-based indexing
                    
                    # Check if the current output file is in the mapping for this categorical input
                    if any(output_file.lower() == mapped_file.lower() for mapped_file in mapping.get(cat_col, [])):
                        # Apply the rule based on categorical value
                        if cat_value == 1:
                            test_outputs_np[i, 0] = 0  # Set year_2025 to 0
                        elif cat_value == 2:
                            test_outputs_np[i, 0:2] = 0  # Set year_2025, year_2030 to 0
                        elif cat_value == 3:
                            test_outputs_np[i, 0:3] = 0  # Set year_2025, year_2030, year_2035 to 0
                        elif cat_value == 4:
                            test_outputs_np[i, 0:4] = 0  # Set year_2025, year_2030, year_2035, year_2040 to 0
        
        # Ensure all predictions are non-negative (clip any negative values to zero)
        test_outputs_np = np.maximum(test_outputs_np, 0)
        
        # Divide by scaling factor to make predictions comparable with unscaled targets
        test_outputs_np_unscaled = test_outputs_np / TARGET_SCALING_FACTOR
        
        # For loss calculation with scaled targets
        test_outputs = torch.tensor(test_outputs_np, dtype=torch.float)
        test_mse_final = criterion(test_outputs, y_final_train).item()
        test_mae_final = mae_criterion(test_outputs, y_final_train).item()
        test_nrmse_final = np.sqrt(test_mse_final) / (np.mean(np.abs(y_final)) + 1e-8)
        
        # For comparison with previous results, calculate metrics with unscaled values
        y_final_unscaled_tensor = torch.tensor(y_final_unscaled, dtype=torch.float)
        test_outputs_unscaled = torch.tensor(test_outputs_np_unscaled, dtype=torch.float)
        test_mse_final_unscaled = criterion(test_outputs_unscaled, y_final_unscaled_tensor).item()
        test_mae_final_unscaled = mae_criterion(test_outputs_unscaled, y_final_unscaled_tensor).item()
        test_nrmse_final_unscaled = np.sqrt(test_mse_final_unscaled) / (np.mean(np.abs(y_final_unscaled)) + 1e-8)
        
        # Calculate R2 score for unscaled values
        r2_final_unscaled = r2_score(y_final_unscaled, test_outputs_np_unscaled)
        
        # Calculate R2 score for each output column separately
        r2_per_column_final_unscaled = []
        for col in range(y_final_unscaled.shape[1]):
            r2_col = r2_score(y_final_unscaled[:, col], test_outputs_np_unscaled[:, col])
            r2_per_column_final_unscaled.append(r2_col)
        
        # --- Compute RMSLE using unscaled values ---
        # Adding 1 to avoid log(0) issues.
        y_final_np = y_final_unscaled
        rmsle_final = np.sqrt(np.mean((np.log(test_outputs_np_unscaled + 1) - np.log(y_final_np + 1)) ** 2))
        
        # --- Compute Mean values for test samples ---
        # For scaled values (what the model sees)
        mean_actual_scaled = np.mean(y_final_train.cpu().numpy(), axis=0)
        mean_predicted_scaled = np.mean(test_outputs_np, axis=0)
        
        # For unscaled values (for comparison with previous results)
        mean_actual = np.mean(y_final_np, axis=0)
        mean_predicted = np.mean(test_outputs_np_unscaled, axis=0)
        
        # --- Compute Mean values in original scale ---
        actual_vals_original = output_scaler.inverse_transform(y_final_np)
        predicted_vals_original = output_scaler.inverse_transform(test_outputs_np_unscaled)
        mean_actual_original = np.mean(actual_vals_original, axis=0)
        mean_predicted_original = np.mean(predicted_vals_original, axis=0)
    
    print(f"Final Model - Test Loss with scaled values (MSE): {test_mse_final:.6f}, (MAE): {test_mae_final:.6f}, (NRMSE): {test_nrmse_final:.6f}")
    print(f"Final Model - Test Loss with unscaled values (MSE): {test_mse_final_unscaled:.6f}, (MAE): {test_mae_final_unscaled:.6f}, (NRMSE): {test_nrmse_final_unscaled:.6f}, (RMSLE): {rmsle_final:.6f}")
    print(f"Final Model - R2 Score: {r2_final_unscaled:.6f}")
    print(f"Final Model - R2 Score per column: {r2_per_column_final_unscaled}")
    print(f"Mean Actual values (with scaling factor {TARGET_SCALING_FACTOR}):", mean_actual_scaled)
    print(f"Mean Predicted values (with scaling factor {TARGET_SCALING_FACTOR}):", mean_predicted_scaled)
    print("Mean Actual values (normalized 0-1):", mean_actual)
    print("Mean Predicted values (normalized 0-1):", mean_predicted)
    print("Mean Actual values (original scale):", mean_actual_original)
    print("Mean Predicted values (original scale):", mean_predicted_original)
    
    # Optionally, print sample Actual vs. Predicted values:
    actual_vals = y_final_train.cpu().numpy()
    predicted_vals = test_outputs_np
    
    # Get unscaled values for comparison
    actual_vals_unscaled = y_final_unscaled
    predicted_vals_unscaled = test_outputs_np_unscaled
    
    print("Sample Actual vs Predicted values for Final Model - in original scale:")
    for i in range(min(5, len(actual_vals))):
        print(f"  Actual: {actual_vals_original[i]}, Predicted: {predicted_vals_original[i]}")
    
    print("Sample Actual vs Predicted values for Final Model - in normalized scale (0-1):")
    for i in range(min(5, len(actual_vals))):
        print(f"  Actual: {actual_vals_unscaled[i]}, Predicted: {predicted_vals_unscaled[i]}")
    
    print(f"Sample Actual vs Predicted values for Final Model - with scaling factor ({TARGET_SCALING_FACTOR}):")
    for i in range(min(5, len(actual_vals))):
        print(f"  Actual: {actual_vals[i]}, Predicted: {predicted_vals[i]}")


    # ------------------------------
    # Step 11: Save Final Model Metrics
    # ------------------------------

    with open(metrics_report_path, 'a') as f:
        f.write(f"Final Model Metrics:\n")
        f.write(f"Test Loss with scaled values (MSE): {test_mse_final:.6f}\n")
        f.write(f"Test Loss with scaled values (MAE): {test_mae_final:.6f}\n")
        f.write(f"Test Loss with scaled values (NRMSE): {test_nrmse_final:.6f}\n")
        f.write(f"Test Loss with unscaled values (MSE): {test_mse_final_unscaled:.6f}\n")
        f.write(f"Test Loss with unscaled values (MAE): {test_mae_final_unscaled:.6f}\n")
        f.write(f"Test Loss with unscaled values (NRMSE): {test_nrmse_final_unscaled:.6f}\n")
        f.write(f"Test RMSLE: {rmsle_final:.6f}\n")
        f.write(f"Test R2 Score: {r2_final_unscaled:.6f}\n")
        f.write(f"Test R2 Score per column: {r2_per_column_final_unscaled}\n")
        f.write(f"Mean Actual values (with scaling factor {TARGET_SCALING_FACTOR}): {mean_actual_scaled}\n")
        f.write(f"Mean Predicted values (with scaling factor {TARGET_SCALING_FACTOR}): {mean_predicted_scaled}\n")
        f.write(f"Mean Actual values (normalized 0-1): {mean_actual}\n")
        f.write(f"Mean Predicted values (normalized 0-1): {mean_predicted}\n")
        f.write(f"Mean Actual values (original scale): {mean_actual_original}\n")
        f.write(f"Mean Predicted values (original scale): {mean_predicted_original}\n")
        f.write(f"----------------------------------------\n\n")


    # ------------------------------
    # Step 12: Save the Final Model
    # ------------------------------

    # Define the final model filename
    final_model_filename = os.path.splitext(output_file)[0] + '_final.pth'
    final_model_path = os.path.join(models_dir, final_model_filename)

    try:
        torch.save(final_model.state_dict(), final_model_path)
        print(f"Saved final trained model to '{final_model_path}'.")
    except Exception as e:
        print(f"Error saving final model '{final_model_filename}': {e}.")

    print(f"Completed training and saving of the final model for '{output_file}'.\n")

print("\nAll models have been processed and saved.")
print(f"Metrics have been saved to their respective report files in '{models_dir}'.")
