import numpy as np
import matplotlib.pyplot as plt
from SALib.sample import saltelli
from SALib.analyze import sobol
from scipy.stats import norm
import torch
import torch.nn as nn
import pandas as pd
import os
import pickle  # for loading scalers & metadata
os.environ["OMP_NUM_THREADS"] = "1"

# ------------------------------
# Define the Neural Network Architecture
# ------------------------------
# Ensure that this matches the architecture used during training
class NeuralNet(nn.Module):
    def __init__(self, embedding_info, numerical_input_dim, output_dim):
        super(NeuralNet, self).__init__()
        self.embeddings = nn.ModuleList()
        for num_categories in embedding_info.values():
            embedding_dim = min(10, (num_categories + 1) // 2)  # Reduced embedding dimensions
            self.embeddings.append(nn.Embedding(num_categories, embedding_dim))

        # Calculate total embedding dimensions
        total_embedding_dim = sum([emb.embedding_dim for emb in self.embeddings])

        # Simplified network architecture matching training
        self.fc1 = nn.Linear(total_embedding_dim + numerical_input_dim, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 256)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(256, 128)
        self.relu3 = nn.ReLU()
        self.fc4 = nn.Linear(128, output_dim)

    def forward(self, x_cat, x_num):
        embeddings = []
        for i, emb in enumerate(self.embeddings):
            embeddings.append(emb(x_cat[:, i]))
        x = torch.cat(embeddings, dim=1)
        x = torch.cat([x, x_num], dim=1)
        x = self.fc1(x); x = self.relu1(x)
        x = self.fc2(x); x = self.relu2(x)
        x = self.fc3(x); x = self.relu3(x)
        x = self.fc4(x)
        return x

# ------------------------------
# Define the List of Input Variables
# ------------------------------
# Update this list to include all 72 variables with their types and parameters
variables = [
    # Categorical inputs (first 11 here)
    {'name': 'biofuel_CCS1_inputs_0', 'type': 'categorical'},
    {'name': 'biofuel_CCS2_inputs_0', 'type': 'categorical'},
    {'name': 'biomass_conv_inputs_0', 'type': 'categorical'},
    {'name': 'biomass_H2_CCS_inputs_0', 'type': 'categorical'},
    {'name': 'biomass_igcc_inputs_0', 'type': 'categorical'},
    {'name': 'cell_ethanol_CCS1_inputs_0', 'type': 'categorical'},
    {'name': 'cell_ethanol_CCS2_inputs_0', 'type': 'categorical'},
    {'name': 'dac_ssp1_input1s_0', 'type': 'categorical'},
    {'name': 'dac_ssp1_input2s_0', 'type': 'categorical'},
    {'name': 'en_transformation_biochar_USA_f3_inputs_0', 'type': 'categorical'},
    {'name': 'weathering_flatlow_inputs_0', 'type': 'categorical'},

    # Numerical inputs (add until you reach 72 variables)
    {'name': 'biochar_cost_coefficients_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'bioliquid_cost_coeff_biofuel_ccs1_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'bioliquid_cost_coeff_biofuel_ccs2_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'bioliquid_cost_coeff_cell_eth_ccs1_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'bioliquid_cost_coeff_cell_eth_ccs2_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_base_conv_capital_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_base_conv_fix_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_base_conv_var_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_base_igcc_capital_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_base_igcc_fix_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_base_igcc_var_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_int_conv_capital_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_int_conv_fix_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_int_conv_var_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_int_igcc_capital_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_int_igcc_fix_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_cost_coeff_int_igcc_var_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'biomass_inputs_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'co2_storage_inputs_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_95_percentiles_ccs_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_95_percentiles_ccs_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_95_percentiles_ccs_var_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_99_percentiles_ccs_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_99_percentiles_ccs_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_99_percentiles_ccs_var_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_new_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_new_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'coal_new_var_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'commercial_pv_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'commercial_pv_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'concentrating_solar_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'concentrating_solar_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'concentrating_solar_var_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'dac_cost_coeff_high_elec_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'dac_cost_coeff_high_ng_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'dac_cost_coeff_low_heat_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'dac_cost_coeff_stand_alone_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'distributed_wind_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'doc_cost_coefficients_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'erw_cost_coefficients_0', 'type': 'gaussian', 'mu': 1, 'sigma': 0.25},
    {'name': 'land_based_wind_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'land_based_wind_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'land_carbon_inputs_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'net_zero_end_value_inputs_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'ng_combined_cycle_f_frame_95_percentiles_ccs_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'ng_combined_cycle_f_frame_95_percentiles_ccs_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'ng_combined_cycle_f_frame_95_percentiles_ccs_var_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'ng_combined_cycle_f_frame_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'ng_combined_cycle_f_frame_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'ng_combined_cycle_f_frame_var_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'nuclear_ap1000_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'offshore_wind_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'offshore_wind_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'residential_pv_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'residential_pv_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'rockweathering_inputs_0_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'rockweathering_inputs_0_1', 'type': 'uniform', 'a': 0, 'b': 1},   
    {'name': 'utility_scale_battery_storage_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'utility_scale_battery_storage_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'utility_scale_pv_plus_battery_cap_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    {'name': 'utility_scale_pv_plus_battery_fix_percentiles_0', 'type': 'uniform', 'a': 0, 'b': 1},
    # Add any missing variables here to reach 72
]

# ------------------------------
# Define the List of Model Filenames
# ------------------------------
model_file_names = [
    'biomass_base_IGCC_CCSs_0_filtered_final.pth',
    'biomass_int_IGCC_CCSs_0_filtered_final.pth',
    'biomass_base_conv_CCSs_0_filtered_final.pth',
    'biomass_int_conv_CCSs_0_filtered_final.pth',
    'hightemp_dac_NGs_0_filtered_final.pth',
    'hightemp_dac_elecs_0_filtered_final.pth',
    'lowtemp_DAC_heatpumps_0_filtered_final.pth',
    'rock_weatherings_0_filtered_final.pth',
    'biomass_H_CCSs_0_filtered_final.pth',
    'FT_biofuels_CCS_level1s_0_filtered_final.pth',
    'FT_biofuels_CCS_level2s_0_filtered_final.pth',
    'cellulosic_ethanol_CCS_level1s_0_filtered_final.pth',
    'cellulosic_ethanol_CCS_level2s_0_filtered_final.pth',
    'direct_ocean_captures_0_filtered_final.pth',
    'slow_pyrolysis_biochars_0_filtered_final.pth',
    'gas_generations_0_filtered_final.pth',
    'biomass_generations_0_filtered_final.pth',
    'coal_generations_0_filtered_final.pth',
    'hydro_generations_0_filtered_final.pth',
    'nuclear_generations_0_filtered_final.pth',
    'refined_liquids_generations_0_filtered_final.pth',
    'rooftop_pv_generations_0_filtered_final.pth',
    'solar_generations_0_filtered_final.pth',
    'wind_generations_0_filtered_final.pth'
]

# ------------------------------
# Define the Mapping between Categorical Inputs and Outputs
# ------------------------------
mapping = {
    "biofuel_CCS1_inputs_0": [
        "FT_biofuels_CCS_level1s_0_filtered_final"
    ],
    "biofuel_CCS2_inputs_0": [
        "FT_biofuels_CCS_level2s_0_filtered_final"
    ],
    "cell_ethanol_CCS1_inputs_0": [
        "cellulosic_ethanol_CCS_level1s_0_filtered_final"
    ],
    "cell_ethanol_CCS2_inputs_0": [
        "cellulosic_ethanol_CCS_level2s_0_filtered_final"
    ],
    "dac_ssp1_input1s_0": [
        "hightemp_dac_NGs_0_filtered_final",
        "hightemp_dac_elecs_0_filtered_final",
        "lowtemp_DAC_heatpumps_0_filtered_final",
        "direct_ocean_captures_0_filtered_final"
    ],
    "weathering_flatlow_inputs_0": [
        "rock_weatherings_0_filtered_final"
    ],
    "en_transformation_biochar_USA_f3_inputs_0": [
        "slow_pyrolysis_biochars_0_filtered_final"
    ],
    "biomass_H2_CCS_inputs_0": [
        "biomass_H_CCSs_0_filtered_final"
    ],
    "biomass_igcc_inputs_0": [
        "biomass_base_IGCC_CCSs_0_filtered_final",
        "biomass_int_IGCC_CCSs_0_filtered_final"
    ],
    "biomass_conv_inputs_0": [
        "biomass_base_conv_CCSs_0_filtered_final",
        "biomass_int_conv_CCSs_0_filtered_final"
    ],
 
}

# ------------------------------
# Define the Input Transformation Function
# ------------------------------
def define_inputs(N, variables):
    # Define the SALib problem
    problem = {
        'num_vars': len(variables),
        'names': [var['name'] for var in variables],
        'bounds': [[0, 1]] * len(variables)  # Uniform sampling initially
    }

    # Generate samples using Saltelli sampler
    param_values = saltelli.sample(problem, N, calc_second_order=True)

    # Transform variables based on their types
    for i, var in enumerate(variables):
        if var['type'] == 'categorical':
            # First 11 categoricals → quartiles 0..3
            if i < 11:
                param_values[:, i] = np.where(
                    param_values[:, i] < 0.25, 0,
                    np.where(param_values[:, i] < 0.5, 1,
                             np.where(param_values[:, i] < 0.75, 2, 3))
                )
        elif var['type'] == 'gaussian':
            mu = var['mu']; sigma = var['sigma']
            param_values[:, i] = norm(loc=mu, scale=sigma).ppf(param_values[:, i])
        elif var['type'] == 'uniform':
            a = var['a']; b = var['b']
            param_values[:, i] = param_values[:, i] * (b - a) + a
        else:
            raise ValueError(f"Unknown variable type: {var['type']}")

    return problem, param_values

# ------------------------------
# Load Neural Network Models & Output Scalers
# ------------------------------
def load_models(output_file_names, embedding_info, numerical_input_dim, output_dim, model_directory, scalers_directory):
    models = []
    output_scalers = []

    # Define output year names (columns)
    output_years = ['year_2025', 'year_2030', 'year_2035', 'year_2040', 'year_2045', 'year_2050']

    for file_name in output_file_names:
        model_path = os.path.join(model_directory, file_name)

        # Extract base name without the _final suffix for scaler lookup
        base_name = os.path.splitext(file_name)[0]
        scaler_base_name = base_name[:-6] if base_name.endswith('_final') else base_name

        # Load output scaler for this model
        output_scaler_path = os.path.join(scalers_directory, f'output_scaler_{scaler_base_name}.pkl')
        if os.path.exists(output_scaler_path):
            with open(output_scaler_path, 'rb') as f:
                output_scaler = pickle.load(f)
            if not hasattr(output_scaler, 'feature_names_in_'):
                output_scaler.feature_names_in_ = np.array(output_years, dtype=object)
            print(f"Loaded output scaler for '{scaler_base_name}' from '{output_scaler_path}'.")
        else:
            output_scaler = None
            print(f"Output scaler not found for '{scaler_base_name}'. Proceeding without output scaling.")
        output_scalers.append(output_scaler)

        if not os.path.exists(model_path):
            print(f"Model file '{file_name}' not found in directory '{model_directory}'. Skipping.")
            models.append(None)
            continue

        model = NeuralNet(embedding_info, numerical_input_dim, output_dim)
        try:
            # Using weights_only=True to avoid pickle security warning
            model.load_state_dict(torch.load(model_path, weights_only=True))
            model.eval()
            models.append(model)
            print(f"Loaded model '{file_name}'.")
        except Exception as e:
            print(f"Error loading model '{file_name}': {e}")
            models.append(None)

    return models, output_scalers

# ------------------------------
# Perform Forward Passes (uses training-order tensors)
# ------------------------------
def get_model_outputs(models, X_cat, X_num, model_file_names, categorical_columns,
                      output_scalers=None, target_scaling_factor=100.0, device='cpu'):
    outputs = []
    X_cat = X_cat.to(device)
    X_num = X_num.to(device)

    output_years = ['year_2025','year_2030','year_2035','year_2040','year_2045','year_2050']

    for idx, model in enumerate(models):
        if model is None:
            outputs.append(np.full((X_cat.shape[0], 6), np.nan))
            continue

        with torch.no_grad():
            out = model(X_cat, X_num).cpu().numpy()

            # Enforce your early-year zeroing rule per mapping
            model_base_name = os.path.splitext(model_file_names[idx])[0]
            for i in range(X_cat.shape[0]):
                for cat_idx, cat_col in enumerate(categorical_columns):
                    if cat_col in mapping:
                        cat_value = int(X_cat[i, cat_idx].cpu().item()) + 1  # back to 1-based
                        if any(model_base_name.lower() == m.lower() for m in mapping[cat_col]):
                            if   cat_value == 1: out[i, 0]   = 0
                            elif cat_value == 2: out[i, 0:2] = 0
                            elif cat_value == 3: out[i, 0:3] = 0
                            elif cat_value == 4: out[i, 0:4] = 0

            out = np.maximum(out, 0)
            out_unscaled = out / target_scaling_factor

            if output_scalers is not None and idx < len(output_scalers) and output_scalers[idx] is not None:
                out_df = pd.DataFrame(out_unscaled, columns=output_years)
                out_orig = output_scalers[idx].inverse_transform(out_df)
                outputs.append(out_orig)
            else:
                outputs.append(out_unscaled)

    return outputs

# ------------------------------
# Perform Sensitivity Analysis for Multiple Outputs
# ------------------------------
def perform_sensitivity_analysis_multiple(problem, param_values, outputs, normalize_indices=True):
    output_years = ['year_2025', 'year_2030', 'year_2035', 'year_2040', 'year_2045', 'year_2050']

    def safe_sobol_analyze(problem, Y_column):
        try:
            uniq = np.unique(Y_column)
            if len(uniq) <= 1 or abs(np.percentile(Y_column, 95) - np.percentile(Y_column, 5)) < 1e-8:
                print("  Constant or near-constant output; skipping analysis.")
                return None

            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                warnings.filterwarnings("ignore", category=UserWarning, message="Constant values encountered")
                result = sobol.analyze(problem, Y_column, calc_second_order=True, print_to_console=False)

            S1 = np.maximum(result['S1'], 0)
            ST = np.maximum(result['ST'], 0)
            S1_sum, ST_sum = S1.sum(), ST.sum()
            print(f"  Sum of first-order indices (S1): {S1_sum:.4f}")
            print(f"  Sum of total-order indices (ST): {ST_sum:.4f}")

            if normalize_indices:
                if S1_sum > 1.0:
                    S1 /= S1_sum
                    S1_sum = 1.0
                if ST_sum < 1.0:
                    ST *= (1.0 / ST_sum)
                elif ST_sum > 1.0:
                    ST /= ST_sum
                ST_sum = 1.0

            result['S1'], result['ST'] = S1, ST
            result['S1_sum'], result['ST_sum'] = S1_sum, ST_sum
            return result

        except Exception as e:
            print(f"  Error in Sobol analysis: {e}")
            return None

    sensitivity_results = {}
    for model_idx, Y in enumerate(outputs):
        if np.any(np.isnan(Y) | np.isinf(Y)):
            print(f"Model {model_idx} outputs invalid; skipping.")
            sensitivity_results[model_idx] = None
            continue

        Si_list = []
        for out_idx in range(Y.shape[1]):
            Y_col = Y[:, out_idx]
            std_val = np.std(Y_col)
            zero_frac = np.mean(np.abs(Y_col) < 1e-10)

            if std_val < 1e-8:
                print(f"Output for Model {model_idx}, {output_years[out_idx]} near-zero variance; skipping.")
                Si_list.append(None)
                continue
            if zero_frac > 0.9:
                print(f"Output for Model {model_idx}, {output_years[out_idx]} >90% zeros; skipping.")
                Si_list.append(None)
                continue

            print(f"Performing Sobol analysis for Model {model_idx}, {output_years[out_idx]}")
            Si = safe_sobol_analyze(problem, Y_col)
            Si_list.append(Si)

        sensitivity_results[model_idx] = Si_list

    return sensitivity_results

# ------------------------------
# Save Sobol Indices to Files
# ------------------------------
def save_sobol_indices(sensitivity_results, problem, model_file_names, save_directory):
    output_years = ['year_2025', 'year_2030', 'year_2035', 'year_2040', 'year_2045', 'year_2050']

    if not os.path.exists(save_directory):
        os.makedirs(save_directory)

    for model_idx, Si_list in sensitivity_results.items():
        if Si_list is None:
            print(f"No sensitivity results for model '{model_file_names[model_idx]}', skipping save.")
            continue

        for out_idx, Si in enumerate(Si_list):
            if Si is None:
                print(f"No sensitivity results for Model '{model_file_names[model_idx]}', {output_years[out_idx]} due to zero variance, skipping save.")
                continue

            data = {'Variable': problem['names'], 'S1': Si['S1'], 'ST': Si['ST']}
            df = pd.DataFrame(data)

            model_name = os.path.splitext(model_file_names[model_idx])[0]
            filename = f"{model_name}_{output_years[out_idx]}_sobol_indices.csv"
            file_path = os.path.join(save_directory, filename)

            summary_df = pd.DataFrame({
                'Variable': ['SUM'],
                'S1': [Si.get('S1_sum', np.sum(Si['S1']))],
                'ST': [Si.get('ST_sum', np.sum(Si['ST']))]
            })
            df = pd.concat([df, summary_df], ignore_index=True)

            df.to_csv(file_path, index=False)
            print(f"Saved Sobol indices for Model '{model_file_names[model_idx]}', {output_years[out_idx]} to '{file_path}'.")
            print(f"  Sum of S1: {Si.get('S1_sum', np.sum(Si['S1'])):.4f}, Sum of ST: {Si.get('ST_sum', np.sum(Si['ST'])):.4f}")

# ------------------------------
# Plot Sensitivity Indices
# ------------------------------
def plot_sobol_indices_multiple(sensitivity_results, problem, output_file_names, save_directory, top_n=None):
    output_years = ['year_2025', 'year_2030', 'year_2035', 'year_2040', 'year_2045', 'year_2050']

    for model_idx, Si_list in sensitivity_results.items():
        if Si_list is None:
            print(f"Skipping plotting for model index {model_idx} due to invalid outputs.")
            continue

        for out_idx, Si in enumerate(Si_list):
            if Si is None:
                print(f"Skipping plotting for Model {model_idx}, {output_years[out_idx]} due to zero variance.")
                continue

            S1 = Si['S1']; ST = Si['ST']
            variable_names = problem['names']

            df = pd.DataFrame({'Variable': variable_names, 'S1': S1, 'ST': ST}).sort_values('ST', ascending=False)

            if top_n is not None and top_n < len(df):
                df = df.head(top_n)
                print(f"Showing only top {top_n} variables for Model {model_idx}, {output_years[out_idx]}")

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))

            ax1.barh(df['Variable'], df['S1'])
            ax1.set_title(f'First Order Sobol Indices (S1)\n{output_file_names[model_idx]} - {output_years[out_idx]}')
            ax1.set_xlabel('Index Value')
            S1_sum = Si.get('S1_sum', np.sum(S1))
            ax1.axvline(x=S1_sum, color='r', linestyle='--')
            ax1.text(S1_sum, -0.5, f'Sum = {S1_sum:.4f}', rotation=90, color='r')
            ax1.set_xlim(0, max(1.0, S1_sum * 1.1))

            ax2.barh(df['Variable'], df['ST'])
            ax2.set_title(f'Total Order Sobol Indices (ST)\n{output_file_names[model_idx]} - {output_years[out_idx]}')
            ax2.set_xlabel('Index Value')
            ST_sum = Si.get('ST_sum', np.sum(ST))
            ax2.axvline(x=ST_sum, color='r', linestyle='--')
            ax2.text(ST_sum, -0.5, f'Sum = {ST_sum:.4f}', rotation=90, color='r')
            ax2.set_xlim(0, max(1.0, ST_sum * 1.1))

            plt.tight_layout()

            model_name = os.path.splitext(output_file_names[model_idx])[0]
            filename = f'{model_name}_{output_years[out_idx]}_sobol_indices.png'
            plt.savefig(os.path.join(save_directory, filename), dpi=300)
            plt.show()

            if len(df) > 10:
                plt.figure(figsize=(10, 6))
                top10 = df.head(10)
                plt.barh(top10['Variable'], top10['ST'], label='Total Order (ST)')
                plt.barh(top10['Variable'], top10['S1'], label='First Order (S1)')
                plt.title(f'Top 10 Variables by Sensitivity\n{output_file_names[model_idx]} - {output_years[out_idx]}')
                plt.xlabel('Sobol Index Value')
                plt.legend()
                plt.tight_layout()
                top10_filename = f'{model_name}_{output_years[out_idx]}_top10_sobol_indices.png'
                plt.savefig(os.path.join(save_directory, top10_filename), dpi=300)
                plt.show()

# ------------------------------
# Main Execution Block
# ------------------------------
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    from config import MODELS_DIR, SCALERS_DIR, RESULTS_DIR
    
    # Paths
    model_directory = MODELS_DIR
    scalers_directory = SCALERS_DIR
    sobol_save_directory = os.path.join(RESULTS_DIR, 'sobol')
    os.makedirs(sobol_save_directory, exist_ok=True)

    TARGET_SCALING_FACTOR = 100.0
    N = 1024
    NORMALIZE_INDICES = True
    PLOT_TOP_N = 15

    # 1) Sample inputs
    problem, param_values = define_inputs(N, variables)

    # 2) Load training-time metadata & scaler  [FIXED + RUNTIME GUARDS]
    meta_path = os.path.join(scalers_directory, 'input_feature_metadata.pkl')
    with open(meta_path, 'rb') as f:
        feature_meta = pickle.load(f)
    
    categorical_cols_tr = feature_meta['categorical_columns']
    numerical_cols_tr   = feature_meta['numerical_columns']
    pass_through_nums   = feature_meta.get('pass_through_numericals', [])
    scaler_cols_tr      = feature_meta.get('scaler_columns', [])
    
    input_scaler_path = os.path.join(scalers_directory, 'input_scaler.pkl')
    with open(input_scaler_path, 'rb') as f:
        input_scaler = pickle.load(f)
    


    # 3) Assemble SA samples in *training* order/scale
    sa_names = [v['name'] for v in variables]
    sa_index = {name: i for i, name in enumerate(sa_names)}
    df_sa = pd.DataFrame(index=range(param_values.shape[0]))

    # Categoricals (already 0..3 from define_inputs)
    for c in categorical_cols_tr:
        df_sa[c] = param_values[:, sa_index[c]].astype(int)

    # Numericals (original space first)
    for n in numerical_cols_tr:
        df_sa[n] = param_values[:, sa_index[n]]

     # Scale numericals exactly like training (only the columns the scaler was fit on)
    if scaler_cols_tr:
        df_sa[scaler_cols_tr] = input_scaler.transform(df_sa[scaler_cols_tr].values)


    # Restore pass-through numericals (e.g., net_zero) to original values & clip to [0,1]
    for n in pass_through_nums:
        orig_vals = param_values[:, sa_index[n]]
        df_sa[n] = np.clip(orig_vals, 0.0, 1.0)

    # Final tensors
    X_cat = torch.tensor(df_sa[categorical_cols_tr].values, dtype=torch.long)
    X_num = torch.tensor(df_sa[numerical_cols_tr].values, dtype=torch.float)

    # Embeddings info + dims
    embedding_info = {c: 4 for c in categorical_cols_tr}  # quartiles → 4
    numerical_input_dim = len(numerical_cols_tr)
    output_dim = 6  # (2025..2050)
    
    # ---- Sanity checks: features & scaler agreement ----
    
    # 1) All training-time categorical columns must exist in SA input
    missing_cats = set(categorical_cols_tr) - set(df_sa.columns)
    assert not missing_cats, f"Missing categorical columns in SA input: {sorted(missing_cats)}"
    
    # 2) Numerical columns must match exactly (SA numericals = all SA cols minus categoricals)
    num_from_sa = [c for c in df_sa.columns if c not in categorical_cols_tr]
    if set(num_from_sa) != set(numerical_cols_tr):
        extra   = set(num_from_sa) - set(numerical_cols_tr)
        missing = set(numerical_cols_tr) - set(num_from_sa)
        raise AssertionError(
            f"Numerical set mismatch. Extra in SA: {sorted(extra)}; Missing from SA: {sorted(missing)}"
        )
    
    # 3) Pass-through numericals must NOT be in scaler columns
    overlap = set(pass_through_nums).intersection(scaler_cols_tr)
    assert not overlap, f"Pass-through columns unexpectedly in scaler: {sorted(overlap)}"
    
    # 4) All scaler columns must exist in SA input
    missing_scaler_cols = set(scaler_cols_tr) - set(df_sa.columns)
    assert not missing_scaler_cols, f"Missing scaler columns in SA input: {sorted(missing_scaler_cols)}"
    
    # 5) Scaler must have been fit on exactly scaler_cols_tr (and in the same order)
    if hasattr(input_scaler, "feature_names_in_"):
        if list(input_scaler.feature_names_in_) != list(scaler_cols_tr):
            raise AssertionError(
                "Input scaler feature order/names mismatch training.\n"
                f"scaler.feature_names_in_ = {list(input_scaler.feature_names_in_)}\n"
                f"expected scaler_cols_tr   = {list(scaler_cols_tr)}"
            )
    


    # 4) Load models & output scalers
    models, output_scalers = load_models(
        model_file_names, embedding_info, numerical_input_dim, output_dim,
        model_directory, scalers_directory
    )

    # 5) Forward passes
    outputs = get_model_outputs(
        models,
        X_cat,
        X_num,
        model_file_names,
        categorical_columns=categorical_cols_tr,
        output_scalers=output_scalers,
        target_scaling_factor=TARGET_SCALING_FACTOR
    )

    # 6) Sobol sensitivity
    sensitivity_results = perform_sensitivity_analysis_multiple(
        problem, param_values, outputs, normalize_indices=NORMALIZE_INDICES
    )

    # 7) Save & plot
    save_sobol_indices(sensitivity_results, problem, model_file_names, sobol_save_directory)
    plot_sobol_indices_multiple(sensitivity_results, problem, model_file_names, sobol_save_directory, top_n=PLOT_TOP_N)
