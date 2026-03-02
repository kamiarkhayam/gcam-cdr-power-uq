import os
import pandas as pd
import matplotlib.pyplot as plt

# Define the mapping between variable names and display names
variable_name_mapping = {
    'biofuel_CCS1_inputs_0': 'FT Biofuels CCS L1 Emergence',
    'biofuel_CCS2_inputs_0': 'FT Biofuels CCS L2 Emergence',
    'biomass_conv_inputs_0': 'Biomass IGCC Emergence',
    'biomass_H2_CCS_inputs_0': 'Biomass-H2 CCS Emergence',
    'biomass_igcc_inputs_0': 'Biomass Conv Emergence',
    'cell_ethanol_CCS1_inputs_0': 'Cellulosic CCS L1 Emergence',
    'cell_ethanol_CCS2_inputs_0': 'Cellulosic CCS L2 Emergence',
    'dac_ssp1_input1s_0': 'DAC Emergence',
    'dac_ssp1_input2s_0': 'DOC Emergence',
    'en_transformation_biochar_USA_f3_inputs_0': 'Biochar Emergence',
    'weathering_flatlow_inputs_0': 'ERW Emergence',
    'net_zero_trend_inputs_0': 'CO2 Constraint Trend',
    'biochar_cost_coefficients_0': 'Biochar Cost',
    'bioliquid_cost_coeff_biofuel_ccs1_0': 'FT Biofuels CCS L1 Cost',
    'bioliquid_cost_coeff_biofuel_ccs2_0': 'FT Biofuels CCS L2 Cost',
    'bioliquid_cost_coeff_cell_eth_ccs1_0': 'Cellulosic CCS L1 Cost',
    'bioliquid_cost_coeff_cell_eth_ccs2_0': 'Cellulosic CCS L2 Cost',
    'biomass_cost_coeff_base_conv_capital_0': 'Biomass Base Conv Cap. Cost',
    'biomass_cost_coeff_base_conv_fix_0': 'Biomass Base Conv FOM Cost',
    'biomass_cost_coeff_base_conv_var_0': 'Biomass Base Conv VOM Cost',
    'biomass_cost_coeff_base_igcc_capital_0': 'Biomass Base IGCC Cap. Cost',
    'biomass_cost_coeff_base_igcc_fix_0': 'Biomass Base IGCC FOM Cost',
    'biomass_cost_coeff_base_igcc_var_0': 'Biomass Base IGCC VOM Cost',
    'biomass_cost_coeff_int_conv_capital_0': 'Biomass Int Conv Cap. Cost',
    'biomass_cost_coeff_int_conv_fix_0': 'Biomass Int Conv FOM Cost',
    'biomass_cost_coeff_int_conv_var_0': 'Biomass Int Conv VOM Cost',
    'biomass_cost_coeff_int_igcc_capital_0': 'Biomass Int IGCC Cap. Cost',
    'biomass_cost_coeff_int_igcc_fix_0': 'Biomass Int IGCC FOM Cost',
    'biomass_cost_coeff_int_igcc_var_0': 'Biomass Int IGCC VOM Cost',
    'biomass_inputs_0': 'Biomass Constraint',
    'co2_storage_inputs_0': 'CO2 Storage Constraint',
    'coal_95_percentiles_ccs_cap_percentiles_0': 'Coal-95%-CCS Cap. Cost',
    'coal_95_percentiles_ccs_fix_percentiles_0': 'Coal-95%-CCS FOM Cost',
    'coal_95_percentiles_ccs_var_percentiles_0': 'Coal-95%-CCS VOM Cost',
    'coal_99_percentiles_ccs_cap_percentiles_0': 'Coal-99%-CCS Cap. Cost',
    'coal_99_percentiles_ccs_fix_percentiles_0': 'Coal-99%-CCS FOM Cost',
    'coal_99_percentiles_ccs_var_percentiles_0': 'Coal-99%-CCS VOM Cost',
    'coal_new_cap_percentiles_0': 'Coal-New Cap. Cost',
    'coal_new_fix_percentiles_0': 'Coal-New-CCS FOM Cost',
    'coal_new_var_percentiles_0': 'Coal-New-CCS VOM Cost',
    'commercial_pv_cap_percentiles_0': 'Commercial PV Cap. Cost',
    'commercial_pv_fix_percentiles_0': 'Commercial PV FOM Cost',
    'concentrating_solar_cap_percentiles_0': 'Conc. Solar Cap. Cost',
    'concentrating_solar_fix_percentiles_0': 'Conc. Solar FOM Cost',
    'concentrating_solar_var_percentiles_0': 'Conc. Solar VOM Cost',
    'dac_cost_coeff_high_elec_0': 'Hightemp DAC Elec. Cost',
    'dac_cost_coeff_high_ng_0': 'Hightemp DAC NG Cost',
    'dac_cost_coeff_low_heat_0': 'Lowtemp DAC Heatpump Cost',
    'dac_cost_coeff_stand_alone_0': 'DAC Stand Alone Cost',
    'distributed_wind_cap_percentiles_0': 'Dist. Wind Cap. Cost',
    'doc_cost_coefficients_0': 'DOC Cost',
    'erw_cost_coefficients_0': 'ERW Cost',
    'land_based_wind_cap_percentiles_0': 'Land Wind Cap. Cost',
    'land_based_wind_fix_percentiles_0': 'Land Wind FOM Cost',
    'land_carbon_inputs_0': 'Land Carbon Pricing',
    'ng_combined_cycle_f_frame_95_percentiles_ccs_cap_percentiles_0': 'NG CC F Frame 95% CCS Cap. Cost',
    'ng_combined_cycle_f_frame_95_percentiles_ccs_fix_percentiles_0': 'NG CC F Frame 95% CCS FOM Cost',
    'ng_combined_cycle_f_frame_95_percentiles_ccs_var_percentiles_0': 'NG CC F Frame 95% CCS VOM Cost',
    'ng_combined_cycle_f_frame_cap_percentiles_0': 'NG CC F Frame Cap. Cost',
    'ng_combined_cycle_f_frame_fix_percentiles_0': 'NG CC F Frame FOM Cost',
    'ng_combined_cycle_f_frame_var_percentiles_0': 'NG CC F Frame VOM Cost',
    'nuclear_ap1000_cap_percentiles_0': 'Nuclear AP1000 Cap. Cost',
    'offshore_wind_cap_percentiles_0': 'Offshore Wind Cap. Cost',
    'offshore_wind_fix_percentiles_0': 'Offshore Wind FOM Cost',
    'residential_pv_cap_percentiles_0': 'Commercial PV Cap. Cost',
    'residential_pv_fix_percentiles_0': 'Residential PV FOM Cost',
    'rockweathering_inputs_0_15': 'ERW Constraint Global',
    'rockweathering_inputs_0_31': 'ERW Constraint USA',
    'utility_scale_battery_storage_cap_percentiles_0': 'Utility Battery Storage Cap. Cost',
    'utility_scale_battery_storage_fix_percentiles_0': 'Utility Battery Storage FOM Cost',
    'utility_scale_pv_plus_battery_cap_percentiles_0': 'Utility PV-Battery Cap. Cost',
    'utility_scale_pv_plus_battery_fix_percentiles_0': 'Utility PV-Battery FOM Cost'
}

# ------------------------------
# Plot Sobol Indices from Saved CSV Files with Customizations
# ------------------------------
def plot_sobol_indices_with_customizations(sobol_directory, save_directory):
    # Ensure the save directory exists
    if not os.path.exists(save_directory):
        os.makedirs(save_directory)

    # Iterate over all files in the Sobol indices directory
    for file_name in os.listdir(sobol_directory):
        if file_name.endswith("_sobol_indices.csv"):
            # Load the CSV file
            file_path = os.path.join(sobol_directory, file_name)
            df = pd.read_csv(file_path)
            
            # Map variable names to their display names
            df['Variable'] = df['Variable'].map(variable_name_mapping).fillna(df['Variable'])
            
            # Plot Total Sobol Indices
            plt.figure(figsize=(12, 6))
            plt.bar(df['Variable'], df['ST'], color='black')
            plt.ylabel("Total Sobol Index", fontname="Times New Roman")
            plt.xlabel("Variables", fontname="Times New Roman")
            plt.ylim(bottom=0)
            plt.xticks(rotation=45, ha='right', fontname="Times New Roman")
            plt.tight_layout()
            
            # Save the plot
            plot_file_name = f"{os.path.splitext(file_name)[0]}_ST_indices.png"
            plot_file_path = os.path.join(save_directory, plot_file_name)
            plt.savefig(plot_file_path, dpi=300)
            plt.show()
            print(f"Saved plot for ST indices to '{plot_file_path}'")

# ------------------------------
# Main Execution Block
# ------------------------------
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    from config import RESULTS_DIR, FIGURES_DIR
    
    # Define the directory where Sobol indices are stored
    sobol_directory = os.path.join(RESULTS_DIR, 'sobol')

    # Define the directory where plots will be saved
    plot_save_directory = os.path.join(FIGURES_DIR, 'gsa_plots')
    os.makedirs(plot_save_directory, exist_ok=True)

    # Generate plots with customizations
    plot_sobol_indices_with_customizations(sobol_directory, plot_save_directory)
