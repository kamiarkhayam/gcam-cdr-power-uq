import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import RESULTS_DIR, FIGURES_DIR

sobol_directory = os.path.join(RESULTS_DIR, 'sobol')
plot_save_directory = os.path.join(FIGURES_DIR, 'gsa_plots')
os.makedirs(plot_save_directory, exist_ok=True)

# Define technology categories
# 1. Generation technologies (all those that are used for power/fuel generation)
generation_tech = [
    "biomass_generations",
    "coal_generations",
    "gas_generations",
    "hydro_generations",
    "nuclear_generations",
    "refined_liquids_generations",
    "rooftop_pv_generations",
    "solar_generations",
    "wind_generations",
    "slow_pyrolysis_biochars"  # if considered under generation
]

# 2. Renewable generation technologies (typically renewable sources)
renewable_generation_tech = [
    "biomass_generations",       # assuming sustainable biomass
    "hydro_generations",
    "rooftop_pv_generations",
    "solar_generations",
    "wind_generations"
]

# 3. Non-renewable generation technologies (fossil-based or non-renewable)
nonrenewable_generation_tech = [
    "coal_generations",
    "gas_generations",
    "nuclear_generations",
    "refined_liquids_generations"
]

# 4. Carbon sequestration technologies (those using CCS or similar processes)
carbon_sequestration_tech = [
    "biomass_base_conv_CCSs",
    "biomass_base_IGCC_CCSs",
    "biomass_H_CCSs",
    "biomass_int_conv_CCSs",
    "biomass_int_IGCC_CCSs",
    "cellulosic_ethanol_CCS_level1s",
    "cellulosic_ethanol_CCS_level2s",
    "direct_ocean_captures",
    "FT_biofuels_CCS_level1s",
    "FT_biofuels_CCS_level2s",
    "hightemp_dac_elecs",
    "hightemp_dac_NGs",
    "lowtemp_DAC_heatpumps",
    "rock_weatherings",
    "slow_pyrolysis_biochars"
]

# 5. Direct Air or Ocean Capture technologies
dac_tech = [
    "direct_ocean_captures",
    "hightemp_dac_elecs",
    "hightemp_dac_NGs",
    "lowtemp_DAC_heatpumps"
]

# 6. Biomass-Based Pathways with CCS (biomass routes that incorporate carbon capture)
biomass_ccs_tech = [
    "biomass_base_conv_CCSs",
    "biomass_base_IGCC_CCSs",
    "biomass_H_CCSs",
    "biomass_int_conv_CCSs",
    "biomass_int_IGCC_CCSs",
    "cellulosic_ethanol_CCS_level1s",
    "cellulosic_ethanol_CCS_level2s",
    "FT_biofuels_CCS_level1s",
    "FT_biofuels_CCS_level2s"
]

# Plot titles for technology names
plot_titles = {
    'biomass_base_IGCC_CCSs': 'Biomass Base IGCC with CCS',
    'biomass_int_IGCC_CCSs': 'Biomass Intermediate IGCC with CCS',
    'biomass_base_conv_CCSs': 'Biomass Base Conventional with CCS',
    'biomass_int_conv_CCSs': 'Biomass Intermediate Conventional with CCS',
    'direct_ocean_captures': 'Direct Ocean Capture',
    'hightemp_dac_NGs': 'High-Temperature DAC using Natural Gas',
    'hightemp_dac_elecs': 'High-Temperature DAC using Electricity',
    'lowtemp_DAC_heatpumps': 'Low-Temperature DAC using Heat Pumps',
    'rock_weatherings': 'Rock Weathering',
    'biomass_H_CCSs': 'Biomass Hydrogen with CCS',
    'FT_biofuels_CCS_level1s': 'FT Biofuels CCS Level 1',
    'FT_biofuels_CCS_level2s': 'FT Biofuels CCS Level 2',
    'cellulosic_ethanol_CCS_level1s': 'Cellulosic Ethanol CCS Level 1',
    'cellulosic_ethanol_CCS_level2s': 'Cellulosic Ethanol CCS Level 2',
    'slow_pyrolysis_biochars': 'Slow Prolysis Biochar',
    'gas_generations': 'Natural Gas Generation',
    'biomass_generations': 'Biomass Generation',
    'coal_generations': 'Coal Generation',
    'hydro_generations': 'Hydropower Generation',
    'nuclear_generations': 'Nuclear Generation',
    'refined_liquids_generations': 'Refined Liquids Generation',
    'rooftop_pv_generations': 'Rooftop PV Generation',
    'solar_generations': 'Utility Solar Generation',
    'wind_generations': 'Wind Generation'
}

# Variable name mapping for x-axis labels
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
    'net_zero_end_value_inputs_0': 'Carbon Policy',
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

# Add grouped variable mapping
grouped_variable_mapping = {
    "FT Biofuels CCS Emergence": [
        "biofuel_CCS1_inputs_0",  # FT Biofuels CCS L1 Emergence
        "biofuel_CCS2_inputs_0"   # FT Biofuels CCS L2 Emergence
    ],
    "Biomass Conversion Emergence": [
        "biomass_conv_inputs_0",  # Biomass IGCC Emergence
        "biomass_H2_CCS_inputs_0",  # Biomass-H2 CCS Emergence
        "biomass_igcc_inputs_0"     # Biomass Conv Emergence
    ],
    "Cellulosic CCS Emergence": [
        "cell_ethanol_CCS1_inputs_0",  # Cellulosic CCS L1 Emergence
        "cell_ethanol_CCS2_inputs_0"   # Cellulosic CCS L2 Emergence
    ],
    "Biochar Emergence": [
        "en_transformation_biochar_USA_f3_inputs_0"  # Biochar Emergence
    ],
    "Enhanced Rock Weathering Emergence": [
        "weathering_flatlow_inputs_0"  # ERW Emergence
    ],
    "CO₂ Constraint Trend": [
        "net_zero_trend_inputs_0"  # CO₂ Constraint Trend
    ],
    "Biomass Constraint": [
        "biomass_inputs_0"  # Biomass Constraint
    ],
    "CO₂ Storage Constraint": [
        "co2_storage_inputs_0"  # CO₂ Storage Constraint
    ],
    "Rock Weathering Constraints": [
        "rockweathering_inputs_0_15",  # ERW Constraint Global
        "rockweathering_inputs_0_31"   # ERW Constraint USA
    ],
    "Biochar Cost": [
        "biochar_cost_coefficients_0"  # Biochar Cost
    ],
    "FT Biofuels CCS Cost": [
        "bioliquid_cost_coeff_biofuel_ccs1_0",  # FT Biofuels CCS L1 Cost
        "bioliquid_cost_coeff_biofuel_ccs2_0"   # FT Biofuels CCS L2 Cost
    ],
    "Cellulosic CCS Cost": [
        "bioliquid_cost_coeff_cell_eth_ccs1_0",  # Cellulosic CCS L1 Cost
        "bioliquid_cost_coeff_cell_eth_ccs2_0"   # Cellulosic CCS L2 Cost
    ],
    "Biomass Conversion Cost": [
        "biomass_cost_coeff_base_conv_capital_0",  # Biomass Base Conv Cap. Cost
        "biomass_cost_coeff_base_conv_fix_0",      # Biomass Base Conv FOM Cost
        "biomass_cost_coeff_base_conv_var_0",      # Biomass Base Conv VOM Cost
        "biomass_cost_coeff_base_igcc_capital_0",    # Biomass Base IGCC Cap. Cost
        "biomass_cost_coeff_base_igcc_fix_0",        # Biomass Base IGCC FOM Cost
        "biomass_cost_coeff_base_igcc_var_0",        # Biomass Base IGCC VOM Cost
        "biomass_cost_coeff_int_conv_capital_0",     # Biomass Int Conv Cap. Cost
        "biomass_cost_coeff_int_conv_fix_0",         # Biomass Int Conv FOM Cost
        "biomass_cost_coeff_int_conv_var_0",         # Biomass Int Conv VOM Cost
        "biomass_cost_coeff_int_igcc_capital_0",       # Biomass Int IGCC Cap. Cost
        "biomass_cost_coeff_int_igcc_fix_0",           # Biomass Int IGCC FOM Cost
        "biomass_cost_coeff_int_igcc_var_0"            # Biomass Int IGCC VOM Cost
    ],
    "Coal Cost": [
        "coal_95_percentiles_ccs_cap_percentiles_0",  # Coal-95%-CCS Cap. Cost
        "coal_95_percentiles_ccs_fix_percentiles_0",  # Coal-95%-CCS FOM Cost
        "coal_95_percentiles_ccs_var_percentiles_0",  # Coal-95%-CCS VOM Cost
        "coal_99_percentiles_ccs_cap_percentiles_0",  # Coal-99%-CCS Cap. Cost
        "coal_99_percentiles_ccs_fix_percentiles_0",  # Coal-99%-CCS FOM Cost
        "coal_99_percentiles_ccs_var_percentiles_0",  # Coal-99%-CCS VOM Cost
        "coal_new_cap_percentiles_0",               # Coal-New Cap. Cost
        "coal_new_fix_percentiles_0",               # Coal-New-CCS FOM Cost
        "coal_new_var_percentiles_0"                # Coal-New-CCS VOM Cost
    ],
    "Concentrating Solar Cost": [
        "concentrating_solar_cap_percentiles_0",  # Conc. Solar Cap. Cost
        "concentrating_solar_fix_percentiles_0",  # Conc. Solar FOM Cost
        "concentrating_solar_var_percentiles_0"   # Conc. Solar VOM Cost
    ],
    "Direct Air Capture (DAC) Cost": [
        "dac_cost_coeff_high_elec_0",     # Hightemp DAC Elec. Cost
        "dac_cost_coeff_high_ng_0",       # Hightemp DAC NG Cost
        "dac_cost_coeff_low_heat_0",      # Lowtemp DAC Heatpump Cost
        "dac_cost_coeff_stand_alone_0"    # DAC Stand Alone Cost
    ],
    "Distributed Wind Cost": [
        "distributed_wind_cap_percentiles_0"  # Dist. Wind Cap. Cost
    ],
    "Direct Ocean Capture (DOC) Cost": [
        "doc_cost_coefficients_0"  # DOC Cost
    ],
    "Enhanced Rock Weathering (ERW) Cost": [
        "erw_cost_coefficients_0"  # ERW Cost
    ],
    "Land-based Wind Cost": [
        "land_based_wind_cap_percentiles_0",  # Land Wind Cap. Cost
        "land_based_wind_fix_percentiles_0"   # Land Wind FOM Cost
    ],
    "Natural Gas Combined Cycle Cost": [
        "ng_combined_cycle_f_frame_95_percentiles_ccs_cap_percentiles_0",  # NG CC F Frame 95% CCS Cap. Cost
        "ng_combined_cycle_f_frame_95_percentiles_ccs_fix_percentiles_0",  # NG CC F Frame 95% CCS FOM Cost
        "ng_combined_cycle_f_frame_95_percentiles_ccs_var_percentiles_0",  # NG CC F Frame 95% CCS VOM Cost
        "ng_combined_cycle_f_frame_cap_percentiles_0",                   # NG CC F Frame Cap. Cost
        "ng_combined_cycle_f_frame_fix_percentiles_0",                   # NG CC F Frame FOM Cost
        "ng_combined_cycle_f_frame_var_percentiles_0"                    # NG CC F Frame VOM Cost
    ],
    "Nuclear Cost": [
        "nuclear_ap1000_cap_percentiles_0"  # Nuclear AP1000 Cap. Cost
    ],
    "Offshore Wind Cost": [
        "offshore_wind_cap_percentiles_0",  # Offshore Wind Cap. Cost
        "offshore_wind_fix_percentiles_0"   # Offshore Wind FOM Cost
    ],
    "Residential/Commercial PV Cost": [
        "residential_pv_cap_percentiles_0",  # Commercial PV Cap. Cost
        "residential_pv_fix_percentiles_0"   # Residential PV FOM Cost
    ],
    "Utility Scale Battery and PV-Battery Cost": [
        "utility_scale_battery_storage_cap_percentiles_0",  # Utility Battery Storage Cap. Cost
        "utility_scale_battery_storage_fix_percentiles_0",  # Utility Battery Storage FOM Cost
        "utility_scale_pv_plus_battery_cap_percentiles_0",  # Utility PV-Battery Cap. Cost
        "utility_scale_pv_plus_battery_fix_percentiles_0"   # Utility PV-Battery FOM Cost
    ],
    "DAC/DOC Emergence": [
        "dac_ssp1_input1s_0",  # DAC Emergence
        "dac_ssp1_input2s_0"   # DOC Emergence
    ],
    "Land Carbon Pricing": [
        "land_carbon_inputs_0"  # Land Carbon Pricing
    ]
}

# Create reverse mapping (from variable to group)
variable_to_group = {}
for group_name, variables in grouped_variable_mapping.items():
    for var in variables:
        variable_to_group[var] = group_name

# Dictionary to store all Sobol indices files
all_sobol_files = []

# Read and process files - improved file detection
for file_name in os.listdir(sobol_directory):
    if file_name.endswith("_sobol_indices.csv"):
        file_path = os.path.join(sobol_directory, file_name)
        
        # Extract technology name from filename
        tech_name = None
        for tech in generation_tech + carbon_sequestration_tech + dac_tech + biomass_ccs_tech:
            if tech in file_name:
                tech_name = tech
                break
        
        if tech_name:
            # Load the CSV file
            df = pd.read_csv(file_path)
            
            # Add technology column
            df['Technology'] = tech_name
            
            # Add to combined list
            all_sobol_files.append(df)
        else:
            print(f"Warning: Could not extract technology name from {file_name}")

# Combine all files into one DataFrame
if all_sobol_files:
    all_sobol_data = pd.concat(all_sobol_files, ignore_index=True)
    print(f"Loaded {len(all_sobol_files)} Sobol indices files.")
else:
    print("Error: No valid Sobol indices files found.")
    exit(1)

# Filter out 'SUM' rows that might have been included in the CSV files
all_sobol_data = all_sobol_data[all_sobol_data['Variable'] != 'SUM']

# Function to create grouped technology plot with grouped variables
def create_grouped_plot(group_name, tech_list, save_name):
    # Filter data for the specified technologies
    group_data = all_sobol_data[all_sobol_data['Technology'].isin(tech_list)]
    
    if len(group_data) == 0:
        print(f"Warning: No data found for {group_name} group.")
        return
    
    # Average Sobol indices across technologies in this group
    averaged_sobol = group_data.groupby("Variable", as_index=False)["ST"].mean()
    
    # Group variables according to the provided mapping
    grouped_sobol = []
    for group, variables in grouped_variable_mapping.items():
        # Filter for variables that exist in our dataset
        existing_vars = [var for var in variables if var in averaged_sobol['Variable'].values]
        if existing_vars:
            # Calculate the mean ST for this group
            group_st = averaged_sobol[averaged_sobol['Variable'].isin(existing_vars)]['ST'].mean()
            grouped_sobol.append({
                'Group': group,
                'ST': group_st,
                'Count': len(existing_vars)
            })
    
    # Convert to DataFrame and sort
    grouped_df = pd.DataFrame(grouped_sobol)
    
    # Handle case where no groups match
    if len(grouped_df) == 0:
        print(f"Warning: No variable groups match the data for {group_name}.")
        return
    
    # Select top 10 groups by ST value
    top_10 = grouped_df.nlargest(10, 'ST')
    
    # Sort by ST value (descending for vertical bar charts)
    top_10 = top_10.sort_values('ST', ascending=False)
    
    # Plot - using a larger, more presentation-friendly size
    plt.figure(figsize=(12, 9))
    
    # Create vertical bar chart
    bars = plt.bar(top_10['Group'], top_10['ST'], color='black')
    
    # Add labels and styling
    plt.ylabel("Averaged Total Sobol Index", fontname="Times New Roman", fontsize=20)
    plt.xlabel("", fontname="Times New Roman")  # Empty label since we're using rotated text
    plt.ylim(bottom=0)
    #plt.title(f"Top 10 Influential Variable Groups for {group_name}", fontname="Times New Roman", fontsize=22)
    
    # Rotate x-axis labels by 45 degrees
    plt.xticks(fontname="Times New Roman", fontsize=18, rotation=45, ha='right')
    plt.yticks(fontname="Times New Roman", fontsize=18)
    
    # Add count as text above each bar
    for i, bar in enumerate(bars):
        count = top_10.iloc[i]['Count']
        
    
    # Adjust layout to accommodate rotated labels
    plt.tight_layout()
    
    # Save the plot
    plot_file_path = os.path.join(plot_save_directory, f"{save_name}_grouped_top10_ST_indices.png")
    plt.savefig(plot_file_path, dpi=300, bbox_inches='tight')
    print(f"Saved grouped {group_name} Sobol plot to '{plot_file_path}'")
    plt.close()  # Close to avoid displaying in console

# Create the 6 requested plots with grouped variables
create_grouped_plot("All Generation Technologies", [tech for tech in generation_tech if tech != "hydro_generations"], "generation_tech")
create_grouped_plot("Renewable Generation Technologies", [tech for tech in renewable_generation_tech if tech != "hydro_generations"], "renewable_gen_tech")
create_grouped_plot("Non-Renewable Generation Technologies", nonrenewable_generation_tech, "nonrenewable_gen_tech")
create_grouped_plot("Carbon Sequestration Technologies", carbon_sequestration_tech, "carbon_sequestration_tech")
create_grouped_plot("Direct Air or Ocean Capture Technologies", dac_tech, "dac_tech")
create_grouped_plot("Biomass-Based CCS Pathways", biomass_ccs_tech, "biomass_ccs_tech")

# Dictionary to store Sobol indices per individual technology
tech_sobol_data = {}

# Process files for individual technology plots (original functionality)
for file_name in os.listdir(sobol_directory):
    if file_name.endswith("_sobol_indices.csv"):
        # Find the technology name from the file name
        tech_name = None
        for tech in generation_tech + carbon_sequestration_tech + dac_tech + biomass_ccs_tech:
            if tech in file_name:
                tech_name = tech
                break
        
        if not tech_name:
            continue  # Skip if no match found
            
        # Load the CSV file
        file_path = os.path.join(sobol_directory, file_name)
        df = pd.read_csv(file_path)
        
        # Filter out 'SUM' rows 
        df = df[df['Variable'] != 'SUM']
        
        # Store data in dictionary
        if tech_name not in tech_sobol_data:
            tech_sobol_data[tech_name] = []
        
        tech_sobol_data[tech_name].append(df)

# Process and plot averaged Sobol indices for individual technologies
for tech_name, df_list in tech_sobol_data.items():
    combined_df = pd.concat(df_list)
    averaged_sobol = combined_df.groupby("Variable", as_index=False)["ST"].mean()
    
    # Select top 15 Sobol indices
    top_15 = averaged_sobol.nlargest(15, 'ST')
    
    # Apply variable name mapping
    top_15['Mapped_Variable'] = top_15['Variable'].map(variable_name_mapping).fillna(top_15['Variable'])
    
    # Sort by ST value for consistent display
    top_15 = top_15.sort_values('ST', ascending=True)
    
    # Plot
    plt.figure(figsize=(12, 10))
    plt.barh(top_15['Mapped_Variable'], top_15['ST'], color='black')
    plt.xlabel("Averaged Total Sobol Index", fontname="Times New Roman", fontsize=18)
    plt.ylabel("Variables", fontname="Times New Roman", fontsize=18)
    plt.xlim(left=0)
    plt.title(f"{tech_name.replace('_', ' ').title()}", fontname="Times New Roman", fontsize=20)
    plt.yticks(fontname="Times New Roman", fontsize=16)
    plt.xticks(fontname="Times New Roman", fontsize=16)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file_name = f"{tech_name}_averaged_ST_indices.png"
    plot_file_path = os.path.join(plot_save_directory, plot_file_name)
    plt.savefig(plot_file_path, dpi=300)
    plt.close()  # Close to avoid displaying in notebook/console
    
    print(f"Saved averaged Sobol plot for '{tech_name}' to '{plot_file_path}'")

###############################################################################
# MULTI-PANEL GROUPED PLOTS FOR TECHNOLOGIES
###############################################################################

# Organize technologies for multi-panel plots
generation_techs = [tech for tech in tech_sobol_data.keys() if tech in generation_tech and tech != "hydro_generations"]
carbon_sequestration_techs = [tech for tech in tech_sobol_data.keys() if tech in carbon_sequestration_tech]

# Sort them for consistent display
generation_techs.sort()
carbon_sequestration_techs.sort()

def create_multi_panel_plot(tech_list, figure_title, filename, ncols, num_vars=5):
    """
    Creates a multi-panel figure with subplots for each technology in tech_list.
    Each subplot shows the top (num_vars) most influential variables.
    
    Args:
        tech_list: List of technologies to include
        figure_title: Title for the overall figure
        filename: Filename to save the figure
        ncols: Number of columns in the subplot grid
        num_vars: Number of top variables to show in each subplot
    """
    n = len(tech_list)
    nrows = int(np.ceil(n / ncols))
    # Use a larger figure size for presentation with wider panels (0.6 aspect ratio)
    # Increased vertical spacing by making the figure taller
    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 8 * nrows))  # Increased height from 7 to 8
    
    # Convert to array and flatten for easy iteration
    if n > 1:
        axes = np.array(axes).reshape(nrows, ncols).flatten()
    else:
        axes = [axes]
    
    for i, tech_name in enumerate(tech_list):
        ax = axes[i]
        
        # Get Sobol data for this technology
        if tech_name in tech_sobol_data:
            df_list = tech_sobol_data[tech_name]
            combined_df = pd.concat(df_list)
            averaged_sobol = combined_df.groupby("Variable", as_index=False)["ST"].mean()
            
            # Select top N variables
            top_n = averaged_sobol.nlargest(num_vars, 'ST')
            
            # Apply variable name mapping
            top_n['Mapped_Variable'] = top_n['Variable'].map(variable_name_mapping).fillna(top_n['Variable'])
            
            # Sort for vertical bar chart (descending)
            top_n = top_n.sort_values('ST', ascending=False)
            
            # Plot vertical bar chart
            bars = ax.bar(top_n['Mapped_Variable'], top_n['ST'], color='black')
            
            # Set subplot title using the nice titles - INCREASED FONT SIZE
            nice_title = plot_titles.get(tech_name, tech_name.replace('_', ' ').title())
            ax.set_title(nice_title, fontsize=18, fontweight='bold', family='Times New Roman')  # Increased from 16 to 18
            
            # Set axis labels and ticks - INCREASED FONT SIZE
            ax.set_ylabel("Total Sobol Index", fontsize=16, fontweight='bold', family='Times New Roman')  # Increased from 14 to 16
            
            # Rotate x-axis labels
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=16, fontname="Times New Roman")
            
            # Increase y-axis tick label size
            ax.tick_params(axis='y', labelsize=16)  # Increased from 14 to 16
            
            # Set y-axis tick labels to use Times New Roman
            for tick in ax.get_yticklabels():
                tick.set_fontname("Times New Roman")
                
            # Add grid
            ax.grid(True, linestyle='--', alpha=0.7, axis='y')
            
            # Set y-axis limit to improve visual consistency
            max_val = top_n['ST'].max() * 1.1
            ax.set_ylim(0, max_val)
            
        else:
            print(f"Warning: No data found for technology {tech_name}")
            ax.text(0.5, 0.5, f"No data for {tech_name}", 
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=16, family='Times New Roman')  # Increased from 14 to 16
            ax.axis('off')
    
    # Turn off any remaining empty subplots
    for j in range(i+1, nrows * ncols):
        axes[j].axis('off')
    
    # Tight layout with minimal padding
    plt.tight_layout(
        pad=1.0,
        w_pad=0.2,
        h_pad=1.5  # Increased from 1.0 to 1.5 for more vertical space
    )

    # Adjust subplot spacing - increased vertical spacing (hspace)
    fig.subplots_adjust(
        left=0.05,
        right=0.95,
        bottom=0.20,
        top=0.95,
        wspace=0.25,
        hspace=0.80  # Increased from 0.60 to 0.80 for more vertical space between panels
    )
    
    # Save the figure
    save_path = os.path.join(plot_save_directory, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved multi-panel plot to '{save_path}'")
    plt.close()

# Create the two multi-panel plots
create_multi_panel_plot(
    carbon_sequestration_techs, 
    "Carbon Sequestration Technologies", 
    "carbon_sequestration_multipanel.png", 
    ncols=3,
    num_vars=10
)

create_multi_panel_plot(
    generation_techs, 
    "Generation Technologies", 
    "generation_multipanel.png", 
    ncols=3,
    num_vars=10
)

print("All plots have been generated successfully.")
