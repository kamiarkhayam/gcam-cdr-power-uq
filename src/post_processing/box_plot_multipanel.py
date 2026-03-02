import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import RESULTS_DIR, FIGURES_DIR

# Directory paths for the Excel files
probabilistic_dir = RESULTS_DIR
deterministic_dir = os.path.join(RESULTS_DIR, 'deterministic')
plot_dir = os.path.join(FIGURES_DIR, 'box_plots')
os.makedirs(plot_dir, exist_ok=True)

# Define the file names
probabilistic_file_names = [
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

deterministic_file_names = [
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

plot_titles = {
    'biomass_base_IGCC_CCSs_0_filtered': 'Biomass Base IGCC with CCS',
    'biomass_int_IGCC_CCSs_0_filtered': 'Biomass Intermediate IGCC with CCS',
    'biomass_base_conv_CCSs_0_filtered': 'Biomass Base Conventional with CCS',
    'biomass_int_conv_CCSs_0_filtered': 'Biomass Intermediate Conventional with CCS',
    'direct_ocean_captures_0_filtered': 'Direct Ocean Capture',
    'hightemp_dac_NGs_0_filtered': 'High-Temp. DAC using Natural Gas',
    'hightemp_dac_elecs_0_filtered': 'High-Temp. DAC using Electricity',
    'lowtemp_DAC_heatpumps_0_filtered': 'Low-Temp. DAC using Heat Pumps',
    'rock_weatherings_0_filtered': 'Rock Weathering',
    'biomass_H_CCSs_0_filtered': 'Biomass Hydrogen with CCS',
    'FT_biofuels_CCS_level1s_0_filtered': 'FT Biofuels CCS Level 1',
    'FT_biofuels_CCS_level2s_0_filtered': 'FT Biofuels CCS Level 2',
    'cellulosic_ethanol_CCS_level1s_0_filtered': 'Cellulosic Ethanol CCS Level 1',
    'cellulosic_ethanol_CCS_level2s_0_filtered': 'Cellulosic Ethanol CCS Level 2',
    'slow_pyrolysis_biochars_0_filtered': 'Slow Prolysis Biochar',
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

# List of files that should have y-axis as "Electricity Generation (EJ/yr)"
electricity_generation_files = {
    'gas_generations_0_filtered',
    'biomass_generations_0_filtered',
    'coal_generations_0_filtered',
    'hydro_generations_0_filtered',
    'nuclear_generations_0_filtered',
    'refined_liquids_generations_0_filtered',
    'rooftop_pv_generations_0_filtered',
    'solar_generations_0_filtered',
    'wind_generations_0_filtered'
}

# Load and process data
probabilistic_data = {}
deterministic_data = {}

for prob_file, det_file in zip(probabilistic_file_names, deterministic_file_names):
    prob_path = os.path.join(probabilistic_dir, prob_file)
    det_path = os.path.join(deterministic_dir, det_file)
    
    # Load probabilistic data if file exists
    if os.path.exists(prob_path):
        probabilistic_data[prob_file] = pd.read_excel(prob_path).iloc[:, 1:].values

    # Load deterministic data if file exists
    if os.path.exists(det_path):
        deterministic_data[prob_file] = pd.read_excel(det_path).iloc[0, 1:].values

# Plot settings
years = [2025, 2030, 2035, 2040, 2045, 2050]
font_properties = {'family': 'Times New Roman', 'weight': 'bold', 'size': 14}

# plot_dir already set above

###############################################################################
# 1) INDIVIDUAL PLOTS (same as before)
###############################################################################
for prob_file, data in probabilistic_data.items():
    key = prob_file.replace('.xlsx', '')
    plt.figure(figsize=(12, 7))
    plt.boxplot(data, labels=years, notch=False, patch_artist=True,
                boxprops=dict(facecolor='lightseagreen', linewidth=2),
                medianprops=dict(color='darkred', linewidth=2),
                whiskerprops=dict(color='teal', linewidth=2),
                capprops=dict(color='teal', linewidth=2),
                flierprops=dict(marker='o', color='green', alpha=0.5),
                meanprops=dict(marker='D', markeredgecolor='black', markerfacecolor='firebrick'),
                showmeans=False, showfliers=False)

    # Add deterministic data if available
    if prob_file in deterministic_data:
        plt.plot(range(1, len(years)+1), deterministic_data[prob_file], 'r^-', label='Median Value', markersize=10)

    plt.title(plot_titles.get(key, key), fontsize=22, fontweight='bold', family='Times New Roman')
    plt.xlabel('Year', fontsize=20, fontweight='bold', family='Times New Roman')
    ylabel = "Electricity Generation (EJ/yr)" if key in electricity_generation_files else "Carbon Capture (mtCO2/yr)"
    plt.ylabel(ylabel, fontsize=20, fontweight='bold', family='Times New Roman')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=18, family='Times New Roman')
    plt.yticks(fontsize=18, family='Times New Roman')
    plt.legend(frameon=False, fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{key}.png"), dpi=300)
    plt.show()

###############################################################################
# 2) GROUPED PLOTS: NON-GENERATION vs. GENERATION
###############################################################################

# Separate keys into generation vs. non-generation based on your set
all_keys = [pf.replace('.xlsx', '') for pf in probabilistic_data.keys()]
gen_keys = [k for k in all_keys if k in electricity_generation_files]
non_gen_keys = [k for k in all_keys if k not in electricity_generation_files]

# Sort them so the subplots have a consistent order
gen_keys.sort()
non_gen_keys.sort()

# Helper function to plot multiple subplots in one figure
def plot_subplots(keys_list, figure_title, filename, ncols):
    """
    Creates subplots for each key in keys_list and saves the figure to plot_dir/filename.
    ncols: number of columns to use in the grid.
    """
    n = len(keys_list)
    nrows = int(np.ceil(n / ncols))
    
    # Make the figure wider by increasing the width multiplier (from 5 to 7)
    # This will create more rectangular subplot frames
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5 * nrows))
    axes = axes.flatten()  # Flatten the array for easy iteration
    
    # Force matplotlib to draw the figure once to initialize all elements
    plt.draw()

    for i, key in enumerate(keys_list):
        ax = axes[i]
        # Retrieve the raw data
        prob_file = key + '.xlsx'
        data = probabilistic_data.get(prob_file, None)

        if data is not None:
            # Boxplot
            box = ax.boxplot(data, labels=years, notch=False, patch_artist=True,
                       boxprops=dict(facecolor='lightseagreen', linewidth=2),
                       medianprops=dict(color='darkred', linewidth=2),
                       whiskerprops=dict(color='teal', linewidth=2),
                       capprops=dict(color='teal', linewidth=2),
                       flierprops=dict(marker='o', color='green', alpha=0.5),
                       meanprops=dict(marker='D', markeredgecolor='black', markerfacecolor='firebrick'),
                       showmeans=False, showfliers=False)
            
            # Deterministic line if available
            median_line = None
            if prob_file in deterministic_data:
                median_line = ax.plot(range(1, len(years)+1), deterministic_data[prob_file],
                        'r^-', label='Median Value', markersize=8)[0]
        
        # Set subplot title and labels with increased font sizes (additional 2 units)
        ax.set_title(plot_titles.get(key, key), fontsize=20, fontweight='bold', family='Times New Roman')
        ax.set_xlabel('Year', fontsize=18, fontweight='bold', family='Times New Roman')
        if key in electricity_generation_files:
            ax.set_ylabel("Electricity Generation (EJ/yr)", fontsize=18, fontweight='bold', family='Times New Roman')
        else:
            ax.set_ylabel("Carbon Capture (mtCO2/yr)", fontsize=18, fontweight='bold', family='Times New Roman')
        
        # Remove grid
        ax.grid(False)
        
        # Set tick parameters and font with increased size (additional 2 units)
        ax.tick_params(axis='both', which='major', labelsize=18)
        
        # Set tick labels to Times New Roman
        for label in ax.get_xticklabels():
            label.set_fontfamily('Times New Roman')
        for label in ax.get_yticklabels():
            label.set_fontfamily('Times New Roman')
        
        # Use ScalarFormatter with scientific notation and proper offset
        from matplotlib.ticker import ScalarFormatter
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))  # Always use scientific notation
        ax.yaxis.set_major_formatter(formatter)
        
        # Force drawing to create the offset text
        fig.canvas.draw()
        
        # Adjust the offset text (exponent) with increased font size (additional 2 units)
        offset_text = ax.yaxis.get_offset_text()
        offset_text.set_size(18)
        offset_text.set_family('Times New Roman')
        offset_text.set_weight('bold')
        offset_text.set_position((-0.05, 1.05))  # Position at the top
        
        # Create custom legend with both box and median line
        legend_elements = []
        
        # Add box to legend
        if 'box' in locals():
            legend_elements.append(plt.Rectangle((0,0), 1, 1, facecolor='lightseagreen', edgecolor='black', label='Distribution'))
        
        # Add median line to legend if it exists
        if 'median_line' in locals() and median_line is not None:
            legend_elements.append(median_line)
        
        # Set legend with Times New Roman font and increased size (additional 2 units)
        legend = ax.legend(handles=legend_elements, loc='best', frameon=False, fontsize=18)
        plt.setp(legend.get_texts(), family='Times New Roman')

    # Turn off any extra axes if n isn't a perfect multiple of ncols
    for j in range(i+1, nrows * ncols):
        axes[j].axis('off')
    
    # Apply extremely tight layout with minimal padding
    plt.tight_layout(pad=0.2, w_pad=0.2, h_pad=0.2)
    
    # Adjust spacing between subplots
    fig.subplots_adjust(
        left=0.02,    # space from left edge of figure
        right=0.98,   # space from right edge of figure
        bottom=0.04,  # space from bottom edge
        top=0.96,     # space from top edge
        wspace=0.15,  # decreased space between columns to maximize plot width
        hspace=0.25   # space between rows
    )
    
    # Final drawing to ensure all changes take effect
    fig.canvas.draw()
    
    save_path = os.path.join(plot_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# Create one figure for non-generation with 3 columns instead of 5
plot_subplots(non_gen_keys, "Non-Generation Technologies", "non_generation_technologies.png", ncols=3)

# Create one figure for generation with 3 columns
plot_subplots(gen_keys, "Generation Technologies", "generation_technologies.png", ncols=3)