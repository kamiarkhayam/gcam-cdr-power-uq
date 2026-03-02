"""
Correlation-matrix explorer for CDR and generation technologies.
---------------------------------------------------------------
Requirements
  pip install pandas matplotlib openpyxl
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ──────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import RESULTS_DIR, FIGURES_DIR

FILE_PATH = os.path.join(RESULTS_DIR, 'outputs_processed_filtered.xlsx')
SHOW_ONLY_UPPER = True             # mask lower triangle in plots
c_t = 0.0                          # correlations with |r| < c_t will be blanked
SAVE_FIGS = True                  # True → PNG files will be written next to Excel file
FIGURE_SAVE_DIR = os.path.join(FIGURES_DIR, 'correlation_plots')
os.makedirs(FIGURE_SAVE_DIR, exist_ok=True)

# set a larger default font size
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 16,            # base font size for text
    'xtick.labelsize': 14,      # x-tick labels
    'ytick.labelsize': 14,      # y-tick labels
    'axes.labelsize': 14,       # if you had axis labels
    'figure.titlesize': 16,     # if you had a figure title
})


# Master list of sheet names expected in the file
ALL_TECH_CODES = [
    'biomass_base_IGCC_CCSs', 'biomass_int_IGCC_CCSs',
    'biomass_base_conv_CCSs', 'biomass_int_conv_CCSs',
    'direct_ocean_captures', 'hightemp_dac_NGs', 'hightemp_dac_elecs',
    'lowtemp_DAC_heatpumps', 'rock_weatherings', 'biomass_H_CCSs',
    'FT_biofuels_CCS_level1s', 'FT_biofuels_CCS_level2s',
    'cellulosic_ethanol_CCS_level1s', 'cellulosic_ethanol_CCS_level2s',
    'slow_pyrolysis_biochars', 'gas_generations', 'biomass_generations',
    'coal_generations', 'hydro_generations', 'nuclear_generations',
    'refined_liquids_generations', 'rooftop_pv_generations',
    'solar_generations', 'wind_generations'
]

# Friendly labels for each tech
sheet_titles = {
    'biomass_base_IGCC_CCSs': 'Biomass Base IGCC with CCS',
    'biomass_int_IGCC_CCSs': 'Biomass Intermediate IGCC with CCS',
    'biomass_base_conv_CCSs': 'Biomass Base Conventional with CCS',
    'biomass_int_conv_CCSs': 'Biomass Intermediate Conventional with CCS',
    'direct_ocean_captures': 'Direct Ocean Capture (Stand-alone)',
    'hightemp_dac_NGs': 'High-Temp DAC using Natural Gas',
    'hightemp_dac_elecs': 'High-Temp DAC using Electricity',
    'lowtemp_DAC_heatpumps': 'Low-Temp DAC using Heat Pumps',
    'rock_weatherings': 'Rock Weathering',
    'biomass_H_CCSs': 'Biomass Hydrogen with CCS',
    'FT_biofuels_CCS_level1s': 'FT Biofuels CCS Level 1',
    'FT_biofuels_CCS_level2s': 'FT Biofuels CCS Level 2',
    'cellulosic_ethanol_CCS_level1s': 'Cellulosic Ethanol CCS 1',
    'cellulosic_ethanol_CCS_level2s': 'Cellulosic Ethanol CCS 2',
    'slow_pyrolysis_biochars': 'Slow Pyrolysis Biochar',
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

# Groupings
electricity_generation = {
    'gas_generations', 'biomass_generations', 'coal_generations',
    'hydro_generations', 'nuclear_generations',
    'refined_liquids_generations', 'rooftop_pv_generations',
    'solar_generations', 'wind_generations'
}
carbon_sequestration_tech = {
    "biomass_base_conv_CCSs", "biomass_base_IGCC_CCSs", "biomass_H_CCSs",
    "biomass_int_conv_CCSs", "biomass_int_IGCC_CCSs",
    "cellulosic_ethanol_CCS_level1s", "cellulosic_ethanol_CCS_level2s",
    "direct_ocean_captures", "FT_biofuels_CCS_level1s", "FT_biofuels_CCS_level2s",
    "hightemp_dac_elecs", "hightemp_dac_NGs", "lowtemp_DAC_heatpumps",
    "rock_weatherings", "slow_pyrolysis_biochars"
}
renewable_generation_tech = {
    'biomass_generations', 'hydro_generations', 'rooftop_pv_generations',
    'solar_generations', 'wind_generations'
}
nonrenewable_generation_tech = {
    'coal_generations', 'gas_generations', 'nuclear_generations',
    'refined_liquids_generations'
}
dac_tech = {
    "direct_ocean_captures", "hightemp_dac_elecs",
    "hightemp_dac_NGs", "lowtemp_DAC_heatpumps"
}
biomass_ccs_tech = {
    "biomass_base_conv_CCSs", "biomass_base_IGCC_CCSs", "biomass_H_CCSs",
    "biomass_int_conv_CCSs", "biomass_int_IGCC_CCSs",
    "cellulosic_ethanol_CCS_level1s", "cellulosic_ethanol_CCS_level2s",
    "FT_biofuels_CCS_level1s", "FT_biofuels_CCS_level2s"
}

GROUPS = {
    "Renewables": renewable_generation_tech,
    "Non-renewables": nonrenewable_generation_tech,
    "DAC": dac_tech,
    "Biomass-CCS": biomass_ccs_tech,
}

# ──────────────────────────────────────────
# 2. GLOBAL STYLE
# ──────────────────────────────────────────
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# ──────────────────────────────────────────
# 3. DATA INGEST
# ──────────────────────────────────────────
years = [2025, 2030, 2035, 2040, 2045, 2050]
xls = pd.ExcelFile(FILE_PATH)

mean_ts = {}
for code in ALL_TECH_CODES:
    if code in xls.sheet_names:
        df = pd.read_excel(FILE_PATH, sheet_name=code)
        mean_ts[code] = df.iloc[:, 1:].mean(axis=0).values

df_mean = pd.DataFrame(mean_ts, index=years).T

# ──────────────────────────────────────────
# 4. HELPERS
# ──────────────────────────────────────────
def heatmap(mat, row_labels, col_labels, save_path=None):
    m = mat.copy()
    # blank correlations whose |r| < c_t
    m = m.mask(m.abs() < c_t)
    # mask lower triangle if requested
    if SHOW_ONLY_UPPER and m.shape == (len(row_labels), len(col_labels)):
        mask = np.tril(np.ones(m.shape), k=-1).astype(bool)
        m = m.mask(mask)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(m, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels([sheet_titles.get(c, c) for c in col_labels], rotation=90)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels([sheet_titles.get(r, r) for r in row_labels])
    fig.colorbar(im, ax=ax, label='Pearson r')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.show()

# ──────────────────────────────────────────
# 5. OUTPUT DIRECTORY
# ──────────────────────────────────────────
base_dir = os.path.dirname(FILE_PATH)
out_dir = os.path.join(base_dir, 'corr_plots')
os.makedirs(out_dir, exist_ok=True)

# ──────────────────────────────────────────
# 6. PLOTTING ALL VIEWS
# ──────────────────────────────────────────
# 6.1 Individual technologies
mat_all = df_mean.T.corr()
heatmap(mat_all, mat_all.index, mat_all.columns,
        save_path=os.path.join(out_dir, "corr_individual.png") if SAVE_FIGS else None)

# 6.2 Electricity-generation only
gen_list = sorted(electricity_generation)
mat_gen = df_mean.loc[gen_list].T.corr()
heatmap(mat_gen, gen_list, gen_list,
        save_path=os.path.join(out_dir, "corr_generation.png") if SAVE_FIGS else None)

# 6.3 CDR only
cdr_list = sorted(carbon_sequestration_tech)
mat_cdr = df_mean.loc[cdr_list].T.corr()
heatmap(mat_cdr, cdr_list, cdr_list,
        save_path=os.path.join(out_dir, "corr_cdr.png") if SAVE_FIGS else None)

# 6.4 Generation vs CDR
mat_gen_cdr = pd.DataFrame(index=gen_list, columns=cdr_list, dtype=float)
for g in gen_list:
    for c in cdr_list:
        mat_gen_cdr.at[g, c] = df_mean.loc[g].corr(df_mean.loc[c])
heatmap(mat_gen_cdr, gen_list, cdr_list,
        save_path=os.path.join(out_dir, "corr_gen_vs_cdr.png") if SAVE_FIGS else None)

# 6.5 Aggregated group means
group_means = {name: df_mean.loc[list(codes)].mean(axis=0) for name, codes in GROUPS.items()}
df_groups = pd.DataFrame(group_means, index=years).T
mat_groups = df_groups.T.corr()
heatmap(mat_groups, mat_groups.index, mat_groups.columns,
        save_path=os.path.join(out_dir, "corr_groups.png") if SAVE_FIGS else None)

print("All correlation plots generated in:", out_dir)


def plot_panel(ax, mat, rows, cols):
    m = mat.copy().mask(mat.abs() < c_t)
    if SHOW_ONLY_UPPER and m.shape[0] == m.shape[1]:
        mask_arr = np.tril(np.ones(m.shape), k=-1).astype(bool)
        m = m.mask(mask_arr)
    im = ax.imshow(m, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([sheet_titles.get(c, c) for c in cols], rotation=90)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([sheet_titles.get(r, r) for r in rows])
    return im

# create 2×2 grid
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
axes = axes.flatten()

# plot each panel
im1 = plot_panel(axes[0], mat_gen, gen_list, gen_list)
axes[0].set_title('Generation techs')
im2 = plot_panel(axes[1], mat_cdr, cdr_list, cdr_list)
axes[1].set_title('CDR tehcs')
im3 = plot_panel(axes[2], mat_gen_cdr, gen_list, cdr_list)
axes[2].set_title('Generation vs CDR')
group_labels = list(GROUPS.keys())
im4 = plot_panel(axes[3], mat_groups, group_labels, group_labels)
axes[3].set_title('Group aggregates')

# adjust layout to leave room for colorbar
plt.tight_layout(rect=[0, 0, 0.92, 1])

# single shared colorbar on the right
cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
fig.colorbar(im4, cax=cbar_ax, label='Pearson r')

# optionally save
if SAVE_FIGS:
    combined_path = os.path.join(out_dir, 'corr_2x2_combined.png')
    fig.savefig(combined_path, dpi=300, bbox_inches='tight')

plt.show()
