"""
Fit skewed-normal distributions to NREL ATB cost data and write parameters to Excel.
Used to prepare technology cost parameters for Monte Carlo sampling.
"""
import os
import sys
import pandas as pd
import numpy as np
from scipy.stats import skewnorm
import openpyxl
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import NREL_ATB_RAW, NREL_ATB_PARAMS

file_path = NREL_ATB_RAW
xls = pd.ExcelFile(file_path)
params_file_path = NREL_ATB_PARAMS

# Function to fit a skewed normal distribution
def fit_skewed_normal(mean, p2, p98):
    if mean == p2 == p98:
        print("No variation in data. Setting skew to 0 and std very small.")
        return (0, mean, 1e-6)

    def error_function(params):
        a, loc, scale = params
        calculated_mean = skewnorm.mean(a, loc, scale)
        calculated_p2 = skewnorm.ppf(0.02, a, loc, scale)
        calculated_p98 = skewnorm.ppf(0.98, a, loc, scale)
        return (calculated_mean - mean) ** 2 + (calculated_p2 - p2) ** 2 + (calculated_p98 - p98) ** 2

    initial_guess = [0, mean, max((p98 - p2) / 2, 1)]
    bounds = [(-1000, 1000), (mean - 100, mean + 100), (0.001, 1000)]

    result = minimize(error_function, initial_guess, method='L-BFGS-B', bounds=bounds, options={'gtol': 1e-6, 'ftol': 1e-6})

    if result.success:
        return result.x
    raise Exception("Optimization failed: " + str(result.message))

with pd.ExcelWriter(params_file_path, engine='openpyxl') as writer:
    for sheet_name in xls.sheet_names:
        if sheet_name == 'Categories':
            continue
        print(sheet_name)
        df = pd.read_excel(xls, sheet_name=sheet_name)
        rows_list = []
        for i, row in df.iterrows():
            year = row['Year']
            capex_mean, capex_low, capex_high = row['Capex Mid'], row['Capex Low'], row['Capex High']
            fix_o_m_mean, fix_o_m_low, fix_o_m_high = row['Fixed O&M Mid'], row['Fixed O&M Low'], row['Fixed O&M High']

            capex_params = fit_skewed_normal(capex_mean, capex_low, capex_high)
            fix_o_m_params = fit_skewed_normal(fix_o_m_mean, fix_o_m_low, fix_o_m_high)

            row_dict = {
                'Year': year,
                'Capex_alpha': capex_params[0], 'Capex_loc': capex_params[1], 'Capex_scale': capex_params[2],
                'Fix_O&M_alpha': fix_o_m_params[0], 'Fix_O&M_loc': fix_o_m_params[1], 'Fix_O&M_scale': fix_o_m_params[2]
            }
            if 'Var O&M Mid' in df.columns and not pd.isna(row['Var O&M Mid']):
                var_o_m_params = fit_skewed_normal(row['Var O&M Mid'], row['Var O&M Low'], row['Var O&M High'])
                row_dict.update({'Var_O&M_alpha': var_o_m_params[0], 'Var_O&M_loc': var_o_m_params[1], 'Var_O&M_scale': var_o_m_params[2]})
            else:
                row_dict.update({'Var_O&M_alpha': np.nan, 'Var_O&M_loc': np.nan, 'Var_O&M_scale': np.nan})
            rows_list.append(row_dict)
        pd.DataFrame(rows_list).to_excel(writer, sheet_name=sheet_name, index=False)
