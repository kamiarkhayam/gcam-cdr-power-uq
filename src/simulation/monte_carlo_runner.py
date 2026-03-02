"""
Monte Carlo Simulation Runner
==============================

Parallelized GCAM Monte Carlo framework for uncertainty quantification.

Requirements:
- GCAM v6.0+ installed
- NREL_ATB_GCAM_Techs_Params.xlsx in data/ directory
- GCAM XML configuration files in GCAM repository structure

Outputs:
- Technology deployment .txt files → gcamreader/tests/data/
- Input parameter .txt files → gcamreader/tests/data/
"""

import numpy as np
import os
import subprocess
import shutil
import gcamreader
import multiprocessing
import xml.etree.ElementTree as ET
import scipy.stats as stats
import time
import sys
from scipy.stats import skewnorm
import random
import pandas as pd
import keyboard

# Add parent directories to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import DATA_DIR, NREL_ATB_PARAMS, MC_WORK_PARENT, GCAM_SOURCE_DIR, GCAMREADER_TESTS_DATA

pause_flag = False
np.random.seed(105) #30, 33, 39, 42, 48, 51 is good 45, 35, 60 is bad

def generate_random_walk(value_min_year, min_max_year, max_max_year, min_year, max_year):
    value_max_year = np.random.uniform(min_max_year, max_max_year)
    steps = (max_year - min_year) // 5
    increments = np.abs(np.random.normal(loc=0, scale=(value_max_year - value_min_year) / (steps * 10), size=steps))
    total_increment = np.sum(increments)
    adjusted_increments = increments * ((value_max_year - value_min_year) / total_increment)
    values = [value_min_year]
    for increment in adjusted_increments:
        values.append(values[-1] + increment)
    values[-1] = value_max_year
    years = range(min_year, max_year + 1, 5)
    result = {year: value for year, value in zip(years, values)}
    return result

def generate_s_curve(value_min_year, min_max_year, max_max_year, min_year, max_year):
    L = np.random.uniform(min_max_year, max_max_year)  # Maximum value of the curve
    k = 0.5  # Growth rate, adjust this as needed for the shape of the curve
    t0 = (max_year + min_year) / 2  # Midpoint of the time period

    # Creating a dictionary of years and S-curve values
    sampled_years = range(min_year, max_year + 1, 5)
    result = {year: L / (1 + np.exp(-k * (year - t0))) for year in sampled_years}
    return result


def generate_line(value_min_year, min_max_year, max_max_year, min_year, max_year):
    # Randomly select the maximum year value within the specified range
    value_max_year = np.random.uniform(min_max_year, max_max_year)
    
    # Calculate the rate of increase per year to linearly interpolate between min_year and max_year
    rate_of_increase = (value_max_year - value_min_year) / (max_year - min_year)
    
    # Creating a dictionary of years and linearly interpolated values
    sampled_years = range(min_year, max_year + 1, 5)
    result = {year: value_min_year + rate_of_increase * (year - min_year) for year in sampled_years}
    return result, value_max_year

def linear_trend(start, end, years):
    return np.linspace(start, end, len(years))

def s_curve_trend(start, end, years):
    t = np.linspace(-6, 6, len(years))
    s_curve = (1 / (1 + np.exp(-t)))
    s_curve = (s_curve - s_curve.min()) / (s_curve.max() - s_curve.min())
    return start + s_curve * (end - start)

def decreasing_random_walk(start, end, years):
    # Calculate the total decrease required
    total_decrease = start - end

    # Generate random proportions for the decrease
    proportions = np.random.random(len(years) - 1)
    proportions /= proportions.sum()
    proportions *= total_decrease

    # Ensure each step is a decrease
    decreases = -np.abs(proportions)

    # Create the random walk by cumulatively adding decreases
    random_walk = np.cumsum(decreases)
    random_walk = np.insert(random_walk, 0, 0)  # Start from zero decrement at the start

    # Adjust random walk to start from the 'start' value
    random_walk += start

    # Force last value to exactly match 'end'
    random_walk = np.append(random_walk, end)

    return random_walk


def update_xml_values_constraint(xml_path, output_path, xml_type, min_year, max_year,
                      global_min_year_value, states_min_year_value,
                      global_max_year_min_value, states_max_year_min_value,
                      global_max_year_max_value, states_max_year_max_value, use_median=False):
    
    yearly_values_list = []
    
    if xml_type == 'biomass_constraint':
        # Generate the values for different years
        if not use_median:
            values_dict, value_max_year = generate_line(global_min_year_value, global_max_year_min_value, global_max_year_max_value, min_year, max_year)
        else:
            median = (global_max_year_min_value + global_max_year_max_value) / 2.0
            values_dict, value_max_year = generate_line(global_min_year_value, median, median, min_year, max_year)
        
        # Extend the max_year value till 2100
        last_value = values_dict[max_year]
        for year in range(max_year + 5, 2105, 5):
            values_dict[year] = last_value
        yearly_values_list.extend(values_dict.values())
        
        # Parse the XML
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Update the values in the XML
        for region in root.findall(".//region"):
            for constraint in region.findall(".//constraint"):
                year = int(constraint.get('year'))
                if year in values_dict:
                    constraint.text = str(values_dict[year])
        
        # Write back to a new XML file
        tree.write(output_path)
        
        input_value = value_max_year
        
    elif xml_type == 'rockweathering_capacity':
        # Generate values for global and states
        if not use_median:
            global_values, value_max_year_global = generate_line(global_min_year_value, global_max_year_min_value, global_max_year_max_value, min_year, max_year)
            states_values, value_max_year_state = generate_line(states_min_year_value, states_max_year_min_value, states_max_year_max_value, min_year, max_year)
        else:
            median_global = (global_max_year_min_value + global_max_year_max_value) / 2.0
            median_states = (states_max_year_min_value + states_max_year_max_value) / 2.0
            global_values, value_max_year_global = generate_line(global_min_year_value, median_global, median_global, min_year, max_year)
            states_values, value_max_year_state = generate_line(states_min_year_value, median_states, median_states, min_year, max_year)
        
        # Extend the max_year values till 2100
        last_global_value = global_values[max_year]
        last_states_value = states_values[max_year]
        for year in range(max_year + 5, 2105, 5):
            global_values[year] = last_global_value
            states_values[year] = last_states_value
        
        yearly_values_list.extend(global_values.values())
        yearly_values_list.extend(states_values.values())
        
        # Parse the XML
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Update the values in the XML
        for region in root.findall(".//region"):
            # Determine the market type from XML, assuming it is an attribute of region or another tag within region
            market_type = region.find(".//market").text if region.find(".//market") is not None else "row"
            values_dict = states_values if market_type == "USA" else global_values
            
            for constraint in region.findall(".//constraint"):
                year = int(constraint.get('year'))
                if year in values_dict:
                    constraint.text = str(values_dict[year])
        
        # Write back to a new XML file
        tree.write(output_path)
        
        input_value = [value_max_year_global, value_max_year_state]
        
    
    elif xml_type == 'land_use_pricing':
        # Generate values from 2020 to max_year
        if not use_median:
            values_dict, value_max_year = generate_line(global_min_year_value, global_max_year_min_value, global_max_year_max_value, min_year, max_year)
        else:
            median = (global_max_year_min_value + global_max_year_max_value) / 2.0
            values_dict, value_max_year = generate_line(global_min_year_value, median, median, min_year, max_year)
        
        # Use the 2020 value for years from 1975 to 2020
        value_2020 = values_dict[2020]
        for year in range(1975, 2025, 5):
            values_dict[year] = value_2020
        
        # Extend the max_year value till 2100
        last_value = values_dict[max_year]
        for year in range(max_year + 5, 2105, 5):
            values_dict[year] = last_value
            
        yearly_values_list.extend(values_dict.values())
 
        # Parse the XML
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Update the values in the XML for all regions uniformly
        for region in root.findall(".//region"):
            for price_adjust in region.findall(".//price-adjust[@fillout='1']"):
                year = int(price_adjust.get('year'))
                if year in values_dict:
                    price_adjust.text = str(values_dict[year])
        
        # Write back to a new XML file
        tree.write(output_path)
        
        input_value = value_max_year
        
        
    elif xml_type == 'geological_storage':
        # Generate a single random value that does not change over time
        
        if not use_median:
            constant_value = np.random.uniform(global_max_year_min_value, global_max_year_max_value)
        else:
            median = (global_max_year_min_value + global_max_year_max_value) / 2.0
            constant_value = median
        
        yearly_values_list = constant_value
        
        # Parse the XML
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Update the values in the XML for all regions uniformly
        for region in root.findall(".//region"):
            for constraint in region.findall(".//constraint"):
                constraint.text = str(constant_value)
        
        # Write back to a new XML file
        tree.write(output_path)
        
        input_value = constant_value
        
    return input_value



def write_to_file(data, output_directory, filename):
    output_path = os.path.join(output_directory, filename)
    with open(output_path, 'a') as file:  # Change mode from 'w' to 'a'
        file.write(str(data) + '\n')  # Add newline for each new entry
        file.flush()
    print(f'Data appended to {output_path}')
    

    
def clean_last_input(output_directory, filename):
    # This function needs to remove the last line from the input log file
    file_path = os.path.join(output_directory, filename)
    with open(file_path, 'r+') as file:
        lines = file.readlines()
        file.seek(0)
        file.truncate()
        file.writelines(lines[:-1])
        
def get_generation_by_subsector_year(df, subsector, years):
    filtered_df = df[df['subsector'] == subsector]  # Filter by subsector
    values = []
    for year in years:
        if year in filtered_df['Year'].values:
            # Sum the generation values for the given year
            value = filtered_df[filtered_df['Year'] == year]['value'].sum()
        else:
            value = 0
        values.append(value)
    return values


def get_technology_values(df, technology, years):
    filtered_df = df[df['technology'] == technology]
    values = []
    for year in years:
        if year in filtered_df['Year'].values:
            value = filtered_df[filtered_df['Year'] == year]['value'].values[0] * 3.67
        else:
            value = 0
        values.append(value)
    return values

def get_biomass_values(df, technology, years):
    filtered_df = df[df['subsector.1'] == technology]
    values = []
    for year in years:
        if year in filtered_df['Year'].values:
            value = filtered_df[filtered_df['Year'] == year]['value'].values[0] * 3.67
        else:
            value = 0
        values.append(value)
    return values


def update_dac_ssp1_1(xml_path, output_path, use_median=False):
    # Define the years and their probabilities
    years = [2025, 2030, 2035, 2040]
    probabilities = [0.25, 0.25, 0.25, 0.25]  # Equal probability for each year

    # Randomly select a year based on the defined probabilities
    if not use_median:
        selected_year = random.choices(years, probabilities)[0]
    else:
        selected_year = 2030

    # Read the XML file as a plain text file
    with open(xml_path, 'r') as file:
        lines = file.readlines()
    
    # Update the specific lines
    lines[52] = lines[52].replace('year="2020"', f'year="{selected_year}"')  # Adjust line 53
    lines[54] = lines[54].replace('from-year="2020"', f'from-year="{selected_year}"')  # Adjust line 55

    # Write the updated lines back to a new XML file
    with open(output_path, 'w') as file:
        file.writelines(lines)

    return selected_year

def update_dac_USA_ssp2(xml_path, output_path, dac_ssp1_year):
    # Load the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Iterate through each region
    for region in root.findall('./world/region'):
        # Find all supplysector elements with the name "CO2 removal"
        for supplysector in region.findall("supplysector[@name='CO2 removal']"):
            # Find all share-weight elements and update the second one if year is 2020
            share_weights = supplysector.findall(".//share-weight")
            if len(share_weights) > 1 and 'year' in share_weights[1].attrib and int(share_weights[1].get('year')) == 2020:
                share_weights[1].set('year', str(dac_ssp1_year))
            
            # Find all interpolation-rule elements and update from-year if it is 2020
            interpolation_rules = supplysector.findall(".//interpolation-rule")
            for rule in interpolation_rules:
                if 'from-year' in rule.attrib and int(rule.get('from-year')) == 2020:
                    rule.set('from-year', str(dac_ssp1_year))

    # Save the modified XML to a new file
    tree.write(output_path)



def update_dac_ssp1_2(xml_path, output_path, use_median=False):
    # Define the years and their probabilities
    years = [2025, 2030, 2035, 2040]
    probabilities = [0.25, 0.25, 0.25, 0.25]  # Equal probability for each year

    # Randomly select a year based on the defined probabilities
    if not use_median:
        selected_year = random.choices(years, probabilities)[0]
    else:
        selected_year = 2030

    # Read the XML file as a plain text file
    with open(xml_path, 'r') as file:
        lines = file.readlines()
    
    # Update the specific lines
    lines[90] = lines[90].replace('year="2020"', f'year="{selected_year}"')  # Adjust line 53
    lines[92] = lines[92].replace('from-year="2020"', f'from-year="{selected_year}"')  # Adjust line 55

    # Write the updated lines back to a new XML file
    with open(output_path, 'w') as file:
        file.writelines(lines)

    return selected_year

def update_desal_doc(xml_path, output_path, dac_ssp1_year):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Define the years and set the initial share-weight for each period
    year_2050 = 2050  # Define the year where share-weight should be 1
    selected_year = dac_ssp1_year
    
    # Only specified regions
    target_regions = {"AK", "AL", "CA", "CT", "DE", "FL", "GA", "HI", "LA", "MA",
                      "MD", "ME", "MS", "NC", "NH", "NJ", "NY", "OR", "RI", "SC",
                      "TX", "VA", "WA"}

    # Traverse through each region and update the share-weights
    for region in root.findall(".//region"):
        if region.get('name') in target_regions:
            for subsector in region.findall(".//subsector"):
                for technology in subsector.findall(".//technology"):
                    if technology.get('name') == "direct ocean capture (co-located with desal)":
                        periods = technology.findall(".//period")
                        for period in periods:
                            year = int(period.get('year'))
                            share_weight_element = period.find('.//share-weight')
                            if share_weight_element is not None:
                                if year < selected_year or year == selected_year:
                                    share_weight_element.text = '0'
                                elif year >= year_2050:
                                    share_weight_element.text = '1'
                                else:
                                    # Linear interpolation between selected year and 2050
                                    weight = (year - selected_year) / (year_2050 - selected_year)
                                    share_weight_element.text = str(weight)
    
    tree.write(output_path)
                            

def update_weathering_flatlow(xml_path, output_path, use_median=False):
    # Define the years and their probabilities
    years = [2025, 2030, 2035, 2040]
    probabilities = [0.25, 0.25, 0.25, 0.25]  # Equal probability for each year

    # Randomly select a year based on the defined probabilities
    if not use_median:
        selected_year = random.choices(years, probabilities)[0]
    else:
        selected_year = 2030

    # Read the XML file as a plain text file
    with open(xml_path, 'r') as file:
        lines = file.readlines()
    
    # Update the specific lines
    lines[168] = lines[168].replace('year="2020"', f'year="{selected_year}"')  # Adjust line 53
    lines[172] = lines[172].replace('from-year="2020"', f'from-year="{selected_year}"')  # Adjust line 55

    # Write the updated lines back to a new XML file
    with open(output_path, 'w') as file:
        file.writelines(lines)

    return selected_year


def update_weathering_USA_new(xml_path, output_path, weathering_flatlow_input):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Define the selected year from input
    selected_year = weathering_flatlow_input

    # Iterate through each supplysector with name "CO2 removal"
    for supplysector in root.findall(".//supplysector[@name='CO2 removal']"):
        for subsector in supplysector.findall(".//subsector[@name='rock weathering']"):
            # Update share-weight where year is 2020
            for share_weight in subsector.findall(".//share-weight"):
                if 'year' in share_weight.attrib and int(share_weight.get('year')) == 2020:
                    share_weight.set('year', str(selected_year))
            
            # Update the first interpolation-rule where from-year is 2020
            interpolation_rules = subsector.findall(".//interpolation-rule")
            if interpolation_rules and 'from-year' in interpolation_rules[0].attrib and int(interpolation_rules[0].get('from-year')) == 2020:
                interpolation_rules[0].set('from-year', str(selected_year))

    # Save the modified XML to a new file
    tree.write(output_path)


def update_en_transformation_biochar_USA_f3(xml_path, output_path, use_median=False):
    with open(xml_path, 'r') as file:
        lines = file.readlines()

    year_options = [2025, 2030, 2035, 2040]
    
    if not use_median:
        selected_year = random.choice(year_options)
    else:
        selected_year = 2030


    line_starts = [65, 73, 81, 89, 97, 105]
    years = [2020, 2025, 2030, 2035, 2040, 2045]

    max_line = 9243

    interpolation_line_start = 21  # Start line for interpolation-rule updates
    interpolation_step = 181  # Step for interpolation-rule updates

    # Update interpolation-rule from-year="2020" to selected_year
    line_no = interpolation_line_start
    while line_no <= max_line:
        if 'to-year="2020"' in lines[line_no - 1]:  # Adjust because list index is zero-based
            parts = lines[line_no - 1].split('to-year="2020"')
            lines[line_no - 1] = f'to-year="{selected_year}"'.join(parts)
        line_no += interpolation_step

    # Update share-weights for specified years and lines
    for start, year in zip(line_starts, years):
        line_no = start
        while line_no <= max_line:
            if '<share-weight' in lines[line_no - 1]:  # Check the presence of share-weight tag in the line
                if year < selected_year:
                    new_weight = '0.0'  # Set weight to 0 before and including the selected year
                elif year >= 2050:
                    new_weight = '1.0'  # Set weight to 1 for the year 2050 and beyond
                else:
                    weight = (year - selected_year) / (2050 - selected_year)
                    new_weight = f"{weight:.1f}"  # Interpolate weights between selected year and 2050

                parts = lines[line_no - 1].split('>')
                parts[1] = f"{new_weight}</share-weight"  # Update the weight in the line
                lines[line_no - 1] = '>'.join(parts)

            line_no += interpolation_step  # Move to the next occurrence of the same line in subsequent blocks


    # Write the modified lines back to the output file
    with open(output_path, 'w') as file:
        file.writelines(lines)

    return selected_year


def update_bioliquids(xml_path, output_path, use_median=False):
    # Define the year options for random selection
    year_options = [2025, 2030, 2035, 2040]
    year_end = 2050
    year_max = 2100
    
    # Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # List of technologies to update
    technologies = root.findall(".//location-info/technology")
    
    # Randomly select starting years for each technology
    if not use_median:
        selected_years = {tech.get('name'): random.choice(year_options) for tech in technologies}
    else:
        selected_years = {tech.get('name'): 2030 for tech in technologies}
    
    for tech in technologies:
        tech_name = tech.get('name')
        start_year = selected_years[tech_name]
        periods = tech.findall('.//period')
        
        # Update share weights
        for period in periods:
            year = int(period.get('year'))
            share_weight_elem = period.find('.//share-weight')
            
            if year < start_year:
                share_weight_elem.text = '0'
            elif year_end <= year <= year_max:
                share_weight_elem.text = '1'
            else:
                share_weight = (year - start_year) / (year_end - start_year)
                share_weight_elem.text = f"{share_weight:.2f}"
    
    # Write the updated XML to a new file
    tree.write(output_path)

    # Return the selected starting years for each technology
    return selected_years



def update_elec_segments_water_USA(xml_path, output_path, use_median=False):
    # Define the year options for random selection
    year_options = [2025, 2030, 2035, 2040]
    year_end = 2050
    year_max = 2100

    # Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # List of subsectors to update, grouped by technology type
    igcc_subsectors = [
        "biomass_base_IGCC_CCS", 
        "biomass_int_IGCC_CCS"
    ]
    conv_subsectors = [
        "biomass_base_conv_CCS", 
        "biomass_int_conv_CCS"
    ]

    # Randomly select starting years for each technology group
    if not use_median:
        igcc_year = random.choice(year_options)
        conv_year = random.choice(year_options)
    else:
        igcc_year = 2030
        conv_year = 2030

    # Process each technology type with its respective start year
    for subsector in igcc_subsectors + conv_subsectors:
        start_year = igcc_year if subsector in igcc_subsectors else conv_year
        # Find all subsector elements with the given name
        subsector_elems = root.findall(f".//subsector[@name='{subsector}']")
        
        for subsector_elem in subsector_elems:
            # Update the share weights directly under subsector
            for share_weight in subsector_elem.findall("share-weight"):
                if share_weight.get('year'):
                    year = int(share_weight.get('year'))
                    if year < start_year:
                        share_weight.text = '0'
                    elif year_end <= year <= year_max:
                        share_weight.text = '1'
                    else:
                        share_weight_value = (year - start_year) / (year_end - start_year)
                        share_weight.text = f"{share_weight_value:.2f}"
            
            # Update the share weights within the stub-technology periods
            for stub_technology in subsector_elem.findall("stub-technology"):
                # Remove existing interpolation-rule for share-weight
                for interp_rule in stub_technology.findall("interpolation-rule"):
                    if interp_rule.get('apply-to') == 'share-weight':
                        stub_technology.remove(interp_rule)

                for period in stub_technology.findall("period"):
                    year = int(period.get('year'))
                    # Determine the share weight value based on the year
                    if year < start_year:
                        share_weight_value = '0'
                    elif year_end <= year <= year_max:
                        share_weight_value = '1'
                    else:
                        share_weight_value = (year - start_year) / (year_end - start_year)
                        share_weight_value = f"{share_weight_value:.2f}"

                    # Check if a share-weight element exists
                    share_weight_elem = period.find("share-weight")
                    if share_weight_elem is not None:
                        # Update existing share-weight element
                        share_weight_elem.text = share_weight_value
                    else:
                        # Create a new share-weight element
                        new_share_weight_elem = ET.Element('share-weight')
                        new_share_weight_elem.text = share_weight_value
                        # Insert the new share-weight element after the last minicam-energy-input
                        minicam_inputs = period.findall('minicam-energy-input')
                        children = list(period)
                        if minicam_inputs:
                            # Find the index of the last minicam-energy-input
                            last_minicam_input = minicam_inputs[-1]
                            last_index = children.index(last_minicam_input)
                            # Insert after the last minicam-energy-input element
                            period.insert(last_index + 1, new_share_weight_elem)
                        else:
                            # Insert at the beginning if no minicam-energy-input elements are present
                            period.insert(0, new_share_weight_elem)

    # Write the updated XML to a new file with proper encoding and declaration
    tree.write(output_path, encoding='UTF-8', xml_declaration=True)

    # Return the selected years for each technology group
    return {'IGCC Start Year': igcc_year, 'Conv Start Year': conv_year}



def update_net_zero_constraints(xml_path, output_path, use_median=False):
    # Define the years and fixed start values
    years = [2025, 2030, 2035, 2040, 2045, 2050]
    start_1, start_2 = 1168, 8732

    # Draw one random ratio in [0, 0.8]
    ratio = random.uniform(0, 0.8)
    if use_median:
        ratio = 0.4

    # Compute end values as that ratio of each start
    end_1 = ratio * start_1
    end_2 = ratio * start_2

    # Pick trend function
    if use_median:
        trend_func = linear_trend
    else:
        trend_type = random.choice(['linear', 's_curve', 'random_walk'])
        if trend_type == 'linear':
            trend_func = linear_trend
        elif trend_type == 's_curve':
            trend_func = s_curve_trend
        else:
            trend_func = decreasing_random_walk

    # Generate trajectories
    values_1 = trend_func(start_1, end_1, years)
    values_2 = trend_func(start_2, end_2, years)

    # Parse and update XML
    tree = ET.parse(xml_path)
    root = tree.getroot()

    for i in range(len(years) - 1):
        root.findall(".//region[@name='USA']//constraint")[i].text = f"{values_1[i]:.2f}"
        root.findall(".//region[@name='Africa_Eastern']//constraint")[i].text = f"{values_2[i]:.2f}"

    tree.write(output_path)

    # return just the one random ratio
    return ratio



def update_dac_ssp1_costs(xml_path, output_path, use_median=False):
    # Define the target sector and subsector
    sector_name = "CO2 removal"
    subsector_name = "dac"
    technologies = ["direct ocean capture (stand-alone)", "hightemp DAC elec", "hightemp DAC NG", "lowtemp DAC heatpump"]
    years = [2025, 2030, 2035, 2040, 2045, 2050]
    
    # Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    coefficients = {}
    
    # Loop through each technology
    for tech_name in technologies:
        # Find the target technology
        xpath = f".//location-info[@sector-name='{sector_name}'][@subsector-name='{subsector_name}']/technology[@name='{tech_name}']"
        target_technology = root.find(xpath)
        
        if target_technology is None:
            raise ValueError(f"Technology '{tech_name}' not found in '{subsector_name}' subsector under '{sector_name}' sector.")
        
        # Generate a random percentile and calculate the coefficient from the normal distribution
        percentile = random.uniform(0, 1)
        coefficient = stats.norm.ppf(percentile, loc=1, scale=0.25) if not use_median else 1.0
        coefficients[tech_name] = coefficient
        
        # Update the input costs based on the calculated coefficient
        for period in target_technology.findall("period"):
            year = int(period.get("year"))
            if year in years:
                cost_elem = period.find(".//minicam-non-energy-input/input-cost")
                if cost_elem is not None:
                    original_cost = float(cost_elem.text)
                    new_cost = original_cost * coefficient
                    cost_elem.text = f"{new_cost:.3f}"
    
    # Write the updated XML to a new file
    tree.write(output_path)
    
    # Return the coefficients used for each technology
    return coefficients


def update_desal_doc_costs(xml_path, output_path, use_median=False):
    # Define the years to update
    years = [2025, 2030, 2035, 2040, 2045, 2050]
    
    # Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Find the first instance of "carbon capture" to determine the initial cost
    first_instance = root.find(".//minicam-non-energy-input[@name='carbon capture']/input-cost")
    if first_instance is None:
        raise ValueError("No initial cost found for 'carbon capture'.")
    
    initial_cost = float(first_instance.text)
    
    # Generate a random percentile and calculate the coefficient using the inverse CDF of the normal distribution
    percentile = random.uniform(0, 1)
    coefficient = stats.norm.ppf(percentile, loc=1, scale=0.25) if not use_median else 1.0
    
    # Update the input costs based on the calculated coefficient across all specified periods and instances
    for period in root.findall(".//period"):
        year = int(period.get("year"))
        if year in years:
            for minicam_input in period.findall(".//minicam-non-energy-input[@name='carbon capture']"):
                cost_elem = minicam_input.find("input-cost")
                if cost_elem is not None:
                    new_cost = float(cost_elem.text) * coefficient
                    cost_elem.text = f"{new_cost:.3f}"
    
    # Write the updated XML to a new file
    tree.write(output_path)
    
    # Return the coefficient used
    return coefficient


def update_weathering_flatlow_costs(xml_path, output_path, use_median=False):
    # Define the years to update
    years = [2025, 2030, 2035, 2040, 2045, 2050]
    
    # Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Find the first instance of "non-energy" input cost for rock weathering
    first_instance = root.find(".//location-info[@sector-name='CO2 removal'][@subsector-name='rock weathering']//technology[@name='rock weathering']//period//minicam-non-energy-input[@name='non-energy']/input-cost")
    if first_instance is None:
        raise ValueError("No initial cost found for 'non-energy' in rock weathering.")
    
    initial_cost = float(first_instance.text)
    
    # Generate a random percentile and calculate the coefficient
    percentile = random.uniform(0, 1)
    coefficient = stats.norm.ppf(percentile, loc=1, scale=0.25) if not use_median else 1.0
    
    # Update the input costs based on the calculated coefficient for specified years
    for period in root.findall(".//location-info[@sector-name='CO2 removal'][@subsector-name='rock weathering']//technology[@name='rock weathering']//period"):
        year = int(period.get("year"))
        if year in years:
            cost_elem = period.find(".//minicam-non-energy-input[@name='non-energy']/input-cost")
            if cost_elem is not None:
                new_cost = float(cost_elem.text) * coefficient
                cost_elem.text = f"{new_cost:.3f}"
    
    # Write the updated XML to a new file
    tree.write(output_path)
    
    # Return the coefficient used
    return coefficient


def update_en_transformation_biochar_costs(xml_path, output_path, use_median=False):
    # Define the years to update
    years = [2025, 2030, 2035, 2040, 2045, 2050]
    
    # Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Find the first instance of "non-energy" input cost for slow pyrolysis biochar
    first_instance = root.find(".//location-info[@sector-name='biochar'][@subsector-name='biochar']//technology[@name='slow pyrolysis biochar']//period//minicam-non-energy-input[@name='non-energy']/input-cost")
    if first_instance is None:
        raise ValueError("No initial cost found for 'non-energy' in slow pyrolysis biochar.")
    
    initial_cost = float(first_instance.text)
    
    # Generate a random percentile and calculate the coefficient
    percentile = random.uniform(0, 1)
    coefficient = stats.norm.ppf(percentile, loc=1, scale=0.25) if not use_median else 1.0
    
    # Update the input costs based on the calculated coefficient for specified years
    for period in root.findall(".//location-info[@sector-name='biochar'][@subsector-name='biochar']//technology[@name='slow pyrolysis biochar']//period"):
        year = int(period.get("year"))
        if year in years:
            cost_elem = period.find(".//minicam-non-energy-input[@name='non-energy']/input-cost")
            if cost_elem is not None:
                new_cost = float(cost_elem.text) * coefficient
                cost_elem.text = f"{new_cost:.3f}"
    
    # Write the updated XML to a new file
    tree.write(output_path)
    
    # Return the coefficient used
    return coefficient


def update_elec_segments_water_USA_costs(xml_path, output_path, use_median=False):
    # Define the sectors and subsectors to update
    sectors_subsectors = [
        ("base load generation", "biomass_base_conv_CCS"),
        ("base load generation", "biomass_base_IGCC_CCS"),
        ("intermediate generation", "biomass_int_conv_CCS"),
        ("intermediate generation", "biomass_int_IGCC_CCS")
    ]
    
    # Define the years to update
    years = [2025, 2030, 2035, 2040, 2045, 2050]
    
    # Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    coefficients = {}

    # Iterate through each sector and subsector
    for sector_name, subsector_name in sectors_subsectors:
        # Generate random coefficients for capital, fixed OM, and variable OM
        capital_coeff = stats.norm.ppf(random.uniform(0, 1), loc=1, scale=0.25) if not use_median else 1.0
        fixed_om_coeff = stats.norm.ppf(random.uniform(0, 1), loc=1, scale=0.25) if not use_median else 1.0
        var_om_coeff = stats.norm.ppf(random.uniform(0, 1), loc=1, scale=0.25) if not use_median else 1.0
        
        # Store coefficients in the dictionary
        coefficients[(sector_name, subsector_name)] = {
            'capital': capital_coeff,
            'fixed_om': fixed_om_coeff,
            'var_om': var_om_coeff
        }

        xpath_base = f".//location-info[@sector-name='{sector_name}'][@subsector-name='{subsector_name}']//technology"
        technologies = root.findall(xpath_base)

        for technology in technologies:
            tech_name = technology.get("name")

            # Update the costs based on the calculated coefficient for specified years
            for period in technology.findall("period"):
                year = int(period.get("year"))
                if year in years:
                    # Update capital cost
                    for capital in period.findall(".//input-capital"):
                        capital_cost = capital.find("capital-overnight")
                        if capital_cost is not None:
                            original_capital = float(capital_cost.text)
                            new_capital = original_capital * capital_coeff
                            capital_cost.text = f"{new_capital:.2f}"
                    
                    # Update fixed OM cost
                    fixed_om = period.find(".//input-OM-fixed/OM-fixed")
                    if fixed_om is not None:
                        original_fixed_om = float(fixed_om.text)
                        new_fixed_om = original_fixed_om * fixed_om_coeff
                        fixed_om.text = f"{new_fixed_om:.2f}"
                    
                    # Update variable OM cost
                    var_om = period.find(".//input-OM-var/OM-var")
                    if var_om is not None:
                        original_var_om = float(var_om.text)
                        new_var_om = original_var_om * var_om_coeff
                        var_om.text = f"{new_var_om:.2f}"
    
    # Write the updated XML to a new file
    tree.write(output_path)
    
    # Return the coefficients used for each sector-subsector pair
    return coefficients


def update_en_transformation_costs(xml_path, output_path, use_median=False):
    # Define the technologies to update
    technology_names = [
        "FT biofuels CCS level 1",
        "FT biofuels CCS level 2",
        "cellulosic ethanol CCS level 1",
        "cellulosic ethanol CCS level 2"
    ]
    
    # Define the years to update
    years = [2025, 2030, 2035, 2040, 2045, 2050]

    # Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Generate random coefficients
    coefficients = {name: stats.norm.ppf(random.uniform(0, 1), loc=1, scale=0.25) if not use_median else 1.0 for name in technology_names}

    # Navigate to the global technology database in the XML
    global_tech_db = root.findall('.//technology')
    
    # Iterate over each technology and update input costs for specified years
    for technology in global_tech_db:
        tech_name = technology.get('name')
        if tech_name in technology_names:
            for period in technology.findall(".//period"):
                year = int(period.get("year"))
                if year in years:
                    # Update input-cost if the year matches
                    non_energy_input = period.find(".//minicam-non-energy-input")
                    if non_energy_input is not None:
                        input_cost = non_energy_input.find("input-cost")
                        if input_cost is not None:
                            original_cost = float(input_cost.text)
                            new_cost = original_cost * coefficients[tech_name]
                            input_cost.text = f"{new_cost:.2f}"

    # Write the updated XML to a new file
    tree.write(output_path)
    
    # Return the coefficients used for each technology
    return coefficients

def update_other_technology_costs(xml_path, params_excel_path, output_path, use_median=False):
    # CPI values - Source: https://www.minneapolisfed.org/about-us/monetary-policy/inflation-calculator/consumer-price-index-1913-
    cpi_2021 = 271.0
    cpi_1975 = 53.8
    cpi_ratio = cpi_1975 / cpi_2021  # Calculate the ratio to convert 2021$ to 1975$

    
    # Hardcoded mapping from XML technology names to Excel sheet names
    tech_to_sheet = {
        "coal (IGCC CCS) (dry cooling)": "Coal-IGCC", #done
        "coal (IGCC CCS) (recirculating)": "Coal-IGCC", #done
        "coal (IGCC CCS) (seawater)": "Coal-IGCC", #done
        "coal (conv pul) (once through)": "Coal-new", #done
        "coal (conv pul) (recirculating)": "Coal-new", #done
        "coal (conv pul CCS) (dry cooling)": "Coal-99%-CCS", #done
        "coal (conv pul CCS) (recirculating)": "Coal-95%-CCS", #done
        "coal (conv pul CCS) (seawater)": "Coal-95%-CCS", #done
        "gas (CC) (dry cooling)": "NG Combined Cycle (F-Frame)", #done
        "gas (CC CCS) (dry cooling)": "NG Combined Cycle (F-Frame) 95%", #done
        "PV_base_storage": "Utility-Scale PV-Plus-Battery", #done
        "wind_base": "Land-based Wind",
        "wind_base_offshore": "Offshore wind",
        "wind_base_storage": "Utility-Scale Battery Storage", #done
        "rooftop_pv": "Residential PV",
        "PV_int": "Commercial PV",
        "gas (steam/CT) (cooling pond)": "NG Combustion Turbine (F-Frame)", #done
        "gas (steam/CT) (dry cooling)": "NG Combustion Turbine (F-Frame)", #done
        "gas (steam/CT) (once through)": "NG Combustion Turbine (F-Frame)", #done
        "gas (steam/CT) (recirculating)": "NG Combustion Turbine (F-Frame)", #done
        "gas (steam/CT) (seawater)": "NG Combustion Turbine (F-Frame)", #done
        "PV_peak": "Utility-Scale PV-Plus-Battery", #intermittent-technology name
        "PV_subpeak": "Commercial PV",
        "gas (CC) (recirculating)": "NG Combined Cycle (F-Frame)", #done
        "gas (CC CCS) (recirculating)": "NG Combined Cycle (F-Frame) 95%", #done
        "CSP_base_storage": "Concentrating Solar", #done
        "CSP_int (dry_hybrid)": "Concentrating Solar",
        "CSP_int (recirculating)": "Concentrating Solar",
        "wind_int": "Distributed Wind",
        "CSP_peak (dry_hybrid)": "Concentrating Solar",
        "CSP_peak (recirculating)": "Concentrating Solar",
        "CSP_subpeak (dry_hybrid)": "Concentrating Solar",
        "CSP_subpeak (recirculating)": "Concentrating Solar",
        "wind_subpeak": "Distributed Wind",
        "gas (CC) (once through)": "NG Combined Cycle (F-Frame)", #done
        "gas (CC) (seawater)": "NG Combined Cycle (F-Frame)", #done
        "gas (CC CCS) (seawater)": "NG Combined Cycle (F-Frame) 95%", #done
        "coal (conv pul) (dry cooling)": "Coal-new", #done
        "Gen_II_LWR (once through)": "Nuclear AP1000", #done
        "Gen_II_LWR (recirculating)": "Nuclear AP1000", #done
        "Gen_III (recirculating)": "Nuclear AP1000", #done
        "Gen_II_LWR (seawater)": "Nuclear AP1000", #done
        "Gen_III (seawater)": "Nuclear AP1000", #done
        "Gen_II_LWR (cooling pond)": "Nuclear AP1000", #done
        "Gen_III (cooling pond)": "Nuclear AP1000" #done
    }

    years_to_update = [2025, 2030, 2035, 2040, 2045, 2050]

    # Load parameters from Excel
    params_xls = pd.ExcelFile(params_excel_path)
    random_values = {}
    precomputed_values = {}

    for sheet_name in params_xls.sheet_names:
        df_params = pd.read_excel(params_xls, sheet_name=sheet_name)
        # Store random uniform values for each cost type
        random_values[sheet_name] = {
            'capex_u': random.uniform(0, 1) if not use_median else 0.5,
            'fixed_om_u': random.uniform(0, 1) if not use_median else 0.5,
            'var_om_u': random.uniform(0, 1) if not use_median else 0.5
            }


        for year in years_to_update:
            year_params = df_params[df_params['Year'] == year]
            if year_params.empty:
                continue
            
            # Generate values using the same uniform value across all years for each cost type
            capex = skewnorm.ppf(random_values[sheet_name]['capex_u'], *year_params.iloc[0][['Capex_alpha', 'Capex_loc', 'Capex_scale']])
            fixed_om = skewnorm.ppf(random_values[sheet_name]['fixed_om_u'], *year_params.iloc[0][['Fix_O&M_alpha', 'Fix_O&M_loc', 'Fix_O&M_scale']])
            
            # Handle missing Var O&M values
            if pd.isna(year_params.iloc[0]['Var_O&M_alpha']):
                var_om = 0
            else:
                var_om = skewnorm.ppf(random_values[sheet_name]['var_om_u'], *year_params.iloc[0][['Var_O&M_alpha', 'Var_O&M_loc', 'Var_O&M_scale']])
            
            # Adjust for CPI
            precomputed_values[(sheet_name, year)] = (capex * cpi_ratio, fixed_om * cpi_ratio, var_om * cpi_ratio)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    for location_info in root.find(".//global-technology-database").findall("location-info"):
        for element in location_info:
            if element.tag in ["technology", "intermittent-technology"]:
                tech_name = element.get("name")
                sheet_name = tech_to_sheet.get(tech_name)
                if not sheet_name:
                    continue
                
            for period in element.findall("period"):
                year = int(period.get("year"))
                if year in years_to_update:
                    values = precomputed_values.get((sheet_name, year))
                    if values is None:
                        continue

                    capex, fixed_om, var_om = values

                    capital_node = period.find(".//input-capital[@name='capital']/capital-overnight") 
                    if capital_node is not None and capital_node.text is not None:
                        capital_node.text = str(capex)

                    fixed_om_node = period.find(".//input-OM-fixed[@name='OM-fixed']/OM-fixed")
                    if fixed_om_node is not None and fixed_om_node.text is not None:
                        fixed_om_node.text = str(fixed_om)

                    var_om_node = period.find(".//input-OM-var[@name='OM-var']/OM-var")
                    if var_om_node is not None and var_om_node.text is not None:
                        var_om_node.text = str(var_om)

    tree.write(output_path)
    return random_values


# Function to check for pause input
def check_for_pause():
    global pause_flag
    if keyboard.is_pressed('p'):  # Check if 'p' is pressed
        pause_flag = True
        print("\nProcess paused. Press 'r' to resume...")
        while True:
            # Wait until 'r' is pressed to resume
            if keyboard.is_pressed('r'):
                pause_flag = False
                print("Resuming process...")
                break
            time.sleep(0.1)  # Small sleep to prevent busy waiting
            
            
# =============================================================================
# Main
# =============================================================================

    
def worker(worker_id, num_samples, parent_path, base_repo_path, dbpath, dbfile, initial_directory):
    # Create a copy of the GCAM repository for this worker

    worker_repo_path = parent_path + f'/MC_Repos_net_zero_Median/GCAM_repo_{worker_id}'
    print('Making the extra repos.')
    shutil.copytree(base_repo_path, worker_repo_path)

    # Adjust paths to use the worker-specific repository
    xml_path_tech_constraint = os.path.join(worker_repo_path, 'input', 'gcam_addons', 'policy')
    xml_path_share_weight = os.path.join(worker_repo_path, 'input', 'gcamdata', 'xml')
    bat_file_path = worker_repo_path + '/exe'
    output_directory = os.path.join(parent_path, 'MC_Results_net_zero_Median')
    dbfile = dbfile + f'_{worker_id}'
    # Ensure the output directory exists
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
        
    log_file_path = os.path.join(output_directory, f"log_file_worker_{worker_id}.txt")
    log_file = open(log_file_path, 'a', encoding='utf-8')
    
    # Redirect stdout and stderr to the worker-specific log file
    sys.stdout = log_file
    sys.stderr = log_file
        
    gas_generations = []
    biomass_generations = []
    coal_generations = []
    hydro_generations = []
    nuclear_generations = []
    refined_liquids_generations = []
    rooftop_pv_generations = []
    solar_generations = []
    wind_generations = []
    
    direct_ocean_captures = []
    direct_ocean_captures_colocated = []
    hightemp_dac_NGs = []
    hightemp_dac_elecs = []
    lowtemp_DAC_heatpumps = []
    rock_weatherings = []
    biomass_H_CCSs = []
    slow_pyrolysis_biochars = []
    FT_biofuels_CCS_level1s =[]
    FT_biofuels_CCS_level2s = []
    cellulosic_ethanol_CCS_level1s = []
    cellulosic_ethanol_CCS_level2s = []
    
    biomass_base_IGCC_CCSs = []
    biomass_base_conv_CCSs = []
    biomass_int_IGCC_CCSs = []
    biomass_int_conv_CCSs = []
    
    biomass_inputs = []
    rockweathering_inputs = []
    land_carbon_inputs = []
    co2_storage_inputs = []
    
    dac_ssp1_input1s = []
    #dac_USA_ssp2_inputs = []
    dac_ssp1_input2s = []
    #desal_doc_inputs = []
    weathering_flatlow_inputs = []
    #weathering_USA_new_inputs = []
    en_transformation_biochar_USA_f3w_inputs = []
    biofuel_CCS2_inputs = []
    biofuel_CCS1_inputs = []
    cell_ethanol_CCS2_inputs = []
    cell_ethanol_CCS1_inputs = []
    biomass_H2_CCS_inputs = []
    biomass_conv_inputs = []
    biomass_igcc_inputs = []
    
    net_zero_end_value_inputs = []
    
    dac_cost_coeff_stand_alone = []
    dac_cost_coeff_high_elec = []
    dac_cost_coeff_high_ng = []
    dac_cost_coeff_low_heat = []
    doc_cost_coefficients = []
    erw_cost_coefficients = []
    biochar_cost_coefficients = []
    biomass_cost_coeff_base_igcc_capital = []
    biomass_cost_coeff_base_igcc_fix = []
    biomass_cost_coeff_base_igcc_var = []
    biomass_cost_coeff_base_conv_capital = []
    biomass_cost_coeff_base_conv_fix = []
    biomass_cost_coeff_base_conv_var = []
    biomass_cost_coeff_int_igcc_capital = []
    biomass_cost_coeff_int_igcc_fix = []
    biomass_cost_coeff_int_igcc_var = []
    biomass_cost_coeff_int_conv_capital = []
    biomass_cost_coeff_int_conv_fix = []
    biomass_cost_coeff_int_conv_var = []
    bioliquid_cost_coeff_biofuel_ccs1 = []
    bioliquid_cost_coeff_biofuel_ccs2 = []
    bioliquid_cost_coeff_cell_eth_ccs1 = []
    bioliquid_cost_coeff_cell_eth_ccs2 = []
    
    coal_new_cap_percentiles = []
    coal_new_fix_percentiles = []
    coal_new_var_percentiles = []
    coal_99_percentiles_ccs_cap_percentiles = []
    coal_99_percentiles_ccs_fix_percentiles = []
    coal_99_percentiles_ccs_var_percentiles = []
    coal_95_percentiles_ccs_cap_percentiles = []
    coal_95_percentiles_ccs_fix_percentiles = []
    coal_95_percentiles_ccs_var_percentiles = []
    ng_combined_cycle_f_frame_cap_percentiles = []
    ng_combined_cycle_f_frame_fix_percentiles = []
    ng_combined_cycle_f_frame_var_percentiles = []
    ng_combined_cycle_f_frame_95_percentiles_ccs_cap_percentiles = []
    ng_combined_cycle_f_frame_95_percentiles_ccs_fix_percentiles = []
    ng_combined_cycle_f_frame_95_percentiles_ccs_var_percentiles = []
    utility_scale_pv_plus_battery_cap_percentiles = []
    utility_scale_pv_plus_battery_fix_percentiles = []
    land_based_wind_cap_percentiles = []
    land_based_wind_fix_percentiles = []
    offshore_wind_cap_percentiles = []
    offshore_wind_fix_percentiles = []
    utility_scale_battery_storage_cap_percentiles = []
    utility_scale_battery_storage_fix_percentiles = []
    residential_pv_cap_percentiles = []
    residential_pv_fix_percentiles = []
    commercial_pv_cap_percentiles = []
    commercial_pv_fix_percentiles = []
    concentrating_solar_cap_percentiles = []
    concentrating_solar_fix_percentiles = []
    concentrating_solar_var_percentiles = []
    distributed_wind_cap_percentiles = []
    nuclear_ap1000_cap_percentiles = []    

    
    for i in range(num_samples):
        
        check_for_pause()
        print(f'**********************Worker {worker_id} has started sample {i + 1}.**************************************')
        sys.stdout.flush()

        success = False
        while not success:
            try:
                
                ################
                # Tech Constraints
                ################
                # Biomass resources availability
                biomass_input = update_xml_values_constraint(
                    xml_path=os.path.join(xml_path_tech_constraint, 'bio_ceiling_half_ref2100_from31_USA - Copy.xml'),
                    output_path=os.path.join(xml_path_tech_constraint,'bio_ceiling_half_ref2100_from31_USA - Copy.xml'),
                    xml_type='biomass_constraint',
                    min_year=2025,
                    max_year=2050,
                    global_min_year_value=31.1517,
                    states_min_year_value=None,
                    global_max_year_min_value=61.1517,
                    states_max_year_min_value=None,
                    global_max_year_max_value=81.615,
                    states_max_year_max_value=None, use_median=True
                )
                biomass_inputs.append(biomass_input)
        
                # Rockweathering CO2 removal
                rockweathering_input = update_xml_values_constraint(
                    xml_path=os.path.join(xml_path_tech_constraint,'EW_ceiling_USA_row - Copy.xml'),
                    output_path=os.path.join(xml_path_tech_constraint,'EW_ceiling_USA_row - Copy.xml'),
                    xml_type='rockweathering_capacity',
                    min_year=2025,
                    max_year=2050,
                    global_min_year_value=9.5777,
                    states_min_year_value=0.022,
                    global_max_year_min_value=100.5777,
                    states_max_year_min_value=0.022,
                    global_max_year_max_value=563.230,
                    states_max_year_max_value=25, use_median=True
                )
                rockweathering_inputs.append(rockweathering_input)
        
                # Land Carbon Pricing Fraction
                land_carbon_input = update_xml_values_constraint(
                    xml_path=os.path.join(xml_path_tech_constraint,'luc_usa_global_med - Copy.xml'),
                    output_path=os.path.join(xml_path_tech_constraint,'luc_usa_global_med - Copy.xml'),
                    xml_type='land_use_pricing',
                    min_year=2020,
                    max_year=2050,
                    global_min_year_value=0,
                    states_min_year_value=None,
                    global_max_year_min_value=0.8,
                    states_max_year_min_value=None,
                    global_max_year_max_value=1,
                    states_max_year_max_value=None, use_median=True
                )
                land_carbon_inputs.append(land_carbon_input)
        
                # Geological CO2 Storage
                co2_storage_input = update_xml_values_constraint(
                    xml_path=os.path.join(xml_path_tech_constraint,'CCS_ceiling_200MtCO2_USA - Copy.xml'),
                    output_path=os.path.join(xml_path_tech_constraint,'CCS_ceiling_200MtCO2_USA - Copy.xml'),
                    xml_type='geological_storage',
                    min_year=None,
                    max_year=None,
                    global_min_year_value=None,
                    states_min_year_value=None,
                    global_max_year_min_value=815.545, 
                    states_max_year_min_value=None,
                    global_max_year_max_value=8155.45, 
                    states_max_year_max_value=None, use_median=True
                )
                co2_storage_inputs.append(co2_storage_input)
                

                ################
                # Share Weights
                ################
                dac_ssp1_input1 = update_dac_ssp1_1(
                    xml_path=os.path.join(xml_path_share_weight,'dac_ssp1.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'dac_ssp1 - Copy.xml'), use_median=True)
                dac_ssp1_input1s.append(dac_ssp1_input1)
                
                update_dac_USA_ssp2(
                    xml_path=os.path.join(xml_path_share_weight,'dac_USA_ssp2.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'dac_USA_ssp2 - Copy.xml'), 
                    dac_ssp1_year=dac_ssp1_input1)
                #dac_USA_ssp2_inputs.append(dac_USA_ssp2_input)
                
                dac_ssp1_input2 = update_dac_ssp1_2(
                    xml_path=os.path.join(xml_path_share_weight,'dac_ssp1 - Copy.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'dac_ssp1 - Copy.xml'), use_median=True)
                dac_ssp1_input2s.append(dac_ssp1_input2)
                
                update_desal_doc(
                    xml_path=os.path.join(xml_path_share_weight,'desal_doc.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'desal_doc - Copy.xml'),
                    dac_ssp1_year=dac_ssp1_input2)
                #desal_doc_inputs.append(desal_doc_input)
                
                weathering_flatlow_input = update_weathering_flatlow(
                    xml_path=os.path.join(xml_path_share_weight,'Weathering_FlatLow.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'Weathering_FlatLow - Copy.xml'), use_median=True)
                weathering_flatlow_inputs.append(weathering_flatlow_input)
                
                update_weathering_USA_new(
                    xml_path=os.path.join(xml_path_share_weight,'weathering_USA_new.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'weathering_USA_new - Copy.xml'),
                    weathering_flatlow_input=weathering_flatlow_input)
                #weathering_USA_new_inputs.append(weathering_USA_new_input)
                 
                en_transformation_biochar_USA_f3_input = update_en_transformation_biochar_USA_f3(
                    xml_path=os.path.join(xml_path_share_weight,'en_transformation_biochar_USA_F3.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'en_transformation_biochar_USA_F3 - Copy.xml'), use_median=True)
                en_transformation_biochar_USA_f3w_inputs.append(en_transformation_biochar_USA_f3_input)
                
                bioliquids_input_dict = update_bioliquids(
                    xml_path=os.path.join(xml_path_share_weight,'bioliquids.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'bioliquids - Copy.xml'), use_median=True)
                biofuel_CCS2_inputs.append(bioliquids_input_dict['FT biofuels CCS level 2'])
                biofuel_CCS1_inputs.append(bioliquids_input_dict['FT biofuels CCS level 1'])
                cell_ethanol_CCS2_inputs.append(bioliquids_input_dict['cellulosic ethanol CCS level 2'])
                cell_ethanol_CCS1_inputs.append(bioliquids_input_dict['cellulosic ethanol CCS level 1'])
                biomass_H2_CCS_inputs.append(bioliquids_input_dict['biomass to H2 CCS'])

                biomass_input_dict = update_elec_segments_water_USA(
                    xml_path=os.path.join(xml_path_share_weight,'elec_segments_water_USA.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'elec_segments_water_USA - Copy.xml'), use_median=True)
                biomass_igcc_inputs.append(biomass_input_dict['IGCC Start Year'])
                biomass_conv_inputs.append(biomass_input_dict['Conv Start Year'])
                
                

                ################
                # Net_Zero Constraint
                ################
                net_zero_end_value = update_net_zero_constraints(
                    xml_path=os.path.join(xml_path_tech_constraint,'net_zero_usa_2d.xml'), 
                    output_path=os.path.join(xml_path_tech_constraint,'net_zero_usa_2d - Copy.xml'), use_median=True)
                net_zero_end_value_inputs.append(net_zero_end_value)
                
                
                ################
                # Tech expenses
                ################
                dac_cost_coefficients = update_dac_ssp1_costs(
                    xml_path=os.path.join(xml_path_share_weight,'dac_ssp1 - Copy.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'dac_ssp1 - Copy.xml'), use_median=True)
                dac_cost_coeff_stand_alone.append(dac_cost_coefficients["direct ocean capture (stand-alone)"])
                dac_cost_coeff_high_elec.append(dac_cost_coefficients["hightemp DAC elec"])
                dac_cost_coeff_high_ng.append(dac_cost_coefficients["hightemp DAC NG"])
                dac_cost_coeff_low_heat.append(dac_cost_coefficients["lowtemp DAC heatpump"])
                
                doc_cost_coefficient = update_desal_doc_costs(
                    xml_path=os.path.join(xml_path_share_weight,'desal_doc - Copy.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'desal_doc - Copy.xml'), use_median=True)
                doc_cost_coefficients.append(doc_cost_coefficient)
                
                erw_cost_coefficient = update_weathering_flatlow_costs(
                    xml_path=os.path.join(xml_path_share_weight,'Weathering_FlatLow - Copy.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'Weathering_FlatLow - Copy.xml'), use_median=True)
                erw_cost_coefficients.append(erw_cost_coefficient)
                
                biochar_cost_coefficient = update_en_transformation_biochar_costs(
                    xml_path=os.path.join(xml_path_share_weight,'en_transformation_biochar.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'en_transformation_biochar - Copy.xml'), use_median=True)
                biochar_cost_coefficients.append(biochar_cost_coefficient)
                
                biomass_coefficients = update_elec_segments_water_USA_costs(
                    xml_path=os.path.join(xml_path_share_weight,'elec_segments_water_USA - Copy.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'elec_segments_water_USA - Copy.xml'), use_median=True)
                biomass_cost_coeff_base_igcc_capital.append(biomass_coefficients[('base load generation', 'biomass_base_IGCC_CCS')]['capital'])
                biomass_cost_coeff_base_igcc_fix.append(biomass_coefficients[('base load generation', 'biomass_base_IGCC_CCS')]['fixed_om'])
                biomass_cost_coeff_base_igcc_var.append(biomass_coefficients[('base load generation', 'biomass_base_IGCC_CCS')]['var_om'])
                biomass_cost_coeff_base_conv_capital.append(biomass_coefficients[('base load generation', 'biomass_base_conv_CCS')]['capital'])
                biomass_cost_coeff_base_conv_fix.append(biomass_coefficients[('base load generation', 'biomass_base_conv_CCS')]['fixed_om'])
                biomass_cost_coeff_base_conv_var.append(biomass_coefficients[('base load generation', 'biomass_base_conv_CCS')]['var_om'])
                biomass_cost_coeff_int_igcc_capital.append(biomass_coefficients[('intermediate generation', 'biomass_int_IGCC_CCS')]['capital'])
                biomass_cost_coeff_int_igcc_fix.append(biomass_coefficients[('intermediate generation', 'biomass_int_IGCC_CCS')]['fixed_om'])
                biomass_cost_coeff_int_igcc_var.append(biomass_coefficients[('intermediate generation', 'biomass_int_IGCC_CCS')]['var_om'])
                biomass_cost_coeff_int_conv_capital.append(biomass_coefficients[('intermediate generation', 'biomass_int_conv_CCS')]['capital'])
                biomass_cost_coeff_int_conv_fix.append(biomass_coefficients[('intermediate generation', 'biomass_int_conv_CCS')]['fixed_om'])
                biomass_cost_coeff_int_conv_var.append(biomass_coefficients[('intermediate generation', 'biomass_int_conv_CCS')]['var_om'])

                bioliquid_coefficients = update_en_transformation_costs(
                    xml_path=os.path.join(xml_path_share_weight,'en_transformation.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'en_transformation - Copy.xml'), use_median=True)
                bioliquid_cost_coeff_biofuel_ccs1.append(bioliquid_coefficients['FT biofuels CCS level 1'])
                bioliquid_cost_coeff_biofuel_ccs2.append(bioliquid_coefficients['FT biofuels CCS level 2'])
                bioliquid_cost_coeff_cell_eth_ccs1.append(bioliquid_coefficients['cellulosic ethanol CCS level 1'])
                bioliquid_cost_coeff_cell_eth_ccs2.append(bioliquid_coefficients['cellulosic ethanol CCS level 2'])
                
                
                ################
                # Other Tech expenses
                ################
                other_tech_expense_percentiles = update_other_technology_costs(
                    xml_path=os.path.join(xml_path_share_weight,'elec_segments_water_USA - Copy.xml'), 
                    output_path=os.path.join(xml_path_share_weight,'elec_segments_water_USA - Copy.xml'),
                    params_excel_path=NREL_ATB_PARAMS, use_median=True)
                coal_new_cap_percentiles.append(other_tech_expense_percentiles["Coal-new"]['capex_u'])
                coal_new_fix_percentiles.append(other_tech_expense_percentiles["Coal-new"]['fixed_om_u'])
                coal_new_var_percentiles.append(other_tech_expense_percentiles["Coal-new"]['var_om_u'])
                coal_99_percentiles_ccs_cap_percentiles.append(other_tech_expense_percentiles["Coal-99%-CCS"]['capex_u'])
                coal_99_percentiles_ccs_fix_percentiles.append(other_tech_expense_percentiles["Coal-99%-CCS"]['fixed_om_u'])
                coal_99_percentiles_ccs_var_percentiles.append(other_tech_expense_percentiles["Coal-99%-CCS"]['var_om_u'])
                coal_95_percentiles_ccs_cap_percentiles.append(other_tech_expense_percentiles["Coal-95%-CCS"]['capex_u'])
                coal_95_percentiles_ccs_fix_percentiles.append(other_tech_expense_percentiles["Coal-95%-CCS"]['fixed_om_u'])
                coal_95_percentiles_ccs_var_percentiles.append(other_tech_expense_percentiles["Coal-95%-CCS"]['var_om_u'])
                ng_combined_cycle_f_frame_cap_percentiles.append(other_tech_expense_percentiles["NG Combined Cycle (F-Frame)"]['capex_u'])
                ng_combined_cycle_f_frame_fix_percentiles.append(other_tech_expense_percentiles["NG Combined Cycle (F-Frame)"]['fixed_om_u'])
                ng_combined_cycle_f_frame_var_percentiles.append(other_tech_expense_percentiles["NG Combined Cycle (F-Frame)"]['var_om_u'])
                ng_combined_cycle_f_frame_95_percentiles_ccs_cap_percentiles.append(other_tech_expense_percentiles["NG Combined Cycle (F-Frame) 95%"]['capex_u'])
                ng_combined_cycle_f_frame_95_percentiles_ccs_fix_percentiles.append(other_tech_expense_percentiles["NG Combined Cycle (F-Frame) 95%"]['fixed_om_u'])
                ng_combined_cycle_f_frame_95_percentiles_ccs_var_percentiles.append(other_tech_expense_percentiles["NG Combined Cycle (F-Frame) 95%"]['var_om_u'])
                utility_scale_pv_plus_battery_cap_percentiles.append(other_tech_expense_percentiles["Utility-Scale PV-Plus-Battery"]['capex_u'])
                utility_scale_pv_plus_battery_fix_percentiles.append(other_tech_expense_percentiles["Utility-Scale PV-Plus-Battery"]['fixed_om_u'])
                land_based_wind_cap_percentiles.append(other_tech_expense_percentiles["Land-based Wind"]['capex_u'])
                land_based_wind_fix_percentiles.append(other_tech_expense_percentiles["Land-based Wind"]['fixed_om_u'])
                offshore_wind_cap_percentiles.append(other_tech_expense_percentiles["Offshore wind"]['capex_u'])
                offshore_wind_fix_percentiles.append(other_tech_expense_percentiles["Offshore wind"]['fixed_om_u'])
                utility_scale_battery_storage_cap_percentiles.append(other_tech_expense_percentiles["Utility-Scale Battery Storage"]['capex_u'])
                utility_scale_battery_storage_fix_percentiles.append(other_tech_expense_percentiles["Utility-Scale Battery Storage"]['fixed_om_u'])
                residential_pv_cap_percentiles.append(other_tech_expense_percentiles["Residential PV"]['capex_u'])
                residential_pv_fix_percentiles.append(other_tech_expense_percentiles["Residential PV"]['fixed_om_u'])
                commercial_pv_cap_percentiles.append(other_tech_expense_percentiles["Commercial PV"]['capex_u'])
                commercial_pv_fix_percentiles.append(other_tech_expense_percentiles["Commercial PV"]['fixed_om_u'])
                concentrating_solar_cap_percentiles.append(other_tech_expense_percentiles["Concentrating Solar"]['capex_u'])
                concentrating_solar_fix_percentiles.append(other_tech_expense_percentiles["Concentrating Solar"]['fixed_om_u'])
                concentrating_solar_var_percentiles.append(other_tech_expense_percentiles["Concentrating Solar"]['var_om_u'])
                distributed_wind_cap_percentiles.append(other_tech_expense_percentiles["Distributed Wind"]['capex_u'])
                nuclear_ap1000_cap_percentiles.append(other_tech_expense_percentiles["Nuclear AP1000"]['capex_u'])


                # After generating each input, write it immediately:
                write_to_file(str(biomass_input), output_directory, f'biomass_inputs_{worker_id}.txt')
                write_to_file(str(rockweathering_input), output_directory, f'rockweathering_inputs_{worker_id}.txt')
                write_to_file(str(land_carbon_input), output_directory, f'land_carbon_inputs_{worker_id}.txt')
                write_to_file(str(co2_storage_input), output_directory, f'co2_storage_inputs_{worker_id}.txt')

                write_to_file(str(dac_ssp1_input1), output_directory, f'dac_ssp1_input1s_{worker_id}.txt')
                #write_to_file(str(dac_USA_ssp2_input), output_directory, f'dac_USA_ssp2_inputs_{worker_id}.txt')
                write_to_file(str(dac_ssp1_input2), output_directory, f'dac_ssp1_input2s_{worker_id}.txt')
                #write_to_file(str(desal_doc_input), output_directory, f'desal_doc_inputs_{worker_id}.txt')
                write_to_file(str(weathering_flatlow_input), output_directory, f'weathering_flatlow_inputs_{worker_id}.txt')
                #write_to_file(str(weathering_USA_new_input), output_directory, f'weathering_USA_new_inputs_{worker_id}.txt')
                write_to_file(str(en_transformation_biochar_USA_f3_input), output_directory, f'en_transformation_biochar_USA_f3_inputs_{worker_id}.txt')
                write_to_file(str(bioliquids_input_dict['FT biofuels CCS level 2']), output_directory, f'biofuel_CCS2_inputs_{worker_id}.txt')
                write_to_file(str(bioliquids_input_dict['FT biofuels CCS level 1']), output_directory, f'biofuel_CCS1_inputs_{worker_id}.txt')
                write_to_file(str(bioliquids_input_dict['cellulosic ethanol CCS level 2']), output_directory, f'cell_ethanol_CCS2_inputs_{worker_id}.txt')
                write_to_file(str(bioliquids_input_dict['cellulosic ethanol CCS level 1']), output_directory, f'cell_ethanol_CCS1_inputs_{worker_id}.txt')
                write_to_file(str(bioliquids_input_dict['biomass to H2 CCS']), output_directory, f'biomass_H2_CCS_inputs_{worker_id}.txt')
                write_to_file(str(biomass_input_dict['IGCC Start Year']), output_directory, f'biomass_igcc_inputs_{worker_id}.txt')
                write_to_file(str(biomass_input_dict['Conv Start Year']), output_directory, f'biomass_conv_inputs_{worker_id}.txt')

                write_to_file(str(net_zero_end_value), output_directory, f'net_zero_end_value_inputs_{worker_id}.txt')
                
                write_to_file(str(dac_cost_coefficients["direct ocean capture (stand-alone)"]), output_directory, f'dac_cost_coeff_stand_alone_{worker_id}.txt')
                write_to_file(str(dac_cost_coefficients["hightemp DAC elec"]), output_directory, f'dac_cost_coeff_high_elec_{worker_id}.txt')
                write_to_file(str(dac_cost_coefficients["hightemp DAC NG"]), output_directory, f'dac_cost_coeff_high_ng_{worker_id}.txt')
                write_to_file(str(dac_cost_coefficients["lowtemp DAC heatpump"]), output_directory, f'dac_cost_coeff_low_heat_{worker_id}.txt')
                write_to_file(str(doc_cost_coefficient), output_directory, f'doc_cost_coefficients_{worker_id}.txt')
                write_to_file(str(erw_cost_coefficient), output_directory, f'erw_cost_coefficients_{worker_id}.txt')
                write_to_file(str(biochar_cost_coefficient), output_directory, f'biochar_cost_coefficients_{worker_id}.txt')
                write_to_file(str(biomass_coefficients[('base load generation', 'biomass_base_IGCC_CCS')]['capital']), output_directory, f'biomass_cost_coeff_base_igcc_capital_{worker_id}.txt')
                write_to_file(str(biomass_coefficients[('base load generation', 'biomass_base_IGCC_CCS')]['fixed_om']), output_directory, f'biomass_cost_coeff_base_igcc_fix_{worker_id}.txt') 
                write_to_file(str(biomass_coefficients[('base load generation', 'biomass_base_IGCC_CCS')]['var_om']), output_directory, f'biomass_cost_coeff_base_igcc_var_{worker_id}.txt')
                write_to_file(str(biomass_coefficients[('base load generation', 'biomass_base_conv_CCS')]['capital']), output_directory, f'biomass_cost_coeff_base_conv_capital_{worker_id}.txt')
                write_to_file(str(biomass_coefficients[('base load generation', 'biomass_base_conv_CCS')]['fixed_om']), output_directory, f'biomass_cost_coeff_base_conv_fix_{worker_id}.txt') 
                write_to_file(str(biomass_coefficients[('base load generation', 'biomass_base_conv_CCS')]['var_om']), output_directory, f'biomass_cost_coeff_base_conv_var_{worker_id}.txt')
                write_to_file(str(biomass_coefficients[('intermediate generation', 'biomass_int_IGCC_CCS')]['capital']), output_directory, f'biomass_cost_coeff_int_igcc_capital_{worker_id}.txt')
                write_to_file(str(biomass_coefficients[('intermediate generation', 'biomass_int_IGCC_CCS')]['fixed_om']), output_directory, f'biomass_cost_coeff_int_igcc_fix_{worker_id}.txt') 
                write_to_file(str(biomass_coefficients[('intermediate generation', 'biomass_int_IGCC_CCS')]['var_om']), output_directory, f'biomass_cost_coeff_int_igcc_var_{worker_id}.txt')
                write_to_file(str(biomass_coefficients[('intermediate generation', 'biomass_int_conv_CCS')]['capital']), output_directory, f'biomass_cost_coeff_int_conv_capital_{worker_id}.txt')
                write_to_file(str(biomass_coefficients[('intermediate generation', 'biomass_int_conv_CCS')]['fixed_om']), output_directory, f'biomass_cost_coeff_int_conv_fix_{worker_id}.txt') 
                write_to_file(str(biomass_coefficients[('intermediate generation', 'biomass_int_conv_CCS')]['var_om']), output_directory, f'biomass_cost_coeff_int_conv_var_{worker_id}.txt')
                write_to_file(str(bioliquid_coefficients['FT biofuels CCS level 1']), output_directory, f'bioliquid_cost_coeff_biofuel_ccs1_{worker_id}.txt')
                write_to_file(str(bioliquid_coefficients['FT biofuels CCS level 2']), output_directory, f'bioliquid_cost_coeff_biofuel_ccs2_{worker_id}.txt')
                write_to_file(str(bioliquid_coefficients['cellulosic ethanol CCS level 1']), output_directory, f'bioliquid_cost_coeff_cell_eth_ccs1_{worker_id}.txt')
                write_to_file(str(bioliquid_coefficients['cellulosic ethanol CCS level 2']), output_directory, f'bioliquid_cost_coeff_cell_eth_ccs2_{worker_id}.txt')
                
                write_to_file(str(other_tech_expense_percentiles["Coal-new"]['capex_u']), output_directory, f'coal_new_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Coal-new"]['fixed_om_u']), output_directory, f'coal_new_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Coal-new"]['var_om_u']), output_directory, f'coal_new_var_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Coal-99%-CCS"]['capex_u']), output_directory, f'coal_99_percentiles_ccs_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Coal-99%-CCS"]['fixed_om_u']), output_directory, f'coal_99_percentiles_ccs_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Coal-99%-CCS"]['var_om_u']), output_directory, f'coal_99_percentiles_ccs_var_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Coal-95%-CCS"]['capex_u']), output_directory, f'coal_95_percentiles_ccs_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Coal-95%-CCS"]['fixed_om_u']), output_directory, f'coal_95_percentiles_ccs_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Coal-95%-CCS"]['var_om_u']), output_directory, f'coal_95_percentiles_ccs_var_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["NG Combined Cycle (F-Frame)"]['capex_u']), output_directory, f'ng_combined_cycle_f_frame_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["NG Combined Cycle (F-Frame)"]['fixed_om_u']), output_directory, f'ng_combined_cycle_f_frame_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["NG Combined Cycle (F-Frame)"]['var_om_u']), output_directory, f'ng_combined_cycle_f_frame_var_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["NG Combined Cycle (F-Frame) 95%"]['capex_u']), output_directory, f'ng_combined_cycle_f_frame_95_percentiles_ccs_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["NG Combined Cycle (F-Frame) 95%"]['fixed_om_u']), output_directory, f'ng_combined_cycle_f_frame_95_percentiles_ccs_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["NG Combined Cycle (F-Frame) 95%"]['var_om_u']), output_directory, f'ng_combined_cycle_f_frame_95_percentiles_ccs_var_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Utility-Scale PV-Plus-Battery"]['capex_u']), output_directory, f'utility_scale_pv_plus_battery_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Utility-Scale PV-Plus-Battery"]['fixed_om_u']), output_directory, f'utility_scale_pv_plus_battery_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Land-based Wind"]['capex_u']), output_directory, f'land_based_wind_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Land-based Wind"]['fixed_om_u']), output_directory, f'land_based_wind_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Offshore wind"]['capex_u']), output_directory, f'offshore_wind_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Offshore wind"]['fixed_om_u']), output_directory, f'offshore_wind_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Utility-Scale Battery Storage"]['capex_u']), output_directory, f'utility_scale_battery_storage_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Utility-Scale Battery Storage"]['fixed_om_u']), output_directory, f'utility_scale_battery_storage_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Residential PV"]['capex_u']), output_directory, f'residential_pv_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Residential PV"]['fixed_om_u']), output_directory, f'residential_pv_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Commercial PV"]['capex_u']), output_directory, f'commercial_pv_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Commercial PV"]['fixed_om_u']), output_directory, f'commercial_pv_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Concentrating Solar"]['capex_u']), output_directory, f'concentrating_solar_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Concentrating Solar"]['fixed_om_u']), output_directory, f'concentrating_solar_fix_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Concentrating Solar"]['var_om_u']), output_directory, f'concentrating_solar_var_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Distributed Wind"]['capex_u']), output_directory, f'distributed_wind_cap_percentiles_{worker_id}.txt')
                write_to_file(str(other_tech_expense_percentiles["Nuclear AP1000"]['capex_u']), output_directory, f'nuclear_ap1000_cap_percentiles_{worker_id}.txt')


                print('Wrote inputs. Started GCAM run.')
                sys.stdout.flush()
                
                os.chdir(bat_file_path)

                if os.path.exists(os.path.join(worker_repo_path, 'output', 'database_basexdb')):
                    shutil.rmtree(os.path.join(worker_repo_path, 'output', 'database_basexdb'))
        
                print('subprocess running')
                sys.stdout.flush()
                
                with open(log_file_path, 'a') as f:
                    process = subprocess.Popen('run-gcam.bat', stdin=subprocess.PIPE, stdout=f, stderr=f, text=True)
                    process.communicate(input='\n')
                
                # Check if the database directory exists
                print('going into checking if it was successful')
                sys.stdout.flush()
                src_path = os.path.join(worker_repo_path, 'output', 'database_basexdb')
                if os.path.exists(src_path):
                    success = True
                else:
                    raise FileNotFoundError("GCAM did not generate a database.")
                

            except Exception as e:
                print(f"Error during GCAM run: {e}")
                sys.stdout.flush()
                # Clean up the last input from the file
                clean_last_input(output_directory, f'biomass_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'rockweathering_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'land_carbon_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'co2_storage_inputs_{worker_id}.txt')

                clean_last_input(output_directory, f'dac_ssp1_input1s_{worker_id}.txt')
                #clean_last_input(output_directory, f'dac_USA_ssp2_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'dac_ssp1_input2s_{worker_id}.txt')
                #clean_last_input(output_directory, f'desal_doc_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'weathering_flatlow_inputs_{worker_id}.txt')
                #clean_last_input(output_directory, f'weathering_USA_new_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'en_transformation_biochar_USA_f3_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'biofuel_CCS2_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'biofuel_CCS1_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'cell_ethanol_CCS2_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'cell_ethanol_CCS1_inputs_{worker_id}.txt')

                clean_last_input(output_directory, f'biomass_H2_CCS_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_igcc_inputs_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_conv_inputs_{worker_id}.txt')

                clean_last_input(output_directory, f'net_zero_end_value_inputs_{worker_id}.txt')
                
                clean_last_input(output_directory, f'dac_cost_coeff_stand_alone_{worker_id}.txt')
                clean_last_input(output_directory, f'dac_cost_coeff_high_elec_{worker_id}.txt')
                clean_last_input(output_directory, f'dac_cost_coeff_high_ng_{worker_id}.txt')
                clean_last_input(output_directory, f'dac_cost_coeff_low_heat_{worker_id}.txt')
                clean_last_input(output_directory, f'doc_cost_coefficients_{worker_id}.txt')
                clean_last_input(output_directory, f'erw_cost_coefficients_{worker_id}.txt')
                clean_last_input(output_directory, f'biochar_cost_coefficients_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_cost_coeff_base_igcc_capital_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_cost_coeff_base_igcc_fix_{worker_id}.txt') 
                clean_last_input(output_directory, f'biomass_cost_coeff_base_igcc_var_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_cost_coeff_base_conv_capital_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_cost_coeff_base_conv_fix_{worker_id}.txt') 
                clean_last_input(output_directory, f'biomass_cost_coeff_base_conv_var_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_cost_coeff_int_igcc_capital_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_cost_coeff_int_igcc_fix_{worker_id}.txt') 
                clean_last_input(output_directory, f'biomass_cost_coeff_int_igcc_var_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_cost_coeff_int_conv_capital_{worker_id}.txt')
                clean_last_input(output_directory, f'biomass_cost_coeff_int_conv_fix_{worker_id}.txt') 
                clean_last_input(output_directory, f'biomass_cost_coeff_int_conv_var_{worker_id}.txt')
                clean_last_input(output_directory, f'bioliquid_cost_coeff_biofuel_ccs1_{worker_id}.txt')
                clean_last_input(output_directory, f'bioliquid_cost_coeff_biofuel_ccs2_{worker_id}.txt')
                clean_last_input(output_directory, f'bioliquid_cost_coeff_cell_eth_ccs1_{worker_id}.txt')
                clean_last_input(output_directory, f'bioliquid_cost_coeff_cell_eth_ccs2_{worker_id}.txt')
                
                clean_last_input(output_directory, f'coal_new_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'coal_new_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'coal_new_var_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'coal_99_percentiles_ccs_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'coal_99_percentiles_ccs_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'coal_99_percentiles_ccs_var_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'coal_95_percentiles_ccs_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'coal_95_percentiles_ccs_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'coal_95_percentiles_ccs_var_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'ng_combined_cycle_f_frame_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'ng_combined_cycle_f_frame_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'ng_combined_cycle_f_frame_var_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'ng_combined_cycle_f_frame_95_percentiles_ccs_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'ng_combined_cycle_f_frame_95_percentiles_ccs_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'ng_combined_cycle_f_frame_95_percentiles_ccs_var_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'utility_scale_pv_plus_battery_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'utility_scale_pv_plus_battery_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'land_based_wind_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'land_based_wind_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'offshore_wind_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'offshore_wind_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'utility_scale_battery_storage_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'utility_scale_battery_storage_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'residential_pv_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'residential_pv_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'commercial_pv_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'commercial_pv_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'concentrating_solar_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'concentrating_solar_fix_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'concentrating_solar_var_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'distributed_wind_cap_percentiles_{worker_id}.txt')
                clean_last_input(output_directory, f'nuclear_ap1000_cap_percentiles_{worker_id}.txt')
    
                
                print("Regenerating inputs after failure.")
                sys.stdout.flush()

        print('Finished GCAM run. Copying files.')
        sys.stdout.flush()
        print(f'**********************Worker {worker_id} has started sample {i + 1}.**************************************')
        sys.stdout.flush()
        os.chdir(initial_directory)

        src_path = os.path.join(worker_repo_path, 'output', 'database_basexdb')
        dest_path = os.path.join(dbpath, f'database_basexdb_{worker_id}')
        
        if os.path.exists(dest_path):
            shutil.rmtree(dest_path)
        
        shutil.copytree(src_path, dest_path)
        
        print('Finished copying file. Reading outputs.')
        sys.stdout.flush()

        conn = gcamreader.LocalDBConn(dbpath, dbfile)

        queries = gcamreader.parse_batch_query(os.path.join(dbpath, 'queries', 'Main_queries.xml'))
        
        #for i in range(len(queries)): print(f'{i}- {queries[i].title}')
        df = conn.runQuery(queries[298], regions="VA")
        print('Read output 0.')
        
        subsectors = ['gas', 'biomass', 'coal', 'hydro', 'nuclear', 'refined liquids', 'rooftop_pv', 'solar', 'wind' ]
        years = [2020, 2025, 2030, 2035, 2040, 2045, 2050]

        # Extract and append the values for each subsector manually
        gas_values = get_generation_by_subsector_year(df, 'gas', years)
        gas_generations.append(np.array(gas_values))
        write_to_file(str(gas_values), output_directory, f'gas_generations_{worker_id}.txt')
        
        biomass_values = get_generation_by_subsector_year(df, 'biomass', years)
        biomass_generations.append(np.array(biomass_values))
        write_to_file(str(biomass_values), output_directory, f'biomass_generations_{worker_id}.txt')
        
        coal_values = get_generation_by_subsector_year(df, 'coal', years)
        coal_generations.append(np.array(coal_values))
        write_to_file(str(coal_values), output_directory, f'coal_generations_{worker_id}.txt')
        
        hydro_values = get_generation_by_subsector_year(df, 'hydro', years)
        hydro_generations.append(np.array(hydro_values))
        write_to_file(str(hydro_values), output_directory, f'hydro_generations_{worker_id}.txt')
        
        nuclear_values = get_generation_by_subsector_year(df, 'nuclear', years)
        nuclear_generations.append(np.array(nuclear_values))
        write_to_file(str(nuclear_values), output_directory, f'nuclear_generations_{worker_id}.txt')
        
        refined_liquids_values = get_generation_by_subsector_year(df, 'refined liquids', years)
        refined_liquids_generations.append(np.array(refined_liquids_values))
        write_to_file(str(refined_liquids_values), output_directory, f'refined_liquids_generations_{worker_id}.txt')
        
        rooftop_pv_values = get_generation_by_subsector_year(df, 'rooftop_pv', years)
        rooftop_pv_generations.append(np.array(rooftop_pv_values))
        write_to_file(str(rooftop_pv_values), output_directory, f'rooftop_pv_generations_{worker_id}.txt')
        
        solar_values = get_generation_by_subsector_year(df, 'solar', years)
        solar_generations.append(np.array(solar_values))
        write_to_file(str(solar_values), output_directory, f'solar_generations_{worker_id}.txt')
        
        wind_values = get_generation_by_subsector_year(df, 'wind', years)
        wind_generations.append(np.array(wind_values))
        write_to_file(str(wind_values), output_directory, f'wind_generations_{worker_id}.txt')
        
        
        df = conn.runQuery(queries[237])
        
        print('Read output 1.')
        sys.stdout.flush()

        filtered_df = df[df['region'] == 'VA']

        values_to_exclude = ['coal', 'cement', 'gas', 'coal to liquids', 'gas CCS', 'refined liquids']
        filtered_df = filtered_df[~filtered_df['subsector'].isin(values_to_exclude)]
        
        # Extract and append the values for each technology
        direct_ocean_captures_values = get_technology_values(filtered_df, 'direct ocean capture (stand-alone)', years)
        direct_ocean_captures.append(np.array(direct_ocean_captures_values))
        write_to_file(str(direct_ocean_captures_values), output_directory, f'direct_ocean_captures_{worker_id}.txt')
        
        direct_ocean_captures_colocated_values = get_technology_values(filtered_df, 'direct ocean capture (co-located)', years)
        direct_ocean_captures_colocated.append(np.array(direct_ocean_captures_values))
        write_to_file(str(direct_ocean_captures_colocated_values), output_directory, f'direct_ocean_captures_colocated_{worker_id}.txt')
        
        hightemp_dac_NGs_values = get_technology_values(filtered_df, 'hightemp DAC NG', years)
        hightemp_dac_NGs.append(np.array(hightemp_dac_NGs_values))
        write_to_file(str(hightemp_dac_NGs_values), output_directory, f'hightemp_dac_NGs_{worker_id}.txt')
        
        hightemp_dac_elecs_values = get_technology_values(filtered_df, 'hightemp DAC elec', years)
        hightemp_dac_elecs.append(np.array(hightemp_dac_elecs_values))
        write_to_file(str(hightemp_dac_elecs_values), output_directory, f'hightemp_dac_elecs_{worker_id}.txt')
        
        lowtemp_DAC_heatpumps_values = get_technology_values(filtered_df, 'lowtemp DAC heatpump', years)
        lowtemp_DAC_heatpumps.append(np.array(lowtemp_DAC_heatpumps_values))
        write_to_file(str(lowtemp_DAC_heatpumps_values), output_directory, f'lowtemp_DAC_heatpumps_{worker_id}.txt')
        
        rock_weatherings_values = get_technology_values(filtered_df, 'rock weathering', years)
        rock_weatherings.append(np.array(rock_weatherings_values))
        write_to_file(str(rock_weatherings_values), output_directory, f'rock_weatherings_{worker_id}.txt')
        
        biomass_H_CCSs_values = get_technology_values(filtered_df, 'biomass to H2 CCS', years)
        biomass_H_CCSs.append(np.array(biomass_H_CCSs_values))
        write_to_file(str(biomass_H_CCSs_values), output_directory, f'biomass_H_CCSs_{worker_id}.txt')
        
        slow_pyrolysis_biochars_values = get_technology_values(filtered_df, 'slow pyrolysis biochar', years)
        slow_pyrolysis_biochars.append(np.array(slow_pyrolysis_biochars_values))
        write_to_file(str(slow_pyrolysis_biochars_values), output_directory, f'slow_pyrolysis_biochars_{worker_id}.txt')
        
        FT_biofuels_CCS_level1s_values = get_technology_values(filtered_df, 'FT biofuels CCS level 1', years)
        FT_biofuels_CCS_level1s.append(np.array(FT_biofuels_CCS_level1s_values))
        write_to_file(str(FT_biofuels_CCS_level1s_values), output_directory, f'FT_biofuels_CCS_level1s_{worker_id}.txt')
        
        FT_biofuels_CCS_level2s_values = get_technology_values(filtered_df, 'FT biofuels CCS level 2', years)
        FT_biofuels_CCS_level2s.append(np.array(FT_biofuels_CCS_level2s_values))
        write_to_file(str(FT_biofuels_CCS_level2s_values), output_directory, f'FT_biofuels_CCS_level2s_{worker_id}.txt')
        
        cellulosic_ethanol_CCS_level1s_values = get_technology_values(filtered_df, 'cellulosic ethanol CCS level 1', years)
        cellulosic_ethanol_CCS_level1s.append(np.array(cellulosic_ethanol_CCS_level1s_values))
        write_to_file(str(cellulosic_ethanol_CCS_level1s_values), output_directory, f'cellulosic_ethanol_CCS_level1s_{worker_id}.txt')
        
        cellulosic_ethanol_CCS_level2s_values = get_technology_values(filtered_df, 'cellulosic ethanol CCS level 2', years)
        cellulosic_ethanol_CCS_level2s.append(np.array(cellulosic_ethanol_CCS_level2s_values))
        write_to_file(str(cellulosic_ethanol_CCS_level2s_values), output_directory, f'cellulosic_ethanol_CCS_level2s_{worker_id}.txt')
        
        df = conn.runQuery(queries[236])
        
        print('Read output 2.')
        sys.stdout.flush()

        filtered_df = df[df['region'] == 'VA']
   
        #write_to_file(str(list(filtered_df['value'][0 : 6])), output_directory, f'biomass_base_IGCC_CCSs_{worker_id}.txt')
        
        # Extract and append the values for each technology
        biomass_base_IGCC_CCSs_values = get_biomass_values(filtered_df, 'biomass_base_IGCC_CCS,depth=1', years)
        biomass_base_IGCC_CCSs.append(np.array(biomass_base_IGCC_CCSs_values))
        write_to_file(str(biomass_base_IGCC_CCSs_values), output_directory, f'biomass_base_IGCC_CCSs_{worker_id}.txt')
        
        biomass_base_conv_CCSs_values = get_biomass_values(filtered_df, 'biomass_base_conv_CCS,depth=1', years)
        biomass_base_conv_CCSs.append(np.array(biomass_base_conv_CCSs_values))
        write_to_file(str(biomass_base_conv_CCSs_values), output_directory, f'biomass_base_conv_CCSs_{worker_id}.txt')
        
        biomass_int_IGCC_CCSs_values = get_biomass_values(filtered_df, 'biomass_int_IGCC_CCS,depth=1', years)
        biomass_int_IGCC_CCSs.append(np.array(biomass_int_IGCC_CCSs_values))
        write_to_file(str(biomass_int_IGCC_CCSs_values), output_directory, f'biomass_int_IGCC_CCSs_{worker_id}.txt')
        
        biomass_int_conv_CCSs_values = get_biomass_values(filtered_df, 'biomass_int_conv_CCS,depth=1', years)
        biomass_int_conv_CCSs.append(np.array(biomass_int_conv_CCSs_values))
        write_to_file(str(biomass_int_conv_CCSs_values), output_directory, f'biomass_int_conv_CCSs_{worker_id}.txt')
    
        
        print('Processed output.')
        sys.stdout.flush()
    
    print('Wrote output to files.')
    sys.stdout.flush()

    # Cleanup: Delete the worker-specific GCAM repository
    print('Cleaning out the extra repos.')
    sys.stdout.flush()
    #shutil.rmtree(worker_repo_path)
    
    # Restore standard output and error to their original settings
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()

def main():
    parent_path = MC_WORK_PARENT
    base_repo_path = GCAM_SOURCE_DIR
    dbpath = GCAMREADER_TESTS_DATA
    dbfile = "database_basexdb"
    initial_directory = os.getcwd()

    total_samples = 1  # Adjust as needed
    num_workers = 1
    num_samples_per_worker = total_samples // num_workers
    
    # Directly call the worker function for single-threaded execution
    worker(0, num_samples_per_worker, parent_path, base_repo_path, dbpath, dbfile, initial_directory)
'''    
    # Create a list to keep track of the processes
    processes = []

    for i in range(num_workers):
        p = multiprocessing.Process(
            target=worker, 
            args=(0, num_samples_per_worker, parent_path, base_repo_path, dbpath, dbfile, initial_directory)
        )
        processes.append(p)
        p.start()

    # Wait for all processes to complete
    for p in processes:
        p.join()
'''

if __name__ == "__main__":
    main()
